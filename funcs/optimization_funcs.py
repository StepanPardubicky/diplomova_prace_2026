"""
Optimization functions for Adaptive Dynamic Programming (ADP) optimization.
"""

from typing import Optional
import time

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

from funcs.data_manipulation_funcs import (
    load_and_prepare_data,
    filter_data_by_date,
    add_dominant_variant_column,
    compute_diff_columns,
    handle_ascertainment_rate,
    COVID_PATH,
)
from funcs.eda_funcs import plot_time_series
from config.constants import (
    total_population as TOTAL_POPULATION,
    default_ascertainment_rate as DEFAULT_ASCERTAINMENT_RATE,
    default_recovered_repopulation_rate as DEFAULT_RECOVERED_REPOPULATION_RATE,
    default_vaccinated_repopulation_rate as DEFAULT_VACCINATED_REPOPULATION_RATE,
    alpha_start_date as ALPHA_START_DATE,
    delta_start_date as DELTA_START_DATE,
    omicron_start_date as OMICRON_START_DATE,
    mean_based_params_dict as MEAN_BASED_PARAMS_DICT,
    quartic_disutility_a0,
    quartic_disutility_a1,
    quartic_disutility_a2,
    quartic_disutility_a3,
    quartic_disutility_a4,
)


####################
# Helper Functions #
####################

def prepare_vaccination_dynamics(
    vaccinated_column: pd.Series,
    vaccinated_repopulation_rate: float = DEFAULT_VACCINATED_REPOPULATION_RATE,
) -> pd.Series:
    """
    Compute effective vaccination dynamics from cumulative vaccinated counts.
    The vaccinated column contains cumulative number of vaccinated individuals.
    Compute the effective number of vaccinated individuals considering the repopulation rate - at each time step the number of effectively
    vaccinated individuals decreases by the repopulation rate.
    """
    vac_diff_col = vaccinated_column.diff().fillna(0)

    current_effective_vaccinated = 0.0
    effective_vaccinated_list = []

    for newly_vaccinated in vac_diff_col:
        waning_off = current_effective_vaccinated * vaccinated_repopulation_rate
        current_effective_vaccinated = (
            current_effective_vaccinated - waning_off + newly_vaccinated
        )
        effective_vaccinated_list.append(current_effective_vaccinated)

    return pd.Series(effective_vaccinated_list, index=vaccinated_column.index)


def even_state_space_creation(
    s_min: float = 0.0,
    s_max: float = TOTAL_POPULATION,
    i_min: float = 0.0,
    i_max: float = TOTAL_POPULATION / 50,
    h_min: float = 0.0,
    h_max: float = 12000.0,
    n_s: int = 10,
    n_i: int = 10,
    n_h: int = 10,
    add_hospitalized_around_thr: bool = True,
    hosp_thr: Optional[float] = None,
) -> dict:
    """Create evenly-spaced grids for S, I, H state space. Optionally adds points around hosp_thr."""

    if add_hospitalized_around_thr and hosp_thr is None:
        raise ValueError(
            "hosp_thr must be provided if add_hospitalized_around_thr is True"
        )

    s_grid = np.linspace(s_min, s_max, n_s)
    i_grid = np.linspace(i_min, i_max, n_i)
    h_grid = np.linspace(h_min, h_max, n_h)

    if add_hospitalized_around_thr and hosp_thr is not None:
        additional_h_points = np.array([hosp_thr - 1, hosp_thr])
        h_grid = np.unique(np.concatenate((h_grid, additional_h_points)))
        h_grid = np.sort(h_grid)

    return {
        "S_grid": s_grid,
        "I_grid": i_grid,
        "H_grid": h_grid,
    }


def _select_current_transition_parameters(
    covid_pdf: pd.DataFrame,
    model_transition_params: dict[str, float],
    time_index,
    dominant_variant_col: str,
) -> tuple[float, float, float, float]:
    """Select beta, hosp_rate, death_rate, recovery_rate for the given time based on dominant variant."""
    dominant_variant = covid_pdf.loc[time_index, dominant_variant_col].replace(
        "-", "_"
    )  ## pre-alpha -> pre_alpha

    beta_key = f"beta_{dominant_variant}"  # S -> I
    hosp_rate_key = f"hosp_rate_{dominant_variant}"  ## I -> H
    death_rate_key = f"death_rate_{dominant_variant}"  ## H -> D
    recovery_rate_key = f"recovery_rate_{dominant_variant}"  ## H -> R

    beta = model_transition_params.get(beta_key, None)
    hosp_rate = model_transition_params.get(hosp_rate_key, None)
    death_rate = model_transition_params.get(death_rate_key, None)
    recovery_rate = model_transition_params.get(recovery_rate_key, None)

    if None in (beta, hosp_rate, death_rate, recovery_rate):
        raise ValueError(
            f"One or more transition parameters not found for dominant variant: {dominant_variant}"
        )

    return beta, hosp_rate, death_rate, recovery_rate


def _create_u_grid(
    u_min: float = 0.3,  ## Minimal sensible contact reduction value
    u_max: float = 1.0,
    n_u: int = 40,
) -> np.ndarray:
    """
    Create a linspace grid for the control variable u.
    """
    return np.linspace(u_min, u_max, n_u)


def _expand_state_space_with_u(
    joined_state_space_grid: np.ndarray,
    u_grid: np.ndarray,
) -> np.ndarray:
    """
    Expand (S, I, H) state space with an additional u dimension.
    Returns array of shape (..., n_u, 4) with last dim [S, I, H, u].
    """
    S = joined_state_space_grid[..., 0]
    I = joined_state_space_grid[..., 1]
    H = joined_state_space_grid[..., 2]

    S_u = np.broadcast_to(S[..., None], S.shape + (u_grid.size,))
    I_u = np.broadcast_to(I[..., None], I.shape + (u_grid.size,))
    H_u = np.broadcast_to(H[..., None], H.shape + (u_grid.size,))
    U = np.broadcast_to(u_grid.reshape((1,) * S.ndim + (u_grid.size,)), S_u.shape)

    return np.stack([S_u, I_u, H_u, U], axis=-1)


def _compute_newly_infected(
    S: np.ndarray,
    I: np.ndarray,
    U: np.ndarray,
    base_variant_beta: float,
    seasonal_adj: float,
    total_population: float = TOTAL_POPULATION,
):
    """Compute newly infected: (beta * seasonal_adj * U * S * I) / N. S, I, U must have same shape."""
    if not (S.shape == I.shape == U.shape):
        raise ValueError("S, I, U must have the same shape")

    effective_beta = base_variant_beta * seasonal_adj * U
    newly_infected = (effective_beta * S * I) / total_population
    return newly_infected


def _calculate_contact_reduction_disutility_hyperbolic(
    U: np.ndarray,
    hyperbolic_a: float = 0.1,  ## Scale
    hyperbolic_c: float = 0.3,  ## Saturation level
    hyperbolic_k: float = None,  ## Vertical scale
) -> np.ndarray:
    """Hyperbolic disutility f(x)=a/(x-c)+k. If k is None, set so f(1)=0"""

    if hyperbolic_k is None:
        hyperbolic_k = -hyperbolic_a / (1 - hyperbolic_c)

    U_safe = np.maximum(U, hyperbolic_c + 1e-6)

    contact_reduction_disutility = (
        hyperbolic_a / (U_safe - hyperbolic_c)
    ) + hyperbolic_k

    return contact_reduction_disutility

def _calculate_contact_reduction_disutility_quartic(
    U: np.ndarray,
    a0: float = quartic_disutility_a0,
    a1: float = quartic_disutility_a1,
    a2: float = quartic_disutility_a2,
    a3: float = quartic_disutility_a3,
    a4: float = quartic_disutility_a4,
) -> np.ndarray:
    """Polynomial disutility f(x)=a0+a1*x+a2*x^2+a3*x^3+a4*x^4."""

    contact_reduction_disutility = a0 + a1 * U + a2 * U**2 + a3 * U**3 + a4 * U**4

    return contact_reduction_disutility


def _calculate_overencombered_hospitals_punishment(
    covid_pdf,
    model_transition_params,
    current_time_index,
    dominant_variant_col,
    I_new,
    H_new,
    hospital_capacity: float = 10000.0,
    penalty_magnitude: float = 1e6,
) -> np.ndarray:
    """Penalty for hospital overcapacity. Uses position-based indexing to avoid datetime index misalignment."""
    time_index_pos = covid_pdf.index.get_loc(current_time_index)
    next_time_index = covid_pdf.index[time_index_pos + 1] if time_index_pos < len(covid_pdf) - 1 else current_time_index
    _, next_hosp_rate, next_death_rate, next_recovery_rate = (
        _select_current_transition_parameters(
            covid_pdf=covid_pdf,
            model_transition_params=model_transition_params,
            time_index=next_time_index,
            dominant_variant_col=dominant_variant_col,
        )
    )

    H_projected = I_new * next_hosp_rate + H_new * (
        1 - next_recovery_rate - next_death_rate
    )

    penalty = np.where(H_projected >= hospital_capacity, penalty_magnitude, 0.0)

    return penalty


def _calculate_current_utilities(
    U: np.ndarray,
    newly_dead: np.ndarray,
    contact_reduction_disutility_function=_calculate_contact_reduction_disutility_hyperbolic,
    contact_reduction_disutility_params: dict = None,
    deaths_weight: float = 10,
    covid_pdf: pd.DataFrame = None,
    model_transition_params: dict[str, float] = None,
    current_time_index=None,
    dominant_variant_col: str = "dominant_variant",
    I_new: np.ndarray = None,
    H_new: np.ndarray = None,
    hospital_capacity: float = 10000.0,
    penalty_magnitude: float = 1e6,
):
    """Total disutility: contact reduction + death weight + optional hospital overcrowding penalty."""
    if contact_reduction_disutility_params is None:
        contact_reduction_disutility_params = (
            {}
        )

    contact_reduction_disutility = contact_reduction_disutility_function(
        U,
        **contact_reduction_disutility_params,
    )

    deaths_disutility = deaths_weight * newly_dead

    overcrowding_penalty = 0.0
    if (
        covid_pdf is not None
        and model_transition_params is not None
        and current_time_index is not None
        and I_new is not None
        and H_new is not None
    ):
        overcrowding_penalty = _calculate_overencombered_hospitals_punishment(
            covid_pdf=covid_pdf,
            model_transition_params=model_transition_params,
            current_time_index=current_time_index,
            dominant_variant_col=dominant_variant_col,
            I_new=I_new,
            H_new=H_new,
            hospital_capacity=hospital_capacity,
            penalty_magnitude=penalty_magnitude,
        )

    return contact_reduction_disutility + deaths_disutility + overcrowding_penalty


def _interpolate_future_state_values(
    S_new: np.ndarray,
    I_new: np.ndarray,
    H_new: np.ndarray,
    next_step_value_grid: np.ndarray,
    S_grid: np.ndarray,
    I_grid: np.ndarray,
    H_grid: np.ndarray,
    # Interpolation parameters
    method: str = "linear",  # 'linear', 'cubic', 'nearest'
    bounds_error: bool = False,
    fill_value: float = 1e15,
) -> np.ndarray:
    """
    Interpolate future state values from the next step's value grid.
    """
    interpolator = RegularGridInterpolator(
        points=(S_grid, I_grid, H_grid),
        values=next_step_value_grid,
        method=method,
        bounds_error=bounds_error,
        fill_value=fill_value,
    )

    query_points = np.stack([S_new, I_new, H_new], axis=-1)

    interpolated_values = interpolator(query_points)

    return interpolated_values


###############################
# Core Optimization Functions #
###############################

def brute_force_transition_model_optimization(
    model_transition_params: dict[str, float],
    joined_state_space_grid: np.ndarray,
    covid_pdf: pd.DataFrame,
    time_index,
    next_step_value_grid: np.ndarray,
    state_space_grids: dict,
    ## Constants
    total_population: float = TOTAL_POPULATION,
    lambda_weight: float = 10,  ## Weight given to deaths during optimization
    discount_factor: float = 1.0,  ## Discount factor for future state values, set to 1 for no discounting
    hospital_capacity: int = 10000,
    hospital_penalty_magnitude: int = 1e6,
    ## Interpolation parameters
    interpolation_method: str = "linear",
    interpolation_bounds_error: bool = False,
    interpolation_fill_value: float = 1e15,
    ## Contact Rate Utility Parameters
    contact_rate_disutility_function=_calculate_contact_reduction_disutility_hyperbolic,
    contact_rate_disutility_params: dict = None,

    dominant_variant_col: str = "dominant_variant",
    u_min: float = 0.3,
    u_max: float = 1.0,
    n_u: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """
    One Bellman step: V(s,t) = min_u[c(s,u,t) + gamma*V(s',t+1)]. Brute-force over u grid.
    Returns (optimal_value_grid, optimal_policy_grid).
    """

    u_grid = _create_u_grid(
        u_min=u_min,
        u_max=u_max,
        n_u=n_u,
    )

    expanded_state_decision_grid = _expand_state_space_with_u(
        joined_state_space_grid=joined_state_space_grid,
        u_grid=u_grid,
    )

    S = expanded_state_decision_grid[..., 0]
    I = expanded_state_decision_grid[..., 1]
    H = expanded_state_decision_grid[..., 2]
    U = expanded_state_decision_grid[..., 3]

    beta, hospitalization_rate, death_rate, recovery_rate = (
        _select_current_transition_parameters(
            covid_pdf=covid_pdf,
            model_transition_params=model_transition_params,
            time_index=time_index,
            dominant_variant_col=dominant_variant_col,
        )
    )

    current_seasonal_adj = covid_pdf.loc[time_index, "seasonal_adj"]
    current_effective_vaccinated = covid_pdf.loc[time_index, "Effective_Vaccinated"]

    time_index_pos = covid_pdf.index.get_loc(time_index)
    if time_index_pos >= len(covid_pdf) - 1:
        next_effective_vaccinated_delta = 0.0  
    else:
        next_effective_vaccinated_delta = (
            covid_pdf.iloc[time_index_pos + 1]["Effective_Vaccinated"]
            - current_effective_vaccinated
        )


    R = (
        total_population - S - I - H - current_effective_vaccinated
    )  # NOTE: In theory D should be subtracted too

    ## Compute flows ##

    newly_infected = _compute_newly_infected(
        S=S,
        I=I,
        U=U,
        base_variant_beta=beta,
        seasonal_adj=current_seasonal_adj,
        total_population=total_population,
    )

    I_new = newly_infected  ## NOTE: Infected individuals stay only for a single time step

    newly_hospitalized = hospitalization_rate * I  # I -> H
    newly_recovered = recovery_rate * H  # H -> R
    newly_dead_h = death_rate * H  # H -> D
    newly_waned_recovered = DEFAULT_RECOVERED_REPOPULATION_RATE * R  # R -> S

    ## Adjust compartments ##
    H_new = H + newly_hospitalized - newly_dead_h - newly_recovered
    newly_dead_d = (
        death_rate * H_new
    )  # NOTE: Inconsistent implementation that yields better result for dead individuals
    S_new = S - newly_infected + newly_waned_recovered - next_effective_vaccinated_delta

    S_new = np.maximum(S_new, 0)
    I_new = np.maximum(I_new, 0)
    H_new = np.maximum(H_new, 0)

    ## Evaluation Logic ##

    ## Current step disutility
    current_disutilities = _calculate_current_utilities(
        U=U,
        newly_dead=newly_dead_d,
        contact_reduction_disutility_function=contact_rate_disutility_function,
        contact_reduction_disutility_params=contact_rate_disutility_params,
        deaths_weight=lambda_weight,
        covid_pdf=covid_pdf,
        model_transition_params=model_transition_params,
        current_time_index=time_index,
        dominant_variant_col=dominant_variant_col,
        I_new=I_new,
        H_new=H_new,
        hospital_capacity=hospital_capacity,
        penalty_magnitude=hospital_penalty_magnitude,
    )

    ## Future step value
    future_state_values = _interpolate_future_state_values(
        S_new=S_new,
        I_new=I_new,
        H_new=H_new,
        next_step_value_grid=next_step_value_grid,
        S_grid=state_space_grids["S_grid"],
        I_grid=state_space_grids["I_grid"],
        H_grid=state_space_grids["H_grid"],
        method=interpolation_method,
        bounds_error=interpolation_bounds_error,
        fill_value=interpolation_fill_value,
    )

    ## Bellman equation
    total_values = current_disutilities + discount_factor * future_state_values

    ## Best action selection ##

    optimal_value_grid = np.min(total_values, axis=-1)
    optimal_u_indices = np.argmin(total_values, axis=-1)
    optimal_policy_grid = u_grid[optimal_u_indices]

    return optimal_value_grid, optimal_policy_grid


def calculate_terminal_state_values(
        model_transition_params: dict[str, float],
        joined_state_space_grid: np.ndarray,
        terminal_state_time_index,
        covid_pdf: pd.DataFrame,

        total_population: float = TOTAL_POPULATION,
        lambda_weight: float = 10, # Weight given to deaths during optimization
        hospital_capacity: int = 10000,
        hospital_penalty_magnitude: int = 1e6,
        oversusc_penalization_factor: float = None,
):
    """
    Terminal value function: oversusceptible penalization + overcrowding penalty + death disutility.
    Used as initial state for backward optimization.
    """
    beta, hospitalization_rate, death_rate, recovery_rate = _select_current_transition_parameters(
        covid_pdf = covid_pdf,
        model_transition_params = model_transition_params,
        time_index = terminal_state_time_index,
        dominant_variant_col = "dominant_variant",
    )
    current_seasonal_adj = covid_pdf.loc[terminal_state_time_index, "seasonal_adj"]

    S = joined_state_space_grid[..., 0]
    I = joined_state_space_grid[..., 1]
    H = joined_state_space_grid[..., 2]


    eff_beta = beta * current_seasonal_adj
    susceptible_cap = total_population / eff_beta

    # Calculate susc_penalization 
    if oversusc_penalization_factor is None:
        oversusc_penalization_factor = death_rate * hospitalization_rate * 10 ## Should be 1/ascertainment rate

    susc_penalization = np.where(S >susceptible_cap, oversusc_penalization_factor * (S - susceptible_cap), 0.0)

    H_projected = np.maximum(0, hospitalization_rate * I + H * (
        1 - recovery_rate - death_rate
    ))

    overcrowding_penalty = np.where(H_projected >= hospital_capacity, hospital_penalty_magnitude, 0.0)

    deaths_disutility = lambda_weight * death_rate * H_projected

    terminal_value_grid = susc_penalization + overcrowding_penalty +deaths_disutility

    return terminal_value_grid


######################
# Workflow Functions #
######################

def load_and_prepare_dataframe(
    covid_path: Optional[str] = None,
    c_shift: int = 2,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Load and prepare COVID data for optimization.
    
    This function performs all necessary data preparation steps:
    1. Loads data from CSV
    2. Filters to exclude Omicron period
    3. Handles ascertainment rate adjustment
    4. Computes difference columns
    5. Adds delayed contact reduction column
    6. Adds dominant variant column
    7. Adds seasonal adjustment
    8. Prepares vaccination dynamics
    """
    path = covid_path if covid_path is not None else COVID_PATH
    
    if verbose:
        print("Loading and preparing data...")
    
    covid_pdf = load_and_prepare_data(path)
    
    covid_pdf = filter_data_by_date(covid_pdf, end_date=OMICRON_START_DATE)
    
    covid_pdf = handle_ascertainment_rate(
        covid_pdf,
        ascertainment_rate=DEFAULT_ASCERTAINMENT_RATE,
        infected_col="I",
        output_col="I_AR_adj",
    )
    
    covid_pdf = compute_diff_columns(
        covid_pdf, ["I", "H", "D", "I_AR_adj", "VaccFull"]
    )
    
    covid_pdf["c_delayed"] = covid_pdf["c"].shift(c_shift).bfill()
    
    covid_pdf = add_dominant_variant_column(
        covid_pdf,
        alpha_start_date=ALPHA_START_DATE,
        delta_start_date=DELTA_START_DATE,
    )
    
    covid_pdf["seasonal_adj"] = covid_pdf.get("cycle", 1.0)

    covid_pdf["Effective_Vaccinated"] = prepare_vaccination_dynamics(
        covid_pdf["VaccFull"],
        vaccinated_repopulation_rate=DEFAULT_VACCINATED_REPOPULATION_RATE,
    )
    
    if verbose:
        print(f"Data prepared: {len(covid_pdf)} time steps")
        print(f"Period: {covid_pdf.index[0]} to {covid_pdf.index[-1]}")
    
    return covid_pdf


def prepare_state_space_grid(
    n_splits: int = 10,
    hosp_thr: float = 10000,
    s_min: float = 1000,
    s_max: Optional[float] = None,
    i_min: float = 0,
    i_max: Optional[float] = None,
    add_hospitalized_around_thr: bool = True,
    verbose: bool = True,
) -> tuple[dict, np.ndarray]:
    """
    Prepare state space grid for optimization.
    Creates a 3D grid of (S, I, H) states and combines them into a single array.
    """
    ##Defaults
    if s_max is None:
        s_max = TOTAL_POPULATION
    if i_max is None:
        i_max = TOTAL_POPULATION / 50
    
    state_space_grids = even_state_space_creation(
        s_min=s_min,
        s_max=s_max,
        i_min=i_min,
        i_max=i_max,
        n_s=n_splits,
        n_i=n_splits,
        n_h=n_splits,
        add_hospitalized_around_thr=add_hospitalized_around_thr,
        hosp_thr=hosp_thr,
    )
    
    S_g = state_space_grids["S_grid"]
    I_g = state_space_grids["I_grid"]
    H_g = state_space_grids["H_grid"]
    
    S_m, I_m, H_m = np.meshgrid(S_g, I_g, H_g, indexing="ij")
    
    combined_state_space = np.stack([S_m, I_m, H_m], axis=-1)
    
    if verbose:
        print(f"State space shape: {combined_state_space.shape}")
    
    return state_space_grids, combined_state_space


def compute_adp_optimization(
    covid_pdf: pd.DataFrame,
    combined_state_space: np.ndarray,
    state_space_grids: dict,
    optimization_start_step: int = 3,
    optimization_end_step: Optional[int] = None,
    model_transition_params: Optional[dict] = None,
    lambda_weight: float = 10,
    n_u: int = 20,
    hosp_thr: float = 10000,
    verbose: bool = True,
    **brute_force_kwargs,
) -> tuple[list, list, list]:
    """
    Compute ADP optimization: terminal step + backward recursion.
    
    This function:
    1. Calculates terminal state values
    2. Performs backward DP recursion from terminal to optimization_start_step
    3. Returns value grids, policy grids, and time indices
    """
    if model_transition_params is None:
        model_transition_params = MEAN_BASED_PARAMS_DICT
    
    terminal_step = (
        len(covid_pdf) - 1
        if optimization_end_step is None
        else optimization_end_step
    )
    terminal_time_index = covid_pdf.index[terminal_step]
    
    if verbose:
        print(f"Terminal step: {terminal_step}, time: {terminal_time_index}")
    
    value_grid = calculate_terminal_state_values(
        model_transition_params=model_transition_params,
        joined_state_space_grid=combined_state_space,
        terminal_state_time_index=terminal_time_index,
        covid_pdf=covid_pdf,
        hospital_capacity=int(hosp_thr),
        lambda_weight=lambda_weight,
    )
    
    if verbose:
        print(f"Terminal value grid shape: {value_grid.shape}")
    
    ## Backward loop ##
    value_grids = []
    policy_grids = []
    time_indices_list = []
    terminal_value_grid = value_grid  # save for final ordering

    total_start_time = time.time()
    period_times = []
    num_periods_to_search = terminal_step - optimization_start_step

    for idx, time_index_pos in enumerate(range(terminal_step - 1, optimization_start_step - 1, -1)):
        loop_start_time = time.time()
        if verbose:
            message = f"Calculating optimal policy for step {time_index_pos}"
            if period_times:
                elapsed = time.time() - total_start_time
                last_period_time = period_times[-1]
                periods_left = num_periods_to_search - (idx + 1)
                projected_time_remaining = last_period_time * periods_left
                message += (f" | Elapsed: {elapsed:.2f}s | "
                            f"Last period: {last_period_time:.2f}s | "
                            f"Est. time left: {projected_time_remaining/60:.2f}min ({projected_time_remaining:.2f}s)")
            else:
                elapsed = time.time() - total_start_time
                message += f" | Elapsed: {elapsed:.2f}s"
            print(message)
        
        time_index = covid_pdf.index[time_index_pos]
        value_grid, policy_grid = brute_force_transition_model_optimization(
            model_transition_params=model_transition_params,
            joined_state_space_grid=combined_state_space,
            covid_pdf=covid_pdf,
            time_index=time_index,
            next_step_value_grid=value_grid,
            state_space_grids=state_space_grids,
            hospital_capacity=int(hosp_thr),
            n_u=n_u,
            lambda_weight=lambda_weight,
            **brute_force_kwargs,
        )
        value_grids.append(value_grid)
        policy_grids.append(policy_grid)
        time_indices_list.append(time_index)

        loop_end_time = time.time()
        period_times.append(loop_end_time - loop_start_time)

    value_grids.reverse()
    policy_grids.reverse()
    time_indices_list.reverse()
    value_grids.append(terminal_value_grid)
    time_indices_list.append(terminal_time_index)

    total_elapsed_time = time.time() - total_start_time
    if verbose:
        print(f"Computed {len(policy_grids)} policy steps, {len(value_grids)} value steps | Total elapsed: {total_elapsed_time:.2f}s")
        print(f"Time range: {time_indices_list[0]} to {time_indices_list[-1]}")

    return value_grids, policy_grids, time_indices_list


######################
# Forward Simulation #
######################

def get_optimal_u(
    state: tuple[float, float, float],
    policy_grid: np.ndarray,
    state_space_grids: dict,
    method: str = "linear",
    fill_value: float = 0.5,
) -> float:
    """
    Interpolate optimal u* for arbitrary (S, I, H) from the policy grid.
    """
    S_g = state_space_grids["S_grid"]
    I_g = state_space_grids["I_grid"]
    H_g = state_space_grids["H_grid"]
    interp = RegularGridInterpolator(
        points=(S_g, I_g, H_g),
        values=policy_grid,
        method=method,
        bounds_error=False,
        fill_value=fill_value,
    )
    return float(interp(np.array([[state[0], state[1], state[2]]]))[0])


def _forward_transition_step(
    S: float,
    I: float,
    H: float,
    u: float,
    time_index,
    covid_pdf: pd.DataFrame,
    model_transition_params: dict,
    total_population: float = TOTAL_POPULATION,
) -> tuple[float, float, float, float]:
    """
    Single forward transition: (S, I, H) with control u -> (S_new, I_new, H_new).
    Uses same dynamics as brute_force_transition_model_optimization.
    Returns (S_new, I_new, H_new, newly_dead_h).
    """
    beta, hospitalization_rate, death_rate, recovery_rate = (
        _select_current_transition_parameters(
            covid_pdf=covid_pdf,
            model_transition_params=model_transition_params,
            time_index=time_index,
            dominant_variant_col="dominant_variant",
        )
    )
    current_seasonal_adj = covid_pdf.loc[time_index, "seasonal_adj"]
    current_effective_vaccinated = covid_pdf.loc[
        time_index, "Effective_Vaccinated"
    ]
    time_index_pos = covid_pdf.index.get_loc(time_index)
    if time_index_pos >= len(covid_pdf) - 1:
        next_effective_vaccinated_delta = 0.0
    else:
        next_effective_vaccinated_delta = (
            covid_pdf.iloc[time_index_pos + 1]["Effective_Vaccinated"]
            - current_effective_vaccinated
        )

    R = total_population - S - I - H - current_effective_vaccinated
    newly_infected = _compute_newly_infected(
        S=np.array(S),
        I=np.array(I),
        U=np.array(u),
        base_variant_beta=beta,
        seasonal_adj=current_seasonal_adj,
        total_population=total_population,
    )
    newly_infected = float(newly_infected)

    newly_hospitalized = hospitalization_rate * I
    newly_recovered = recovery_rate * H
    newly_dead_h = death_rate * H
    newly_waned_recovered = DEFAULT_RECOVERED_REPOPULATION_RATE * R

    H_new = H + newly_hospitalized - newly_dead_h - newly_recovered
    newly_dead_d = death_rate * H_new
    S_new = (
        S
        - newly_infected
        + newly_waned_recovered
        - next_effective_vaccinated_delta
    )
    I_new = newly_infected

    S_new = max(S_new, 0)
    I_new = max(I_new, 0)
    H_new = max(H_new, 0)
    return S_new, I_new, H_new, newly_dead_d


def simulate_optimal_trajectory(
    result: dict,
    start_time_idx: int,
    s0: float,
    i0: float,
    h0: float,
    model_transition_params: Optional[dict] = None,
) -> tuple[list, list, list, list, list]:
    """
    Forward simulation from (start_time_idx, s0, i0, h0) using optimal policy.
    Returns (S_traj, I_traj, H_traj, u_traj, D_traj).
    D_traj contains deaths recorded at each step (newly_dead from H->D transition).
    """
    policy_grids = result["policy_grids"]
    time_indices = result["time_indices"]
    state_space_grids = result["state_space_grids"]
    covid_pdf = result["covid_pdf"]
    params = model_transition_params or MEAN_BASED_PARAMS_DICT

    S_traj = [s0]
    I_traj = [i0]
    H_traj = [h0]
    u_traj = []
    D_traj = []

    for t in range(start_time_idx, len(policy_grids)):
        time_index = time_indices[t]
        u_star = get_optimal_u(
            (S_traj[-1], I_traj[-1], H_traj[-1]),
            policy_grids[t],
            state_space_grids,
        )
        u_traj.append(u_star)

        S_new, I_new, H_new, newly_dead = _forward_transition_step(
            S=S_traj[-1],
            I=I_traj[-1],
            H=H_traj[-1],
            u=u_star,
            time_index=time_index,
            covid_pdf=covid_pdf,
            model_transition_params=params,
        )
        S_traj.append(S_new)
        I_traj.append(I_new)
        H_traj.append(H_new)
        D_traj.append(newly_dead)

    return S_traj, I_traj, H_traj, u_traj, D_traj


def plot_simulation(
    S_traj: list,
    I_traj: list,
    H_traj: list,
    u_traj: list,
    D_traj: list,
    time_indices: list,
    start_time_idx: int,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Plot simulation results: individual and combined plots of S, I, H, u, D, and cumulative deaths.
    """

    sim_traj_df = pd.DataFrame({
        "S_sim": S_traj[:-1],  # Exclude last element to match u_traj length
        "I_sim": I_traj[:-1],
        "H_sim": H_traj[:-1],
        "u_sim": u_traj,
        "D_sim": D_traj,
    }, index=time_indices[start_time_idx:start_time_idx + len(u_traj)])
    
    sim_traj_df["cum_D_sim"] = sim_traj_df["D_sim"].cumsum()
    
    if verbose:
        print(f"\n{'='*60}")
        print("SIMULATION SUMMARY")
        print(f"{'='*60}")
        print(f"Simulated {len(u_traj)} steps from time index {start_time_idx}")
        print(f"Time range: {sim_traj_df.index[0]} to {sim_traj_df.index[-1]}")
        print(f"\nInitial state:")
        print(f"  S(0) = {S_traj[0]:,.0f}")
        print(f"  I(0) = {I_traj[0]:,.0f}")
        print(f"  H(0) = {H_traj[0]:,.0f}")
        print(f"\nFinal state:")
        print(f"  S(T) = {S_traj[-1]:,.0f}")
        print(f"  I(T) = {I_traj[-1]:,.0f}")
        print(f"  H(T) = {H_traj[-1]:,.0f}")
        print(f"\nControl (u) statistics:")
        print(f"  Range: [{min(u_traj):.3f}, {max(u_traj):.3f}]")
        print(f"  Mean: {np.mean(u_traj):.3f}")
        print(f"  Median: {np.median(u_traj):.3f}")
        print(f"\nDeaths:")
        print(f"  Total deaths: {sim_traj_df['D_sim'].sum():,.0f}")
        print(f"  Cumulative deaths at end: {sim_traj_df['cum_D_sim'].iloc[-1]:,.0f}")
        print(f"  Mean deaths per step: {sim_traj_df['D_sim'].mean():.2f}")
        print(f"  Max deaths in single step: {sim_traj_df['D_sim'].max():,.0f}")
        print(f"{'='*60}\n")
    
    plot_time_series(
        sim_traj_df,
        columns=["S_sim"],
        title="Evolution of Susceptibles (S) over Time",
        highlight_variants=True,
    )
    
    plot_time_series(
        sim_traj_df,
        columns=["I_sim"],
        title="Evolution of Infected (I) over Time",
        highlight_variants=True,
    )
    
    plot_time_series(
        sim_traj_df,
        columns=["H_sim"],
        title="Evolution of Hospitalized (H) over Time",
        highlight_variants=True,
    )
    
    plot_time_series(
        sim_traj_df,
        columns=["u_sim"],
        title="Optimal Contact Reduction (u) over Time",
        highlight_variants=True,
    )
    
    plot_time_series(
        sim_traj_df,
        columns=["D_sim"],
        title="Deaths per Step (D) over Time",
        highlight_variants=True,
    )
    
    plot_time_series(
        sim_traj_df,
        columns=["cum_D_sim"],
        title="Cumulative Deaths over Time",
        highlight_variants=True,
    )
    
    plot_time_series(
        sim_traj_df,
        columns=["S_sim", "I_sim", "H_sim", "u_sim", "D_sim"],
        title="Simulation Trajectory: All Variables",
        highlight_variants=True,
    )
    
    return sim_traj_df


def compute_optimization_and_simulation(
    covid_path: Optional[str] = None,
    c_shift: int = 2,
    
    # State space parameters
    n_splits: int = 10,
    hosp_thr: float = 10000,
    s_min: float = 1000,
    s_max: Optional[float] = None,
    i_min: float = 0,
    i_max: Optional[float] = None,
    add_hospitalized_around_thr: bool = True,
    
    # Optimization parameters
    optimization_start_step: int = 3,
    optimization_end_step: Optional[int] = None,
    model_transition_params: Optional[dict] = None,
    lambda_weight: float = 10,
    n_u: int = 20,
    
    # Simulation parameters
    start_time_idx: int = 3,
    s0: Optional[float] = None,
    i0: Optional[float] = None,
    h0: Optional[float] = None,
    
    # Output control
    verbose: bool = True,
    plot_results: bool = True,
    **brute_force_kwargs,
) -> dict:
    """
    Complete workflow: data preparation, optimization, simulation, and visualization.
    
    This function orchestrates the entire pipeline:
    1. Creation: Load and prepare COVID data
    2. Initialization: Create state space grid
    3. Optimization: Run ADP backward recursion
    4. Simulation: Forward simulate optimal trajectory
    5. Visualization: Plot all results
    """
    total_start_time = time.time()
    
    if verbose:
        print("\n" + "="*70)
        print("COMPLETE OPTIMIZATION AND SIMULATION PIPELINE")
        print("="*70)
    
    if verbose:
        print("\n[1/5] CREATION: Loading and preparing data...")
    
    covid_pdf = load_and_prepare_dataframe(
        covid_path=covid_path,
        c_shift=c_shift,
        verbose=verbose,
    )
    
    if verbose:
        print("\n[2/5] INITIALIZATION: Preparing state space grid...")
    
    state_space_grids, combined_state_space = prepare_state_space_grid(
        n_splits=n_splits,
        hosp_thr=hosp_thr,
        s_min=s_min,
        s_max=s_max,
        i_min=i_min,
        i_max=i_max,
        add_hospitalized_around_thr=add_hospitalized_around_thr,
        verbose=verbose,
    )
    
    if verbose:
        print("\n[3/5] OPTIMIZATION: Running ADP backward recursion...")
    
    value_grids, policy_grids, time_indices_list = compute_adp_optimization(
        covid_pdf=covid_pdf,
        combined_state_space=combined_state_space,
        state_space_grids=state_space_grids,
        optimization_start_step=optimization_start_step,
        optimization_end_step=optimization_end_step,
        model_transition_params=model_transition_params,
        lambda_weight=lambda_weight,
        n_u=n_u,
        hosp_thr=hosp_thr,
        verbose=verbose,
        **brute_force_kwargs,
    )
    
    if verbose:
        print("\n[4/5] SIMULATION: Forward simulating optimal trajectory...")
    
    result_dict = {
        "policy_grids": policy_grids,
        "time_indices": time_indices_list,
        "state_space_grids": state_space_grids,
        "covid_pdf": covid_pdf,
    }
    
    if s0 is None or i0 is None or h0 is None:
        if start_time_idx >= len(time_indices_list):
            raise ValueError(
                f"start_time_idx ({start_time_idx}) must be < len(time_indices_list) ({len(time_indices_list)})"
            )
        t_idx = time_indices_list[start_time_idx]
        if s0 is None:
            s0 = float(TOTAL_POPULATION - covid_pdf["I_AR_adj"].cumsum()[t_idx])
        if i0 is None:
            i0 = float(covid_pdf.loc[t_idx, "I_AR_adj"])
        if h0 is None:
            h0 = float(covid_pdf.loc[t_idx, "H"])
        
        if verbose:
            print(f"  Initial state calculated from data at time {t_idx}:")
            print(f"    S(0) = {s0:,.0f}")
            print(f"    I(0) = {i0:,.0f}")
            print(f"    H(0) = {h0:,.0f}")
    
    ## Run forward simulation
    S_traj, I_traj, H_traj, u_traj, D_traj = simulate_optimal_trajectory(
        result=result_dict,
        start_time_idx=start_time_idx,
        s0=s0,
        i0=i0,
        h0=h0,
        model_transition_params=model_transition_params,
    )
    
    if verbose:
        print(f"  Simulated {len(u_traj)} steps")
    
    sim_traj_df = None
    if plot_results:
        if verbose:
            print("\n[5/5] VISUALIZATION: Generating plots...")
        
        sim_traj_df = plot_simulation(
            S_traj=S_traj,
            I_traj=I_traj,
            H_traj=H_traj,
            u_traj=u_traj,
            D_traj=D_traj,
            time_indices=time_indices_list,
            start_time_idx=start_time_idx,
            verbose=verbose,
        )
    else:
        if verbose:
            print("\n[5/5] VISUALIZATION: Skipped (plot_results=False)")
    
    total_elapsed_time = time.time() - total_start_time
    
    if verbose:
        print("\n" + "="*70)
        print("PIPELINE COMPLETE")
        print("="*70)
        print(f"Total elapsed time: {total_elapsed_time:.2f}s ({total_elapsed_time/60:.2f}min)")
        print("="*70 + "\n")
    
    return {
        "covid_pdf": covid_pdf,
        "state_space_grids": state_space_grids,
        "combined_state_space": combined_state_space,
        "value_grids": value_grids,
        "policy_grids": policy_grids,
        "time_indices": time_indices_list,
        "S_traj": S_traj,
        "I_traj": I_traj,
        "H_traj": H_traj,
        "u_traj": u_traj,
        "D_traj": D_traj,
        "sim_traj_df": sim_traj_df,
        "initial_state": {"s0": s0, "i0": i0, "h0": h0},
        "parameters": {
            "lambda_weight": lambda_weight,
            "n_splits": n_splits,
            "n_u": n_u,
            "hosp_thr": hosp_thr,
            "optimization_start_step": optimization_start_step,
            "optimization_end_step": optimization_end_step,
            "start_time_idx": start_time_idx,
        },
    }


def calculate_initial_susceptibles(
    covid_pdf: pd.DataFrame,
    wave_start_time_index,
    total_population: float = TOTAL_POPULATION,
    recovered_repopulation_rate: float = DEFAULT_RECOVERED_REPOPULATION_RATE,
    infected_col: str = "I_AR_adj",
    hospitalized_col: str = "H",
    effective_vaccinated_col: str = "Effective_Vaccinated",
    deaths_col: str = "D",
) -> tuple[float, float]:
    """
    Compute (s0, r0) at wave_start_time_index consistent with past waning of natural
    immunity, while excluding cumulative deaths from the recovered pool.
    """
    if wave_start_time_index not in covid_pdf.index:
        raise ValueError(
            f"wave_start_time_index {wave_start_time_index} not in covid_pdf.index"
        )

    required_cols = (
        infected_col,
        hospitalized_col,
        effective_vaccinated_col,
        deaths_col,
    )
    for col in required_cols:
        if col not in covid_pdf.columns:
            raise ValueError(f"Column '{col}' not found in covid_pdf")

    N = float(total_population)

    # Helper: alive population at a given positional index (exclude cumulative deaths)
    def _alive_population(pos: int) -> float:
        D_cum = float(covid_pdf.iloc[pos][deaths_col])
        return N - D_cum

    start_pos = 0
    end_pos = covid_pdf.index.get_loc(wave_start_time_index)

    if end_pos <= start_pos:
        I0 = float(covid_pdf.loc[wave_start_time_index, infected_col])
        H0 = float(covid_pdf.loc[wave_start_time_index, hospitalized_col])
        V0 = float(covid_pdf.loc[wave_start_time_index, effective_vaccinated_col])

        N_alive0 = _alive_population(start_pos)
        S0 = N_alive0 - I0 - H0 - V0
        S0 = max(S0, 0.0)

        R0 = N_alive0 - S0 - I0 - H0 - V0
        R0 = max(R0, 0.0)
        return float(S0), float(R0)

    I_init = float(covid_pdf.iloc[start_pos][infected_col])
    H_init = float(covid_pdf.iloc[start_pos][hospitalized_col])
    V_init = float(covid_pdf.iloc[start_pos][effective_vaccinated_col])

    N_alive_init = _alive_population(start_pos)
    S = N_alive_init - I_init - H_init - V_init
    S = max(S, 0.0)

    for pos in range(start_pos, end_pos):
        I_obs = float(covid_pdf.iloc[pos][infected_col])
        H_obs = float(covid_pdf.iloc[pos][hospitalized_col])
        V_curr = float(covid_pdf.iloc[pos][effective_vaccinated_col])
        V_next = float(covid_pdf.iloc[pos + 1][effective_vaccinated_col])

        N_alive_t = _alive_population(pos)

        R_t = N_alive_t - S - I_obs - H_obs - V_curr
        R_t = max(R_t, 0.0)

        waned_from_recovered = recovered_repopulation_rate * R_t
        vacc_delta = V_next - V_curr
        new_inf_obs = I_obs  
        S = S - new_inf_obs + waned_from_recovered - vacc_delta
        S = max(S, 0.0)

    I0 = float(covid_pdf.loc[wave_start_time_index, infected_col])
    H0 = float(covid_pdf.loc[wave_start_time_index, hospitalized_col])
    V0 = float(covid_pdf.loc[wave_start_time_index, effective_vaccinated_col])

    N_alive0 = _alive_population(end_pos)
    R0 = N_alive0 - S - I0 - H0 - V0
    R0 = max(R0, 0.0)

    return float(S), float(R0)
