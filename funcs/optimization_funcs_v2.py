"""
Optimization functions v2: ADP optimization with terminal double-counting removed.

This module provides the same API as optimization_funcs but uses a terminal value
function that does NOT include hospital overcrowding penalty or death disutility.
Those costs for time T+1 are already charged in the last Bellman step (T-1 -> T),
so including them again in the terminal value would double-count.
"""

from typing import Optional
import time

import numpy as np
import pandas as pd

from funcs.optimization_funcs import (
    brute_force_transition_model_optimization,
    load_and_prepare_dataframe,
    prepare_state_space_grid,
    get_optimal_u,
    simulate_optimal_trajectory,
    plot_simulation,
    filter_data_by_date,
    _select_current_transition_parameters,
    _calculate_contact_reduction_disutility_hyperbolic,
    _calculate_contact_reduction_disutility_quartic,
    _forward_transition_step,
    calculate_initial_susceptibles,
)
from config.constants import (
    total_population as TOTAL_POPULATION,
    mean_based_params_dict as MEAN_BASED_PARAMS_DICT,
)


def calculate_terminal_state_values(
    model_transition_params: dict[str, float],
    joined_state_space_grid: np.ndarray,
    terminal_state_time_index,
    covid_pdf: pd.DataFrame,
    total_population: float = TOTAL_POPULATION,
    lambda_weight: float = 10,
    hospital_capacity: int = 10000,
    hospital_penalty_magnitude: int = 1e6,
    oversusc_penalization_factor: float = None,
) -> np.ndarray:
    """
    Terminal value function: oversusceptible penalization only.
    """
    beta, hospitalization_rate, death_rate, recovery_rate = _select_current_transition_parameters(
        covid_pdf=covid_pdf,
        model_transition_params=model_transition_params,
        time_index=terminal_state_time_index,
        dominant_variant_col="dominant_variant",
    )
    current_seasonal_adj = covid_pdf.loc[terminal_state_time_index, "seasonal_adj"]

    S = joined_state_space_grid[..., 0]

    eff_beta = beta * current_seasonal_adj
    susceptible_cap = total_population / eff_beta

    if oversusc_penalization_factor is None:
        oversusc_penalization_factor = death_rate * hospitalization_rate * 10 * max(1.0, lambda_weight)

    susc_penalization = np.where(
        S > susceptible_cap,
        oversusc_penalization_factor * (S - susceptible_cap),
        0.0,
    )
    terminal_value_grid = susc_penalization
    return terminal_value_grid


def check_terminal_condition(
    S_final: float,
    I_final: float,
    covid_pdf: pd.DataFrame,
    terminal_time_index,
    model_transition_params: dict,
    total_population: float = TOTAL_POPULATION,
) -> dict:
    """
    Check if terminal condition (non-increasing infection spread) is satisfied.
    """
    beta, _, _, _ = _select_current_transition_parameters(
        covid_pdf=covid_pdf,
        model_transition_params=model_transition_params,
        time_index=terminal_time_index,
        dominant_variant_col="dominant_variant",
    )
    seasonal_adj = covid_pdf.loc[terminal_time_index, "seasonal_adj"]
    eff_beta = beta * seasonal_adj
    susceptible_cap = total_population / eff_beta

    condition_satisfied = S_final <= susceptible_cap
    excess_susceptible = max(0, S_final - susceptible_cap)

    return {
        "condition_satisfied": condition_satisfied,
        "S_final": S_final,
        "susceptible_cap": susceptible_cap,
        "excess_susceptible": excess_susceptible,
        "eff_beta": eff_beta,
    }


def compute_cost_breakdown(
    S_traj: list,
    I_traj: list,
    H_traj: list,
    u_traj: list,
    D_traj: list,
    time_indices: list,
    start_time_idx: int,
    covid_pdf: pd.DataFrame,
    model_transition_params: dict,
    lambda_weight: float,
    hosp_thr: float,
    terminal_time_index,
) -> dict:
    """
    Compute detailed cost breakdown for the simulation trajectory.
    """
    contact_costs = []
    death_costs = []
    overcrowding_costs = []

    for i, (S, I, H, u, deaths) in enumerate(zip(S_traj[:-1], I_traj[:-1], H_traj[:-1], u_traj, D_traj)):
        t_idx = time_indices[start_time_idx + i]

        contact_cost = _calculate_contact_reduction_disutility_hyperbolic(u)
        contact_costs.append(contact_cost)

        death_cost = lambda_weight * deaths
        death_costs.append(death_cost)

        beta, hosp_rate, death_rate, recovery_rate = _select_current_transition_parameters(
            covid_pdf=covid_pdf,
            model_transition_params=model_transition_params,
            time_index=t_idx,
            dominant_variant_col="dominant_variant",
        )
        H_projected = hosp_rate * I + H * (1 - recovery_rate - death_rate)
        overcrowding_cost = 1e6 if H_projected >= hosp_thr else 0.0
        overcrowding_costs.append(overcrowding_cost)

    S_final = S_traj[-1]
    I_final = I_traj[-1]
    H_final = H_traj[-1]

    beta, hosp_rate, death_rate, recovery_rate = _select_current_transition_parameters(
        covid_pdf=covid_pdf,
        model_transition_params=model_transition_params,
        time_index=terminal_time_index,
        dominant_variant_col="dominant_variant",
    )
    seasonal_adj = covid_pdf.loc[terminal_time_index, "seasonal_adj"]
    eff_beta = beta * seasonal_adj
    susceptible_cap = TOTAL_POPULATION / eff_beta

    oversusc_factor = death_rate * hosp_rate * 10
    terminal_susc_penalty = oversusc_factor * max(0, S_final - susceptible_cap)

    H_projected_terminal = hosp_rate * I_final + H_final * (1 - recovery_rate - death_rate)

    terminal_overcrowding = 1e6 if H_projected_terminal >= hosp_thr else 0.0

    terminal_deaths = lambda_weight * death_rate * H_projected_terminal

    terminal_costs = {
        "susceptible_penalization": terminal_susc_penalty,
        "overcrowding_penalty": terminal_overcrowding,
        "deaths_disutility": terminal_deaths,
        "total_terminal": terminal_susc_penalty + terminal_overcrowding + terminal_deaths,
    }

    return {
        "contact_costs": contact_costs,
        "death_costs": death_costs,
        "overcrowding_costs": overcrowding_costs,
        "terminal_costs": terminal_costs,
        "cumulative_contact": sum(contact_costs),
        "cumulative_deaths": sum(death_costs),
        "cumulative_overcrowding": sum(overcrowding_costs),
        "total_step_costs": sum(contact_costs) + sum(death_costs) + sum(overcrowding_costs),
        "total_all_costs": sum(contact_costs) + sum(death_costs) + sum(overcrowding_costs) + terminal_costs["total_terminal"],
    }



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
    Compute ADP optimization using v2 terminal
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

    value_grids = []
    policy_grids = []
    time_indices_list = []
    terminal_value_grid = value_grid

    total_start_time = time.time()
    period_times = []
    num_periods_to_search = terminal_step - optimization_start_step

    for idx, time_index_pos in enumerate(
        range(terminal_step - 1, optimization_start_step - 1, -1)
    ):
        loop_start_time = time.time()
        if verbose:
            message = f"Calculating optimal policy for step {time_index_pos}"
            if period_times:
                elapsed = time.time() - total_start_time
                last_period_time = period_times[-1]
                periods_left = num_periods_to_search - (idx + 1)
                projected_time_remaining = last_period_time * periods_left
                message += (
                    f" | Elapsed: {elapsed:.2f}s | "
                    f"Last period: {last_period_time:.2f}s | "
                    f"Est. time left: {projected_time_remaining/60:.2f}min ({projected_time_remaining:.2f}s)"
                )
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
        print(
            f"Computed {len(policy_grids)} policy steps, {len(value_grids)} value steps | "
            f"Total elapsed: {total_elapsed_time:.2f}s"
        )
        print(f"Time range: {time_indices_list[0]} to {time_indices_list[-1]}")

    return value_grids, policy_grids, time_indices_list



def compute_optimization_and_simulation(
    covid_path: Optional[str] = None,
    c_shift: int = 2,
    n_splits: int = 10,
    hosp_thr: float = 10000,
    s_min: float = 1000,
    s_max: Optional[float] = None,
    i_min: float = 0,
    i_max: Optional[float] = None,
    add_hospitalized_around_thr: bool = True,
    optimization_start_step: int = 3,
    optimization_end_step: Optional[int] = None,
    model_transition_params: Optional[dict] = None,
    lambda_weight: float = 10,
    n_u: int = 20,
    start_time_idx: int = 3,
    s0: Optional[float] = None,
    i0: Optional[float] = None,
    h0: Optional[float] = None,
    verbose: bool = True,
    plot_results: bool = True,
    **brute_force_kwargs,
) -> dict:
    """
    Complete workflow using v2 ADP.
    """
    total_start_time = time.time()

    if verbose:
        print("\n" + "=" * 70)
        print("COMPLETE OPTIMIZATION AND SIMULATION PIPELINE (V2 – no terminal double-count)")
        print("=" * 70)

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
        print("\n[3/5] OPTIMIZATION: Running ADP backward recursion (v2 terminal)...")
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
        print("\n" + "=" * 70)
        print("PIPELINE COMPLETE")
        print("=" * 70)
        print(f"Total elapsed time: {total_elapsed_time:.2f}s ({total_elapsed_time/60:.2f}min)")
        print("=" * 70 + "\n")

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
