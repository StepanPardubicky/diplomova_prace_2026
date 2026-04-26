"""
Functions used for joint MLE computations and plotting.
"""

from typing import Optional

from scipy.stats import norm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from config.constants import (
    total_population,
    default_ascertainment_rate,
    default_recovered_repopulation_rate,
    default_vaccinated_repopulation_rate,
)

from funcs.data_manipulation_funcs import handle_ascertainment_rate


def _select_variant_param(variant: str, param_dict: dict[str, float]):
    """Helper function for handling unknown variants."""
    if variant not in param_dict:
        raise ValueError(f"Unknown variant: {variant}")
    return param_dict[variant]


def _helper_nll(
    observed: np.ndarray,
    mean: np.ndarray,
    variance: np.ndarray,
    weight: float,
    min_variance: float = 1e-10,
) -> float:
    """Helper function to compute weighted negative log-likelihood.

    Args:
        observed: Observed values
        mean: Model predictions (means)
        variance: Variance estimates
        weight: Weight for this component in joint likelihood
        min_variance: Minimum variance floor to prevent numerical issues
    """
    ## Exclude first and last time step
    observed = observed[1:-1]
    mean = mean[1:-1]
    variance = variance[1:-1]

    ## Enforce minimum variance (to prevent log(0) and division issues)
    variance = np.maximum(variance, min_variance)

    ## Compute Gaussian negative log-likelihood
    nll = np.sum(np.log(variance) + ((observed - mean) ** 2) / variance)

    return weight * nll


def compute_joint_compartment_dynamics(
    params: tuple,
    df: pd.DataFrame,
    infected_col: str = "I",
    hosp_col: str = "H",
    death_col: str = "D",
    cycle_col: str = "cycle",
    vaccination_col: str = "VaccFull",
    delayed_c_col: str = "c_delayed",
    total_population: int = total_population,
    ascertainment_rate: float = default_ascertainment_rate,
    recovered_repopulation_rate: float = default_recovered_repopulation_rate,
    vacc_repopulation_rate: float = default_vaccinated_repopulation_rate,
    lambda_i: float = 0.5,
    lambda_h: float = 0.5,  # Lambda isn't currently used for hospitalizations, but included for possible future extension
) -> dict:
    """
    Compute compartment dynamics and predictions for joint infected, hospitalization, and death model.
    Args:
        params: Tuple of 19 optimized parameters
        df: DataFrame containing the data
        infected_col: Column name for infected counts
        hosp_col: Column name for hospitalization counts
        death_col: Column name for death counts
        cycle_col: Column name for seasonal cycle
        vaccination_col: Column name for vaccination counts
        delayed_c_col: Column name for delayed contact rate
        total_population: Total population size
        ascertainment_rate: Ascertainment rate for infections
        lambda_i: Weight for observed vs predicted infections
        lambda_h: Weight for observed vs predicted hospitalizations

    Returns:
        Dictionary containing:
            - m_inf, m_hosp, m_death: Predicted means
            - v_inf, v_hosp, v_death: Predicted variances
            - df: DataFrame with AR-adjusted infected column
            - ar_adj_infected_col: Name of AR-adjusted infected column
    """

    ## Unpack the params
    (
        var_inf,
        beta_pre_alpha,
        beta_alpha,
        beta_delta,
        inf_m0,
        var_hosp_hosp,
        var_hosp_inf,
        var_death,
        hosp_rate_pre_alpha,
        hosp_rate_alpha,
        hosp_rate_delta,
        death_rate_pre_alpha,
        death_rate_alpha,
        death_rate_delta,
        recovery_rate_pre_alpha,
        recovery_rate_alpha,
        recovery_rate_delta,
        hosp_m0,
        deaths_m0,
    ) = params

    beta_variant_selector = {
        "pre-alpha": beta_pre_alpha,
        "alpha": beta_alpha,
        "delta": beta_delta,
    }
    hosp_rate_variant_selector = {
        "pre-alpha": hosp_rate_pre_alpha,
        "alpha": hosp_rate_alpha,
        "delta": hosp_rate_delta,
    }
    death_rate_variant_selector = {
        "pre-alpha": death_rate_pre_alpha,
        "alpha": death_rate_alpha,
        "delta": death_rate_delta,
    }
    recovery_rate_variant_selector = {
        "pre-alpha": recovery_rate_pre_alpha,
        "alpha": recovery_rate_alpha,
        "delta": recovery_rate_delta,
    }

    df = df.copy()

    # Compute AR adjusted infected column
    ar_adj_infected_col = f"{infected_col}_AR_adj"
    df = handle_ascertainment_rate(
        df,
        ascertainment_rate=ascertainment_rate,
        infected_col=infected_col,
        output_col=ar_adj_infected_col,
    )

    ## Initiate the arrays
    T = len(df)
    m_inf = np.zeros(T)
    m_hosp = np.zeros(T)
    m_death = np.zeros(T)
    v_inf = np.zeros(T)
    v_hosp = np.zeros(T)
    v_death = np.zeros(T)

    ## Compute the vaccination increments
    vac_incr = df[vaccination_col].diff().fillna(0)

    ## Initialize non-visible compartments
    initial_vacc = float(df[vaccination_col].iloc[0]) if not df.empty else 0.0
    current_vacc = initial_vacc
    current_susc = total_population - current_vacc
    current_recovered = 0

    s_track = np.zeros(T)
    v_track = np.zeros(T)
    r_track = np.zeros(T)

    # Reset index to ensure integer-based indexing works
    df = df.reset_index(drop=True)
    vac_incr = vac_incr.reset_index(drop=True)

    # Handle first time step
    m_inf[0] = inf_m0
    m_hosp[0] = hosp_m0
    m_death[0] = deaths_m0

    current_susc -= df.loc[0, ar_adj_infected_col] + vac_incr.loc[0]
    current_vacc += vac_incr.loc[0]
    current_recovered += 0  # no recovered individuals at t=0

    s_track[0] = current_susc
    v_track[0] = current_vacc
    r_track[0] = current_recovered

    # Iterate over time
    for t in range(1, T):
        prev_variant = df.loc[t - 1, "dominant_variant"]

        prev_beta = _select_variant_param(prev_variant, beta_variant_selector)
        prev_hosp_rate = _select_variant_param(prev_variant, hosp_rate_variant_selector)
        prev_death_rate = _select_variant_param(
            prev_variant, death_rate_variant_selector
        )
        prev_recovery_rate = _select_variant_param(
            prev_variant, recovery_rate_variant_selector
        )

        ## Calculate means ##
        prev_j_hat = (
            lambda_i * df.loc[t - 1, ar_adj_infected_col]
            + (1 - lambda_i) * m_inf[t - 1]
        )
        m_inf[t] = (
            prev_beta
            * current_susc
            * df.loc[t - 1, cycle_col]
            * df.loc[t - 1, delayed_c_col]
            / total_population
            * prev_j_hat
        )
        m_hosp[t] = (prev_hosp_rate * prev_j_hat) - (
            prev_recovery_rate + prev_death_rate
        ) * df.loc[t - 1, hosp_col]
        # m_hosp[t] = (
        #     (prev_hosp_rate * df.loc[t , ar_adj_infected_col]) - (prev_recovery_rate + prev_death_rate) * df.loc[t - 1, hosp_col]
        # )
        # m_death[t] = prev_death_rate * df.loc[t - 1, hosp_col]

        # Calculating current deaths based on current hospitalizations (rather than last week) yields much better results
        m_death[t] = prev_death_rate * df.loc[t, hosp_col]

        ## Calculate variances ##
        v_inf[t] = var_inf * (
            current_susc
            * df.loc[t - 1, cycle_col]
            * df.loc[t - 1, delayed_c_col]
            * prev_j_hat
            / total_population
        )
        v_hosp[t] = (var_hosp_hosp * df.loc[t - 1, hosp_col]) + (
            var_hosp_inf * prev_j_hat
        )
        # v_death[t] = var_death * df.loc[t - 1, hosp_col]
        v_death[t] = var_death * df.loc[t, hosp_col]

        # Ensure variances stay positive to avoid numerical issues
        v_inf[t] = max(v_inf[t], 1e-10)
        v_hosp[t] = max(v_hosp[t], 1e-10)
        v_death[t] = max(v_death[t], 1e-10)

        ## Update non-visible compartments ##
        # Update Recovered
        if "._hosp_diff_cache" in df.attrs:
            hosp_diff = df.attrs["._hosp_diff_cache"]
        else:
            hosp_diff = df[hosp_col].diff()
            df.attrs["._hosp_diff_cache"] = hosp_diff
        newly_recovered = prev_j_hat - hosp_diff.loc[t] - df[death_col].loc[t]
        recovered_returning_to_susc = recovered_repopulation_rate * current_recovered
        current_recovered += newly_recovered - recovered_returning_to_susc

        # Update Vaccinated
        newly_vaccinated = vac_incr.loc[t]
        vacc_returning_to_susc = vacc_repopulation_rate * current_vacc
        current_vacc += newly_vaccinated - vacc_returning_to_susc

        # Update Susceptible
        # Compute cumulative deaths once and reuse to avoid repeated O(T) cumsum in the loop
        death_cum_col = f"__{death_col}_cumsum__"
        if death_cum_col not in df:
            df[death_cum_col] = df[death_col].cumsum()

        current_susc = (
            total_population
            - current_recovered
            - current_vacc
            - df.loc[t, ar_adj_infected_col]
            - df.loc[t, hosp_col]
            - df[death_cum_col].loc[t]
        )

        # Clip compartments to prevent negative values
        current_susc = max(0, current_susc)
        current_vacc = max(0, current_vacc)
        current_recovered = max(0, current_recovered)

        # Track compartment states
        s_track[t] = current_susc
        v_track[t] = current_vacc
        r_track[t] = current_recovered

    # Get cumulative deaths and infected from data
    d_cum = df[death_col].cumsum().values
    i_infected = df[ar_adj_infected_col].values
    h_hosp = df[hosp_col].values

    # Compute total at each time step
    check_series = s_track + i_infected + h_hosp + d_cum + v_track + r_track

    return {
        "m_inf": m_inf,
        "m_hosp": m_hosp,
        "m_death": m_death,
        "v_inf": v_inf,
        "v_hosp": v_hosp,
        "v_death": v_death,
        "susceptible": s_track,
        "vaccinated": v_track,
        "recovered": r_track,
        "check_series": check_series,
        "df": df,
        "ar_adj_infected_col": ar_adj_infected_col,
    }


def joint_infected_hosp_death_negative_loglike(
    params: tuple,
    df: pd.DataFrame,
    infected_col: str = "I",
    hosp_col: str = "H",
    death_col: str = "D",
    cycle_col: str = "cycle",
    vaccination_col: str = "VaccFull",
    delayed_c_col: str = "c_delayed",
    total_population: int = total_population,
    ascertainment_rate: float = default_ascertainment_rate,
    recovered_repopulation_rate: float = default_recovered_repopulation_rate,
    vacc_repopulation_rate: float = default_vaccinated_repopulation_rate,
    lambda_i: float = 0.5,
    lambda_h: float = 0.5,
    weight_i: float = 1.0,
    weight_h: float = 1.0,
    weight_d: float = 1.0,
    l2_weight: Optional[float] = None,
) -> float:
    """
    Joint negative log-likelihood function for infections, hospitalizations, and deaths.
    Uses compute_joint_compartment_dynamics for the core computation.
    """

    ## Compute the compartment dynamics
    dynamics = compute_joint_compartment_dynamics(
        params=params,
        df=df,
        infected_col=infected_col,
        hosp_col=hosp_col,
        death_col=death_col,
        cycle_col=cycle_col,
        vaccination_col=vaccination_col,
        delayed_c_col=delayed_c_col,
        total_population=total_population,
        ascertainment_rate=ascertainment_rate,
        recovered_repopulation_rate=recovered_repopulation_rate,
        vacc_repopulation_rate=vacc_repopulation_rate,
        lambda_i=lambda_i,
        lambda_h=lambda_h,
    )

    m_inf = dynamics["m_inf"]
    m_hosp = dynamics["m_hosp"]
    m_death = dynamics["m_death"]
    v_inf = dynamics["v_inf"]
    v_hosp = dynamics["v_hosp"]
    v_death = dynamics["v_death"]
    df_computed = dynamics["df"]
    ar_adj_infected_col = dynamics["ar_adj_infected_col"]

    ## Compute negative log-likelihoods ##
    # NOTE: Exclude multiplicative constants, first time step (unclear initial conditions) and apply weights

    nll_inf = _helper_nll(
        observed=df_computed[ar_adj_infected_col].values,
        mean=m_inf,
        variance=v_inf,
        weight=weight_i,
    )
    nll_hosp = _helper_nll(
        observed=df_computed[hosp_col].diff().values,
        mean=m_hosp,
        variance=v_hosp,
        weight=weight_h,
    )
    nll_death = _helper_nll(
        observed=df_computed[death_col].values,
        mean=m_death,
        variance=v_death,
        weight=weight_d,
    )

    joint_nll = nll_inf + nll_hosp + nll_death

    # L2 Regularization penalt NOTE: Currently not used
    if l2_weight is not None and l2_weight > 0:
        l2_penalty = l2_weight * np.sum(np.square(params))
        joint_nll += l2_penalty

    # Check for NaN or inf - return large penalty value
    if np.isnan(joint_nll) or np.isinf(joint_nll):
        return 1e10

    return joint_nll


def three_step_inf_hosp_death_mle(
    df: pd.DataFrame,
    infected_col: str = "I",
    hosp_col: str = "H",
    death_col: str = "D",
    cycle_col: str = "cycle",
    vaccination_col: str = "VaccFull",
    delayed_c_col: str = "c_delayed",
    total_population: int = total_population,
    ascertainment_rate: float = default_ascertainment_rate,
    recovered_repopulation_rate: float = default_recovered_repopulation_rate,
    vacc_repopulation_rate: float = default_vaccinated_repopulation_rate,
    l2_weight: Optional[float] = None,
    lambda_i: float = 0.5,
    lambda_h: float = 0.5,
    weight_i: float = 1.0,
    weight_h: float = 1.0,
    weight_d: float = 1.0,
    initial_params: tuple = None,
    fixed_third_step_var: bool = True,
    verbose: bool = False,
) -> tuple[tuple, float]:
    """
    Perform three-step MLE estimation for joint infected, hospitalization, and death model.

    This function uses a three-step approach to estimate parameters:
    1. Fix variance parameters, estimate non-variance parameters
    2. Fix non-variance parameters, estimate variance parameters
    3. Fix variance parameters from step 2 (if fixed_third_step_var=True), re-estimate non-variance parameters
       OR optimize all parameters together (if fixed_third_step_var=False)

    Args:
        df: DataFrame containing the data
        infected_col: Column name for infected counts
        hosp_col: Column name for hospitalization counts
        death_col: Column name for death counts
        cycle_col: Column name for seasonal cycle
        vaccination_col: Column name for vaccination counts
        delayed_c_col: Column name for delayed contact rate
        total_population: Total population size
        ascertainment_rate: Ascertainment rate for infections
        lambda_i: Weight for observed vs predicted infections (0-1)
        lambda_h: Weight for observed vs predicted hospitalizations (0-1)
        weight_i: Weight of infections in joint likelihood
        weight_h: Weight of hospitalizations in joint likelihood
        weight_d: Weight of deaths in joint likelihood
        initial_params: Tuple of initial parameter values. If None, uses reasonable defaults.
        fixed_third_step_var: If True, fix variance parameters in step 3. If False, optimize all parameters.
        verbose: If True, print intermediate results

    Returns:
        Tuple of optimized parameters and final negative log-likelihood
    """

    ### Initialize parameters ###
    if initial_params is None:
        initial_params = (
            1.0,
            0.0001,
            0.0001,
            0.0001,
            0.5,  
            1.0,
            1.0,
            1.0,  
            0.1,
            0.1,
            0.1,  
            0.01,
            0.01,
            0.01,
            0.5,
            0.5,
            0.5, 
            1.0,
            1.0,  
        )

    (
        init_var_inf,
        init_beta_pre_alpha,
        init_beta_alpha,
        init_beta_delta,
        init_inf_m0,
        init_var_hosp_hosp,
        init_var_hosp_inf,
        init_var_death,
        init_hosp_rate_pre_alpha,
        init_hosp_rate_alpha,
        init_hosp_rate_delta,
        init_death_rate_pre_alpha,
        init_death_rate_alpha,
        init_death_rate_delta,
        init_recovery_rate_pre_alpha,
        init_recovery_rate_alpha,
        init_recovery_rate_delta,
        init_hosp_m0,
        init_deaths_m0,
    ) = initial_params

    ### Step 1: Estimate non-variance parameters with fixed variance###
    if verbose:
        print("=" * 50)
        print("STEP 1: Optimize non-variance parameters (fixed variance)")
        print("=" * 50)

    result_step1 = minimize(
        lambda params: joint_infected_hosp_death_negative_loglike(
            (
                init_var_inf,
                params[0],
                params[1],
                params[2],
                params[3],
                init_var_hosp_hosp,
                init_var_hosp_inf,
                init_var_death,
                params[4],
                params[5],
                params[6],
                params[7],
                params[8],
                params[9],
                params[10],
                params[11],
                params[12],
                params[13],
                params[14],
            ),
            df=df,
            infected_col=infected_col,
            hosp_col=hosp_col,
            death_col=death_col,
            cycle_col=cycle_col,
            vaccination_col=vaccination_col,
            delayed_c_col=delayed_c_col,
            total_population=total_population,
            ascertainment_rate=ascertainment_rate,
            recovered_repopulation_rate=recovered_repopulation_rate,
            vacc_repopulation_rate=vacc_repopulation_rate,
            l2_weight=l2_weight,
            lambda_i=lambda_i,
            lambda_h=lambda_h,
            weight_i=weight_i,
            weight_h=weight_h,
            weight_d=weight_d,
        ),
        x0=(
            init_beta_pre_alpha,
            init_beta_alpha,
            init_beta_delta,
            init_inf_m0,
            init_hosp_rate_pre_alpha,
            init_hosp_rate_alpha,
            init_hosp_rate_delta,
            init_death_rate_pre_alpha,
            init_death_rate_alpha,
            init_death_rate_delta,
            init_recovery_rate_pre_alpha,
            init_recovery_rate_alpha,
            init_recovery_rate_delta,
            init_hosp_m0,
            init_deaths_m0,
        ),
        method="L-BFGS-B",
        bounds=[
            (1e-6, 10.0),  # beta_pre_alpha
            (1e-6, 10.0),  # beta_alpha
            (1e-6, 10.0),  # beta_delta
            (0.1, 100.0),  # inf_m0
            (1e-6, 1.0),  # hosp_rate_pre_alpha
            (1e-6, 1.0),  # hosp_rate_alpha
            (1e-6, 1.0),  # hosp_rate_delta
            (1e-6, 1.0),  # death_rate_pre_alpha
            (1e-6, 1.0),  # death_rate_alpha
            (1e-6, 1.0),  # death_rate_delta
            (1e-6, 1.0),  # recovery_rate_pre_alpha
            (1e-6, 1.0),  # recovery_rate_alpha
            (1e-6, 1.0),  # recovery_rate_delta
            (0.1, 100.0),  # hosp_m0
            (0.1, 100.0),  # deaths_m0
        ],
    )

    (
        step1_beta_pre_alpha,
        step1_beta_alpha,
        step1_beta_delta,
        step1_inf_m0,
        step1_hosp_rate_pre_alpha,
        step1_hosp_rate_alpha,
        step1_hosp_rate_delta,
        step1_death_rate_pre_alpha,
        step1_death_rate_alpha,
        step1_death_rate_delta,
        step1_recovery_rate_pre_alpha,
        step1_recovery_rate_alpha,
        step1_recovery_rate_delta,
        step1_hosp_m0,
        step1_deaths_m0,
    ) = result_step1.x

    if verbose:
        print(
            f"Beta (pre-alpha, alpha, delta): ({step1_beta_pre_alpha:.6f}, {step1_beta_alpha:.6f}, {step1_beta_delta:.6f})"
        )
        print(f"Initial infections: {step1_inf_m0:.6f}")
        print(
            f"Hosp rates (pre-alpha, alpha, delta): ({step1_hosp_rate_pre_alpha:.6f}, {step1_hosp_rate_alpha:.6f}, {step1_hosp_rate_delta:.6f})"
        )
        print(
            f"Death rates (pre-alpha, alpha, delta): ({step1_death_rate_pre_alpha:.6f}, {step1_death_rate_alpha:.6f}, {step1_death_rate_delta:.6f})"
        )
        print(
            f"Recovery rates (pre-alpha, alpha, delta): ({step1_recovery_rate_pre_alpha:.6f}, {step1_recovery_rate_alpha:.6f}, {step1_recovery_rate_delta:.6f})"
        )
        print(
            f"Initial hosp: {step1_hosp_m0:.6f}, Initial deaths: {step1_deaths_m0:.6f}"
        )
        print(f"NLL: {result_step1.fun:.4f}")
        print()

    ### Step 2: Estimate variance parameters with fixed non-variance parameters###

    if verbose:
        print("=" * 50)
        print("STEP 2: Optimize variance parameters (fixed non-variance)")
        print("=" * 50)

    result_step2 = minimize(
        lambda params: joint_infected_hosp_death_negative_loglike(
            (
                params[0],
                step1_beta_pre_alpha,
                step1_beta_alpha,
                step1_beta_delta,
                step1_inf_m0,
                params[1],
                params[2],
                params[3],
                step1_hosp_rate_pre_alpha,
                step1_hosp_rate_alpha,
                step1_hosp_rate_delta,
                step1_death_rate_pre_alpha,
                step1_death_rate_alpha,
                step1_death_rate_delta,
                step1_recovery_rate_pre_alpha,
                step1_recovery_rate_alpha,
                step1_recovery_rate_delta,
                step1_hosp_m0,
                step1_deaths_m0,
            ),
            df=df,
            infected_col=infected_col,
            hosp_col=hosp_col,
            death_col=death_col,
            cycle_col=cycle_col,
            vaccination_col=vaccination_col,
            delayed_c_col=delayed_c_col,
            total_population=total_population,
            ascertainment_rate=ascertainment_rate,
            recovered_repopulation_rate=recovered_repopulation_rate,
            vacc_repopulation_rate=vacc_repopulation_rate,
            l2_weight=l2_weight,
            lambda_i=lambda_i,
            lambda_h=lambda_h,
            weight_i=weight_i,
            weight_h=weight_h,
            weight_d=weight_d,
        ),
        x0=(init_var_inf, init_var_hosp_hosp, init_var_hosp_inf, init_var_death),
        method="L-BFGS-B",
        bounds=[(1e-10, None), (1e-10, None), (1e-10, None), (1e-10, None)],
    )

    step2_var_inf, step2_var_hosp_hosp, step2_var_hosp_inf, step2_var_death = (
        result_step2.x
    )

    if verbose:
        print(f"Variance parameters:")
        print(f"  var_inf: {step2_var_inf:.6e}")
        print(f"  var_hosp_hosp: {step2_var_hosp_hosp:.6e}")
        print(f"  var_hosp_inf: {step2_var_hosp_inf:.6e}")
        print(f"  var_death: {step2_var_death:.6e}")
        print(f"NLL: {result_step2.fun:.4f}")
        print()

    ### Step 3: Either fix variance or optimize all parameters ###
    if verbose:
        print("=" * 50)
        if fixed_third_step_var:
            print(
                "STEP 3: Re-optimize non-variance parameters (fixed variance from step 2)"
            )
        else:
            print("STEP 3: Optimize ALL parameters together")
        print("=" * 50)

    if fixed_third_step_var:
        # Original behavior: fix variance, optimize non-variance parameters
        result_step3 = minimize(
            lambda params: joint_infected_hosp_death_negative_loglike(
                (
                    step2_var_inf,
                    params[0],
                    params[1],
                    params[2],
                    params[3],
                    step2_var_hosp_hosp,
                    step2_var_hosp_inf,
                    step2_var_death,
                    params[4],
                    params[5],
                    params[6],
                    params[7],
                    params[8],
                    params[9],
                    params[10],
                    params[11],
                    params[12],
                    params[13],
                    params[14],
                ),
                df=df,
                infected_col=infected_col,
                hosp_col=hosp_col,
                death_col=death_col,
                cycle_col=cycle_col,
                vaccination_col=vaccination_col,
                delayed_c_col=delayed_c_col,
                total_population=total_population,
                ascertainment_rate=ascertainment_rate,
                recovered_repopulation_rate=recovered_repopulation_rate,
                vacc_repopulation_rate=vacc_repopulation_rate,
                l2_weight=l2_weight,
                lambda_i=lambda_i,
                lambda_h=lambda_h,
                weight_i=weight_i,
                weight_h=weight_h,
                weight_d=weight_d,
            ),
            x0=(
                step1_beta_pre_alpha,
                step1_beta_alpha,
                step1_beta_delta,
                step1_inf_m0,
                step1_hosp_rate_pre_alpha,
                step1_hosp_rate_alpha,
                step1_hosp_rate_delta,
                step1_death_rate_pre_alpha,
                step1_death_rate_alpha,
                step1_death_rate_delta,
                step1_recovery_rate_pre_alpha,
                step1_recovery_rate_alpha,
                step1_recovery_rate_delta,
                step1_hosp_m0,
                step1_deaths_m0,
            ),
            method="L-BFGS-B",
            bounds=[
                (1e-6, 10.0),  # beta_pre_alpha
                (1e-6, 10.0),  # beta_alpha
                (1e-6, 10.0),  # beta_delta
                (0.1, 100.0),  # inf_m0
                (1e-6, 1.0),  # hosp_rate_pre_alpha
                (1e-6, 1.0),  # hosp_rate_alpha
                (1e-6, 1.0),  # hosp_rate_delta
                (1e-6, 1.0),  # death_rate_pre_alpha
                (1e-6, 1.0),  # death_rate_alpha
                (1e-6, 1.0),  # death_rate_delta
                (1e-6, 1.0),  # recovery_rate_pre_alpha
                (1e-6, 1.0),  # recovery_rate_alpha
                (1e-6, 1.0),  # recovery_rate_delta
                (0.1, 100.0),  # hosp_m0
                (0.1, 100.0),  # deaths_m0
            ],
        )

        final_params = (
            step2_var_inf,
            result_step3.x[0],
            result_step3.x[1],
            result_step3.x[2],
            result_step3.x[3],
            step2_var_hosp_hosp,
            step2_var_hosp_inf,
            step2_var_death,
            result_step3.x[4],
            result_step3.x[5],
            result_step3.x[6],
            result_step3.x[7],
            result_step3.x[8],
            result_step3.x[9],
            result_step3.x[10],
            result_step3.x[11],
            result_step3.x[12],
            result_step3.x[13],
            result_step3.x[14],
        )
    else:
        result_step3 = minimize(
            lambda params: joint_infected_hosp_death_negative_loglike(
                params,
                df=df,
                infected_col=infected_col,
                hosp_col=hosp_col,
                death_col=death_col,
                cycle_col=cycle_col,
                vaccination_col=vaccination_col,
                delayed_c_col=delayed_c_col,
                total_population=total_population,
                ascertainment_rate=ascertainment_rate,
                recovered_repopulation_rate=recovered_repopulation_rate,
                vacc_repopulation_rate=vacc_repopulation_rate,
                l2_weight=l2_weight,
                lambda_i=lambda_i,
                lambda_h=lambda_h,
                weight_i=weight_i,
                weight_h=weight_h,
                weight_d=weight_d,
            ),
            x0=(
                step2_var_inf,
                step1_beta_pre_alpha,
                step1_beta_alpha,
                step1_beta_delta,
                step1_inf_m0,
                step2_var_hosp_hosp,
                step2_var_hosp_inf,
                step2_var_death,
                step1_hosp_rate_pre_alpha,
                step1_hosp_rate_alpha,
                step1_hosp_rate_delta,
                step1_death_rate_pre_alpha,
                step1_death_rate_alpha,
                step1_death_rate_delta,
                step1_recovery_rate_pre_alpha,
                step1_recovery_rate_alpha,
                step1_recovery_rate_delta,
                step1_hosp_m0,
                step1_deaths_m0,
            ),
            method="L-BFGS-B",
            bounds=[
                (1e-10, None),  # var_inf
                (1e-6, 10.0),  # beta_pre_alpha
                (1e-6, 10.0),  # beta_alpha
                (1e-6, 10.0),  # beta_delta
                (0.1, 100.0),  # inf_m0
                (1e-10, None),  # var_hosp_hosp
                (1e-10, None),  # var_hosp_inf
                (1e-10, None),  # var_death
                (1e-6, 1.0),  # hosp_rate_pre_alpha
                (1e-6, 1.0),  # hosp_rate_alpha
                (1e-6, 1.0),  # hosp_rate_delta
                (1e-6, 1.0),  # death_rate_pre_alpha
                (1e-6, 1.0),  # death_rate_alpha
                (1e-6, 1.0),  # death_rate_delta
                (1e-6, 1.0),  # recovery_rate_pre_alpha
                (1e-6, 1.0),  # recovery_rate_alpha
                (1e-6, 1.0),  # recovery_rate_delta
                (0.1, 100.0),  # hosp_m0
                (0.1, 100.0),  # deaths_m0
            ],
        )

        final_params = result_step3.x

    if verbose:
        print("FINAL PARAMETERS:")
        print(f"Variance parameters:")
        print(f"  var_inf: {final_params[0]:.6e}")
        print(f"  var_hosp_hosp: {final_params[5]:.6e}")
        print(f"  var_hosp_inf: {final_params[6]:.6e}")
        print(f"  var_death: {final_params[7]:.6e}")
        print(
            f"Beta (pre-alpha, alpha, delta): ({final_params[1]:.6f}, {final_params[2]:.6f}, {final_params[3]:.6f})"
        )
        print(f"Initial infections: {final_params[4]:.6f}")
        print(
            f"Hosp rates (pre-alpha, alpha, delta): ({final_params[8]:.6f}, {final_params[9]:.6f}, {final_params[10]:.6f})"
        )
        print(
            f"Death rates (pre-alpha, alpha, delta): ({final_params[11]:.6f}, {final_params[12]:.6f}, {final_params[13]:.6f})"
        )
        print(
            f"Recovery rates (pre-alpha, alpha, delta): ({final_params[14]:.6f}, {final_params[15]:.6f}, {final_params[16]:.6f})"
        )
        print(
            f"Initial hosp: {final_params[17]:.6f}, Initial deaths: {final_params[18]:.6f}"
        )
        print(f"Final NLL: {result_step3.fun:.4f}")
        if fixed_third_step_var:
            print("(Variance parameters were FIXED in step 3)")
        else:
            print("(ALL parameters were optimized in step 3)")
        print("=" * 50)

    return final_params, result_step3.fun


def plot_joint_predictions_with_ci(
    result,
    df,
    infected_col="I",
    hosp_col="H",
    death_col="D",
    cycle_col="cycle",
    vaccination_col="VaccFull",
    delayed_c_col="c_delayed",
    total_population=total_population,
    ascertainment_rate=default_ascertainment_rate,
    recovered_repopulation_rate=default_recovered_repopulation_rate,
    vacc_repopulation_rate=default_vaccinated_repopulation_rate,
    lambda_i=0.5,
    lambda_h=0.5,
    alpha=0.05,
    show_ci=True,
    title: Optional[str] = None,
):
    """
    Plot joint MLE predictions for infections, hospitalizations, and deaths with confidence intervals.
    Uses compute_joint_compartment_dynamics for efficient reuse of computation logic.
    """

    ## Compute the compartment dynamics
    dynamics = compute_joint_compartment_dynamics(
        params=result,
        df=df,
        infected_col=infected_col,
        hosp_col=hosp_col,
        death_col=death_col,
        cycle_col=cycle_col,
        vaccination_col=vaccination_col,
        delayed_c_col=delayed_c_col,
        total_population=total_population,
        ascertainment_rate=ascertainment_rate,
        recovered_repopulation_rate=recovered_repopulation_rate,
        vacc_repopulation_rate=vacc_repopulation_rate,
        lambda_i=lambda_i,
        lambda_h=lambda_h,
    )

    m_inf = dynamics["m_inf"]
    m_hosp = dynamics["m_hosp"]
    m_death = dynamics["m_death"]
    v_inf = dynamics["v_inf"]
    v_hosp = dynamics["v_hosp"]
    v_death = dynamics["v_death"]

    df_reset = df.copy()

    # Pred arrays
    infected_pred = m_inf
    hosp_pred = m_hosp
    deaths_pred = m_death
    infected_var = v_inf
    hosp_var = v_hosp
    deaths_var = v_death

    ar_adj_infected_col = f"{infected_col}_AR_adj"
    if ar_adj_infected_col not in df_reset.columns:
        df_reset = handle_ascertainment_rate(
            df_reset,
            ascertainment_rate=ascertainment_rate,
            infected_col=infected_col,
            output_col=ar_adj_infected_col,
        )

    hosp_diff_col = f"{hosp_col}_diff"
    if hosp_diff_col not in df_reset.columns:
        df_reset[hosp_diff_col] = df_reset[hosp_col].diff()

    initial_hosp_level = df_reset[hosp_col].iloc[0]
    hosp_pred_cumulative = np.cumsum(
        np.concatenate([[initial_hosp_level], hosp_pred[1:]])
    )

    infected_cum_obs = df_reset[ar_adj_infected_col].cumsum().values
    infected_cum_pred = np.cumsum(infected_pred)

    ## Plotting ##
    fig, axes = plt.subplots(5, 1, figsize=(14, 20))

    ## Calculate confidence intervals only if needed
    if show_ci:
        z_score = norm.ppf(1 - alpha / 2)

        infected_std = np.sqrt(infected_var)
        infected_ci_lower = np.maximum(infected_pred - z_score * infected_std, 0)
        infected_ci_upper = infected_pred + z_score * infected_std

        infected_cum_var = np.cumsum(infected_var)
        infected_cum_std = np.sqrt(infected_cum_var)
        infected_cum_ci_lower = np.maximum(
            infected_cum_pred - z_score * infected_cum_std, 0
        )
        infected_cum_ci_upper = infected_cum_pred + z_score * infected_cum_std

        hosp_std = np.sqrt(hosp_var)
        hosp_ci_lower = (
            hosp_pred - z_score * hosp_std
        )
        hosp_ci_upper = hosp_pred + z_score * hosp_std

        hosp_cum_ci_lower = hosp_pred_cumulative - z_score * hosp_std
        hosp_cum_ci_upper = hosp_pred_cumulative + z_score * hosp_std

        deaths_std = np.sqrt(deaths_var)
        deaths_ci_lower = np.maximum(deaths_pred - z_score * deaths_std, 0)
        deaths_ci_upper = deaths_pred + z_score * deaths_std

    ## Plot infection
    axes[0].plot(
        df_reset.index,
        df_reset[ar_adj_infected_col],
        "o-",
        color="blue",
        label="Observed",
        alpha=0.7,
    )
    axes[0].plot(
        df_reset.index, infected_pred, "s-", color="red", label="Predicted", alpha=0.8
    )
    if show_ci:
        axes[0].fill_between(
            df_reset.index,
            infected_ci_lower,
            infected_ci_upper,
            color="red",
            alpha=0.2,
            label=f"{int((1-alpha)*100)}% CI",
        )
    axes[0].set_ylabel("Infected Count")
    axes[0].set_title(
        f"{'Joint MLE: ' if not title else title + ' - '}Infections (λ={lambda_i})"
    )
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Plot cumulative infections
    axes[1].plot(
        df_reset.index,
        infected_cum_obs,
        "o-",
        color="blue",
        label="Observed Cum",
        alpha=0.7,
    )
    axes[1].plot(
        df_reset.index,
        infected_cum_pred,
        "s-",
        color="red",
        label="Predicted Cum",
        alpha=0.8,
    )
    if show_ci:
        axes[1].fill_between(
            df_reset.index,
            infected_cum_ci_lower,
            infected_cum_ci_upper,
            color="red",
            alpha=0.2,
            label=f"{int((1-alpha)*100)}% CI",
        )
    axes[1].set_ylabel("Cumulative Infections")
    axes[1].set_title(
        f"{'Joint MLE: ' if not title else title + ' - '}Cumulative Infections"
    )
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Plot hospitalization differences 
    valid_idx = df_reset[hosp_diff_col].notna()
    axes[2].plot(
        df_reset.index[valid_idx],
        df_reset[hosp_diff_col][valid_idx],
        "o-",
        color="blue",
        label="Observed Diff",
        alpha=0.7,
    )
    axes[2].plot(
        df_reset.index, hosp_pred, "s-", color="red", label="Predicted Diff", alpha=0.8
    )
    if show_ci:
        axes[2].fill_between(
            df_reset.index,
            hosp_ci_lower,
            hosp_ci_upper,
            color="red",
            alpha=0.2,
            label=f"{int((1-alpha)*100)}% CI",
        )
    axes[2].set_ylabel("Hospitalizations (Differences)")
    axes[2].set_title(
        f"{'Joint MLE: ' if not title else title + ' - '}Hospitalizations Differences (λ={lambda_h})"
    )
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    # Plot hospitalization cumulative totals
    axes[3].plot(
        df_reset.index,
        df_reset[hosp_col],
        "o-",
        color="blue",
        label="Observed Total",
        alpha=0.7,
    )
    axes[3].plot(
        df_reset.index,
        hosp_pred_cumulative,
        "s-",
        color="red",
        label="Predicted Total",
        alpha=0.8,
    )
    if show_ci:
        axes[3].fill_between(
            df_reset.index,
            hosp_cum_ci_lower,
            hosp_cum_ci_upper,
            color="red",
            alpha=0.2,
            label=f"{int((1-alpha)*100)}% CI",
        )
    axes[3].set_ylabel("Hospitalizations (Total)")
    axes[3].set_title(
        f"{'Joint MLE: ' if not title else title + ' - '}Hospitalizations Total"
    )
    axes[3].legend()
    axes[3].grid(True, alpha=0.3)

    # Plot deaths
    axes[4].plot(
        df_reset.index,
        df_reset[death_col],
        "o-",
        color="blue",
        label="Observed",
        alpha=0.7,
    )
    axes[4].plot(
        df_reset.index, deaths_pred, "s-", color="red", label="Predicted", alpha=0.8
    )
    if show_ci:
        axes[4].fill_between(
            df_reset.index,
            deaths_ci_lower,
            deaths_ci_upper,
            color="red",
            alpha=0.2,
            label=f"{int((1-alpha)*100)}% CI",
        )
    axes[4].set_xlabel("Date")
    axes[4].set_ylabel("New Deaths")
    axes[4].set_title(f"{'Joint MLE: ' if not title else title + ' - '}New Deaths")
    axes[4].legend()
    axes[4].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    # return fig


def plot_joint_predictions_with_ci_cz(
    result,
    df,
    infected_col="I",
    hosp_col="H",
    death_col="D",
    cycle_col="cycle",
    vaccination_col="VaccFull",
    delayed_c_col="c_delayed",
    total_population=total_population,
    ascertainment_rate=default_ascertainment_rate,
    recovered_repopulation_rate=default_recovered_repopulation_rate,
    vacc_repopulation_rate=default_vaccinated_repopulation_rate,
    lambda_i=0.5,
    lambda_h=0.5,
    alpha=0.05,
    show_ci=True,
    title: Optional[str] = None,
):
    """
    Plot joint MLE predictions with labels and titles translated to Czech.
    Otherwise identical to plot_joint_predictions_with_ci.
    Same as plot_joint_predictions_with_ci, but with Czech labels.
    """

    dynamics = compute_joint_compartment_dynamics(
        params=result,
        df=df,
        infected_col=infected_col,
        hosp_col=hosp_col,
        death_col=death_col,
        cycle_col=cycle_col,
        vaccination_col=vaccination_col,
        delayed_c_col=delayed_c_col,
        total_population=total_population,
        ascertainment_rate=ascertainment_rate,
        recovered_repopulation_rate=recovered_repopulation_rate,
        vacc_repopulation_rate=vacc_repopulation_rate,
        lambda_i=lambda_i,
        lambda_h=lambda_h,
    )

    m_inf = dynamics["m_inf"]
    m_hosp = dynamics["m_hosp"]
    m_death = dynamics["m_death"]
    v_inf = dynamics["v_inf"]
    v_hosp = dynamics["v_hosp"]
    v_death = dynamics["v_death"]

    df_reset = df.copy()

    infected_pred = m_inf
    hosp_pred = m_hosp
    deaths_pred = m_death
    infected_var = v_inf
    hosp_var = v_hosp
    deaths_var = v_death

    ar_adj_infected_col = f"{infected_col}_AR_adj"
    if ar_adj_infected_col not in df_reset.columns:
        df_reset = handle_ascertainment_rate(
            df_reset,
            ascertainment_rate=ascertainment_rate,
            infected_col=infected_col,
            output_col=ar_adj_infected_col,
        )

    hosp_diff_col = f"{hosp_col}_diff"
    if hosp_diff_col not in df_reset.columns:
        df_reset[hosp_diff_col] = df_reset[hosp_col].diff()

    initial_hosp_level = df_reset[hosp_col].iloc[0]
    hosp_pred_cumulative = np.cumsum(
        np.concatenate([[initial_hosp_level], hosp_pred[1:]])
    )

    infected_cum_obs = df_reset[ar_adj_infected_col].cumsum().values
    infected_cum_pred = np.cumsum(infected_pred)

    fig, axes = plt.subplots(5, 1, figsize=(14, 20))

    if show_ci:
        z_score = norm.ppf(1 - alpha / 2)

        infected_std = np.sqrt(infected_var)
        infected_ci_lower = np.maximum(infected_pred - z_score * infected_std, 0)
        infected_ci_upper = infected_pred + z_score * infected_std

        infected_cum_var = np.cumsum(infected_var)
        infected_cum_std = np.sqrt(infected_cum_var)
        infected_cum_ci_lower = np.maximum(
            infected_cum_pred - z_score * infected_cum_std, 0
        )
        infected_cum_ci_upper = infected_cum_pred + z_score * infected_cum_std

        hosp_std = np.sqrt(hosp_var)
        hosp_ci_lower = (
            hosp_pred - z_score * hosp_std
        )  # allow negatives for differences
        hosp_ci_upper = hosp_pred + z_score * hosp_std

        hosp_cum_ci_lower = hosp_pred_cumulative - z_score * hosp_std
        hosp_cum_ci_upper = hosp_pred_cumulative + z_score * hosp_std

        deaths_std = np.sqrt(deaths_var)
        deaths_ci_lower = np.maximum(deaths_pred - z_score * deaths_std, 0)
        deaths_ci_upper = deaths_pred + z_score * deaths_std

    axes[0].plot(
        df_reset.index,
        df_reset[ar_adj_infected_col],
        "o-",
        color="blue",
        label="Pozorované",
        alpha=0.7,
    )
    axes[0].plot(
        df_reset.index,
        infected_pred,
        "s-",
        color="red",
        label="Predikované",
        alpha=0.8,
    )
    if show_ci:
        axes[0].fill_between(
            df_reset.index,
            infected_ci_lower,
            infected_ci_upper,
            color="red",
            alpha=0.2,
            label=f"{int((1-alpha)*100)}% IS",
        )
    axes[0].set_ylabel("Počet nakažených")
    axes[0].set_title(
        f"{'Sdružené MLE: ' if not title else title + ' - '}Nákazy (λ={lambda_i})"
    )
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(
        df_reset.index,
        infected_cum_obs,
        "o-",
        color="blue",
        label="Pozorované kumul.",
        alpha=0.7,
    )
    axes[1].plot(
        df_reset.index,
        infected_cum_pred,
        "s-",
        color="red",
        label="Predikované kumul.",
        alpha=0.8,
    )
    if show_ci:
        axes[1].fill_between(
            df_reset.index,
            infected_cum_ci_lower,
            infected_cum_ci_upper,
            color="red",
            alpha=0.2,
            label=f"{int((1-alpha)*100)}% IS",
        )
    axes[1].set_ylabel("Kumulativní počet nakažených")
    axes[1].set_title(
        f"{'Sdružené MLE: ' if not title else title + ' - '}Kumulativní nákazy"
    )
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    valid_idx = df_reset[hosp_diff_col].notna()
    axes[2].plot(
        df_reset.index[valid_idx],
        df_reset[hosp_diff_col][valid_idx],
        "o-",
        color="blue",
        label="Pozorované rozdíly",
        alpha=0.7,
    )
    axes[2].plot(
        df_reset.index,
        hosp_pred,
        "s-",
        color="red",
        label="Predikované rozdíly",
        alpha=0.8,
    )
    if show_ci:
        axes[2].fill_between(
            df_reset.index,
            hosp_ci_lower,
            hosp_ci_upper,
            color="red",
            alpha=0.2,
            label=f"{int((1-alpha)*100)}% IS",
        )
    axes[2].set_ylabel("Hospitalizace (rozdíly)")
    axes[2].set_title(
        f"{'Sdružené MLE: ' if not title else title + ' - '}Rozdíly hospitalizací (λ={lambda_h})"
    )
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    axes[3].plot(
        df_reset.index,
        df_reset[hosp_col],
        "o-",
        color="blue",
        label="Pozorované celkem",
        alpha=0.7,
    )
    axes[3].plot(
        df_reset.index,
        hosp_pred_cumulative,
        "s-",
        color="red",
        label="Predikované celkem",
        alpha=0.8,
    )
    if show_ci:
        axes[3].fill_between(
            df_reset.index,
            hosp_cum_ci_lower,
            hosp_cum_ci_upper,
            color="red",
            alpha=0.2,
            label=f"{int((1-alpha)*100)}% IS",
        )
    axes[3].set_ylabel("Hospitalizace (celkem)")
    axes[3].set_title(
        f"{'Sdružené MLE: ' if not title else title + ' - '}Celkové hospitalizace"
    )
    axes[3].legend()
    axes[3].grid(True, alpha=0.3)

    axes[4].plot(
        df_reset.index,
        df_reset[death_col],
        "o-",
        color="blue",
        label="Pozorované",
        alpha=0.7,
    )
    axes[4].plot(
        df_reset.index,
        deaths_pred,
        "s-",
        color="red",
        label="Predikované",
        alpha=0.8,
    )
    if show_ci:
        axes[4].fill_between(
            df_reset.index,
            deaths_ci_lower,
            deaths_ci_upper,
            color="red",
            alpha=0.2,
            label=f"{int((1-alpha)*100)}% IS",
        )
    axes[4].set_xlabel("Datum")
    axes[4].set_ylabel("Nové úmrtí")
    axes[4].set_title(
        f"{'Sdružené MLE: ' if not title else title + ' - '}Nová úmrtí"
    )
    axes[4].legend()
    axes[4].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    # return fig


def plot_compartment_values(
    result,
    df,
    infected_col="I",
    hosp_col="H",
    death_col="D",
    cycle_col="cycle",
    vaccination_col="VaccFull",
    delayed_c_col="c_delayed",
    total_population=total_population,
    ascertainment_rate=default_ascertainment_rate,
    recovered_repopulation_rate=default_recovered_repopulation_rate,
    vacc_repopulation_rate=default_vaccinated_repopulation_rate,
    lambda_i=0.5,
    lambda_h=0.5,
    title: Optional[str] = None,
):
    """
    Plot all intermediary compartment values from compute_joint_compartment_dynamics.
    Includes predicted means, variances, and compartment states (S, V, R).
    """

    # Use the refactored core computation function
    dynamics = compute_joint_compartment_dynamics(
        params=result,
        df=df,
        infected_col=infected_col,
        hosp_col=hosp_col,
        death_col=death_col,
        cycle_col=cycle_col,
        vaccination_col=vaccination_col,
        delayed_c_col=delayed_c_col,
        total_population=total_population,
        ascertainment_rate=ascertainment_rate,
        recovered_repopulation_rate=recovered_repopulation_rate,
        vacc_repopulation_rate=vacc_repopulation_rate,
        lambda_i=lambda_i,
        lambda_h=lambda_h,
    )

    m_inf = dynamics["m_inf"]
    m_hosp = dynamics["m_hosp"]
    m_death = dynamics["m_death"]
    v_inf = dynamics["v_inf"]
    v_hosp = dynamics["v_hosp"]
    v_death = dynamics["v_death"]
    s_track = dynamics["susceptible"]
    v_track = dynamics["vaccinated"]
    r_track = dynamics["recovered"]
    check_series = dynamics.get("check_series")

    # Reset index for plotting
    df_reset = df.reset_index(drop=True)

    ## Plotting ##
    fig, axes = plt.subplots(5, 2, figsize=(16, 20))

    # Row 1: Predicted means
    axes[0, 0].plot(
        df_reset.index, m_inf, "s-", color="red", linewidth=2, label="Predicted Mean"
    )
    axes[0, 0].set_ylabel("Predicted Infections")
    axes[0, 0].set_title("Predicted Infections Mean (m_inf)")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()

    axes[0, 1].plot(
        df_reset.index, m_hosp, "s-", color="green", linewidth=2, label="Predicted Mean"
    )
    axes[0, 1].set_ylabel("Predicted Hospitalizations")
    axes[0, 1].set_title("Predicted Hosp Differences Mean (m_hosp)")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()

    # Row 2: Variances
    axes[1, 0].plot(
        df_reset.index, v_inf, "o-", color="blue", linewidth=2, label="Variance"
    )
    axes[1, 0].set_ylabel("Variance")
    axes[1, 0].set_title("Infection Variance (v_inf)")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()

    axes[1, 1].plot(
        df_reset.index, v_hosp, "o-", color="purple", linewidth=2, label="Variance"
    )
    axes[1, 1].set_ylabel("Variance")
    axes[1, 1].set_title("Hosp Variance (v_hosp)")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()

    # Row 3: Death mean and variance
    axes[2, 0].plot(
        df_reset.index,
        m_death,
        "s-",
        color="darkred",
        linewidth=2,
        label="Predicted Mean",
    )
    axes[2, 0].set_ylabel("Predicted Deaths")
    axes[2, 0].set_title("Predicted Deaths Mean (m_death)")
    axes[2, 0].grid(True, alpha=0.3)
    axes[2, 0].legend()

    axes[2, 1].plot(
        df_reset.index, v_death, "o-", color="orange", linewidth=2, label="Variance"
    )
    axes[2, 1].set_ylabel("Variance")
    axes[2, 1].set_title("Death Variance (v_death)")
    axes[2, 1].grid(True, alpha=0.3)
    axes[2, 1].legend()

    # Row 4: Compartment states
    axes[3, 0].plot(
        df_reset.index, s_track, "o-", color="brown", linewidth=2, label="Susceptible"
    )
    axes[3, 0].plot(
        df_reset.index, v_track, "s-", color="cyan", linewidth=2, label="Vaccinated"
    )
    axes[3, 0].plot(
        df_reset.index, r_track, "^-", color="magenta", linewidth=2, label="Recovered"
    )
    axes[3, 0].set_ylabel("Population Count")
    axes[3, 0].set_xlabel("Time Index")
    axes[3, 0].set_title("Compartment States Over Time (S, V, R)")
    axes[3, 0].legend()
    axes[3, 0].grid(True, alpha=0.3)

    # Row 4, Col 2: S+V+R check
    axes[3, 1].plot(
        df_reset.index,
        s_track + v_track + r_track,
        "o-",
        color="black",
        linewidth=2,
        label="S + V + R",
    )
    axes[3, 1].axhline(
        y=total_population,
        color="gray",
        linestyle="--",
        linewidth=2,
        label=f"Total Population ({total_population})",
    )
    axes[3, 1].set_ylabel("Population Count")
    axes[3, 1].set_xlabel("Time Index")
    axes[3, 1].set_title("Compartment Sum Check (S+V+R vs Total)")
    axes[3, 1].legend()
    axes[3, 1].grid(True, alpha=0.3)

    # Row 5, Col 1: Full SIHDVR check series
    if check_series is not None:
        axes[4, 0].plot(
            df_reset.index,
            check_series,
            "o-",
            color="blue",
            linewidth=2,
            label="S+I+H+D+V+R",
        )
        axes[4, 0].axhline(
            y=total_population,
            color="red",
            linestyle="--",
            linewidth=2,
            label=f"Total Population ({total_population})",
        )
        axes[4, 0].set_ylabel("Population Count")
        axes[4, 0].set_xlabel("Time Index")
        axes[4, 0].set_title("Population Balance (S+I+H+D+V+R)")
        axes[4, 0].legend()
        axes[4, 0].grid(True, alpha=0.3)
    else:
        axes[4, 0].axis("off")

    # return fig


########################
### Simulation Funcs ###
########################


def means_based_simulation(
    params: tuple,
    df: pd.DataFrame,
    start_index: int = 0,
    infected_col: str = "I",
    hosp_col: str = "H",
    death_col: str = "D",
    cycle_col: str = "cycle",
    vaccination_col: str = "VaccFull",
    delayed_c_col: str = "c_delayed",
    dominant_variant_col: str = "dominant_variant",
    total_population: int = total_population,
    ascertainment_rate: float = default_ascertainment_rate,
    recovered_repopulation_rate: float = default_recovered_repopulation_rate,
    vacc_repopulation_rate: float = default_vaccinated_repopulation_rate,
) -> dict:
    """
    Simulate the evolution of all 6 compartments (S, I, R, H, D, V) using means-based dynamics.

    This function simulates forward from a specified starting point, using actual observed values
    up to that point as baseline, then simulating forward based on the model equations.
    """

    # Unpack parameters
    (
        var_inf,
        beta_pre_alpha,
        beta_alpha,
        beta_delta,
        inf_m0,
        var_hosp_hosp,
        var_hosp_inf,
        var_death,
        hosp_rate_pre_alpha,
        hosp_rate_alpha,
        hosp_rate_delta,
        death_rate_pre_alpha,
        death_rate_alpha,
        death_rate_delta,
        recovery_rate_pre_alpha,
        recovery_rate_alpha,
        recovery_rate_delta,
        hosp_m0,
        deaths_m0,
    ) = params

    beta_variant_selector = {
        "pre-alpha": beta_pre_alpha,
        "alpha": beta_alpha,
        "delta": beta_delta,
    }
    hosp_rate_variant_selector = {
        "pre-alpha": hosp_rate_pre_alpha,
        "alpha": hosp_rate_alpha,
        "delta": hosp_rate_delta,
    }
    death_rate_variant_selector = {
        "pre-alpha": death_rate_pre_alpha,
        "alpha": death_rate_alpha,
        "delta": death_rate_delta,
    }
    recovery_rate_variant_selector = {
        "pre-alpha": recovery_rate_pre_alpha,
        "alpha": recovery_rate_alpha,
        "delta": recovery_rate_delta,
    }

    df = df.copy()
    df = df.reset_index(drop=True)

    ar_adj_infected_col = f"{infected_col}_AR_adj"
    df = handle_ascertainment_rate(
        df,
        ascertainment_rate=ascertainment_rate,
        infected_col=infected_col,
        output_col=ar_adj_infected_col,
    )

    T = len(df)

    # Initialize arrays
    S = np.zeros(T) 
    I = np.zeros(T) 
    R = np.zeros(T) 
    H = np.zeros(T) 
    D_cum = np.zeros(T) 
    V = np.zeros(T) 

    I_diff = np.zeros(T) 
    H_diff = np.zeros(T) 
    D_diff = np.zeros(T) 

    ## Compute vacc increments
    vac_incr = df[vaccination_col].diff().fillna(0).values

    ## Initialize the compartments
    if start_index == 0:
        I[0] = inf_m0
        H[0] = hosp_m0
        D_cum[0] = 0.0
        D_diff[0] = deaths_m0
        V[0] = float(df[vaccination_col].iloc[0])
        R[0] = 0.0
        S[0] = total_population - I[0] - H[0] - V[0] - R[0]

        I_diff[0] = I[0]
        H_diff[0] = H[0]
    else:
        for t in range(start_index + 1):
            I[t] = df.loc[t, ar_adj_infected_col]
            H[t] = df.loc[t, hosp_col]
            D_diff[t] = df.loc[t, death_col]
            D_cum[t] = df.loc[:t, death_col].sum()
            V[t] = df.loc[t, vaccination_col]

            if t > 0:
                I_diff[t] = I[t]  
                H_diff[t] = H[t] - H[t - 1]
            else:
                I_diff[0] = I[0]
                H_diff[0] = H[0]

        # Compute R and S at start_index using the same logic as in compute_joint_compartment_dynamics
        # We need to track recovered over time leading up to start_index
        current_recovered = 0.0
        for t in range(1, start_index + 1):
            prev_variant = df.loc[t - 1, dominant_variant_col]
            prev_recovery_rate = _select_variant_param(
                prev_variant, recovery_rate_variant_selector
            )

            ## Compute newly recovered
            prev_I = df.loc[t - 1, ar_adj_infected_col]
            hosp_change = H_diff[t]
            deaths = D_diff[t]
            newly_recovered = prev_I - hosp_change - deaths

            # Apply repopulation
            recovered_returning_to_susc = (
                recovered_repopulation_rate * current_recovered
            )
            current_recovered = max(
                0, current_recovered + newly_recovered - recovered_returning_to_susc
            )

        R[start_index] = current_recovered
        S[start_index] = (
            total_population
            - I[start_index]
            - H[start_index]
            - D_cum[start_index]
            - V[start_index]
            - R[start_index]
        )
        S[start_index] = max(0, S[start_index])

        # Fill in S, R, V for earlier time steps (backward reconstruction)
        for t in range(start_index):
            R[t] = 0.0  
            S[t] = total_population - I[t] - H[t] - D_cum[t] - V[t] - R[t]
            S[t] = max(0, S[t])

    ## Simulate forward from start_index + 1 to T
    for t in range(start_index + 1, T):
        prev_variant = df.loc[t - 1, dominant_variant_col]
        prev_beta = _select_variant_param(prev_variant, beta_variant_selector)
        prev_hosp_rate = _select_variant_param(prev_variant, hosp_rate_variant_selector)
        prev_death_rate = _select_variant_param(
            prev_variant, death_rate_variant_selector
        )
        prev_recovery_rate = _select_variant_param(
            prev_variant, recovery_rate_variant_selector
        )

        # Simulate new infections (using mean equation)
        I_diff[t] = (
            prev_beta
            * S[t - 1]
            * df.loc[t - 1, cycle_col]
            * df.loc[t - 1, delayed_c_col]
            * I[t - 1]
            / total_population
        )
        I[t] = I_diff[t]  

        ## Simulate hospitalization changes
        H_diff[t] = (prev_hosp_rate * I[t - 1]) - (
            prev_recovery_rate + prev_death_rate
        ) * H[t - 1]
        H[t] = H[t - 1] + H_diff[t]
        H[t] = max(0, H[t])  

        ## Simulate deaths
        D_diff[t] = prev_death_rate * H[t]
        D_cum[t] = D_cum[t - 1] + D_diff[t]

        ## Update Recovered
        newly_recovered = I[t - 1] - H_diff[t] - D_diff[t]
        recovered_returning_to_susc = recovered_repopulation_rate * R[t - 1]
        R[t] = R[t - 1] + newly_recovered - recovered_returning_to_susc
        R[t] = max(0, R[t])

        ## Update Vaccinated
        newly_vaccinated = vac_incr[t]
        vacc_returning_to_susc = vacc_repopulation_rate * V[t - 1]
        V[t] = V[t - 1] + newly_vaccinated - vacc_returning_to_susc
        V[t] = max(0, V[t])

        ## Update Susceptible
        S[t] = total_population - I[t] - H[t] - D_cum[t] - V[t] - R[t]
        S[t] = max(0, S[t])

    return {
        "S": S,
        "I": I,
        "R": R,
        "H": H,
        "D": D_cum,
        "V": V,
        "I_diff": I_diff,
        "H_diff": H_diff,
        "D_diff": D_diff,
        "df": df,
        "ar_adj_infected_col": ar_adj_infected_col,
        "start_index": start_index,
    }


def randomized_mean_variance_simulation(
    params: tuple,
    df: pd.DataFrame,
    start_index: int = 0,
    infected_col: str = "I",
    hosp_col: str = "H",
    death_col: str = "D",
    cycle_col: str = "cycle",
    vaccination_col: str = "VaccFull",
    delayed_c_col: str = "c_delayed",
    dominant_variant_col: str = "dominant_variant",
    total_population: int = total_population,
    ascertainment_rate: float = default_ascertainment_rate,
    recovered_repopulation_rate: float = default_recovered_repopulation_rate,
    vacc_repopulation_rate: float = default_vaccinated_repopulation_rate,
    lambda_i: float = 0.5,
    random_seed: int = None,
) -> dict:
    """
    Simulate the evolution of all 6 compartments (S, I, R, H, D, V) using randomized mean-variance dynamics.

    This function is currently not used, but has been experimented with in the past

    This function extends means_based_simulation by:
    1. Computing variances at each time step based on current simulated state
    2. Sampling from normal distributions N(mean, variance) instead of using pure means
    3. Returning all time series including sampled values and recorded variances

    This function simulates forward from a specified starting point, using actual observed values
    up to that point as baseline, then simulating forward by sampling from the model's predicted
    distributions.
    """
    if random_seed is not None:
        np.random.seed(random_seed)

    (
        var_inf,
        beta_pre_alpha,
        beta_alpha,
        beta_delta,
        inf_m0,
        var_hosp_hosp,
        var_hosp_inf,
        var_death,
        hosp_rate_pre_alpha,
        hosp_rate_alpha,
        hosp_rate_delta,
        death_rate_pre_alpha,
        death_rate_alpha,
        death_rate_delta,
        recovery_rate_pre_alpha,
        recovery_rate_alpha,
        recovery_rate_delta,
        hosp_m0,
        deaths_m0,
    ) = params

    beta_variant_selector = {
        "pre-alpha": beta_pre_alpha,
        "alpha": beta_alpha,
        "delta": beta_delta,
    }
    hosp_rate_variant_selector = {
        "pre-alpha": hosp_rate_pre_alpha,
        "alpha": hosp_rate_alpha,
        "delta": hosp_rate_delta,
    }
    death_rate_variant_selector = {
        "pre-alpha": death_rate_pre_alpha,
        "alpha": death_rate_alpha,
        "delta": death_rate_delta,
    }
    recovery_rate_variant_selector = {
        "pre-alpha": recovery_rate_pre_alpha,
        "alpha": recovery_rate_alpha,
        "delta": recovery_rate_delta,
    }

    df_work = df.copy()
    df_work = df_work.reset_index(drop=True)

    ar_adj_infected_col = f"{infected_col}_AR_adj"
    df_work = handle_ascertainment_rate(
        df_work,
        ascertainment_rate=ascertainment_rate,
        infected_col=infected_col,
        output_col=ar_adj_infected_col,
    )

    T = len(df_work)

    S = np.zeros(T)  
    I = np.zeros(T)  
    R = np.zeros(T)  
    H = np.zeros(T)  
    D_cum = np.zeros(T)  
    V = np.zeros(T)  

    I_diff = np.zeros(T)  
    H_diff = np.zeros(T)  
    D_diff = np.zeros(T)  

    v_inf_track = np.zeros(T)
    v_hosp_track = np.zeros(T)
    v_death_track = np.zeros(T)

    vac_incr = df_work[vaccination_col].diff().fillna(0).values

    ## Initialise compartments
    if start_index == 0:
        I[0] = inf_m0
        H[0] = hosp_m0
        D_cum[0] = 0.0
        D_diff[0] = deaths_m0
        V[0] = float(df_work[vaccination_col].iloc[0])
        R[0] = 0.0
        S[0] = total_population - I[0] - H[0] - V[0] - R[0]

        I_diff[0] = I[0]
        H_diff[0] = H[0]
    else:
        for t in range(start_index + 1):
            I[t] = df_work.loc[t, ar_adj_infected_col]
            H[t] = df_work.loc[t, hosp_col]
            D_diff[t] = df_work.loc[t, death_col]
            D_cum[t] = df_work.loc[:t, death_col].sum()
            V[t] = df_work.loc[t, vaccination_col]

            if t > 0:
                I_diff[t] = I[t]
                H_diff[t] = H[t] - H[t - 1]
            else:
                I_diff[0] = I[0]
                H_diff[0] = H[0]

        current_recovered = 0.0
        for t in range(1, start_index + 1):
            prev_variant = df_work.loc[t - 1, dominant_variant_col]
            prev_recovery_rate = _select_variant_param(
                prev_variant, recovery_rate_variant_selector
            )

            prev_I = df_work.loc[t - 1, ar_adj_infected_col]
            hosp_change = H_diff[t]
            deaths = D_diff[t]
            newly_recovered = prev_I - hosp_change - deaths

            recovered_returning_to_susc = (
                recovered_repopulation_rate * current_recovered
            )
            current_recovered = max(
                0, current_recovered + newly_recovered - recovered_returning_to_susc
            )

        R[start_index] = current_recovered
        S[start_index] = (
            total_population
            - I[start_index]
            - H[start_index]
            - D_cum[start_index]
            - V[start_index]
            - R[start_index]
        )
        S[start_index] = max(0, S[start_index])

        for t in range(start_index):
            R[t] = 0.0
            S[t] = total_population - I[t] - H[t] - D_cum[t] - V[t] - R[t]
            S[t] = max(0, S[t])

    for t in range(start_index + 1, T):
        prev_variant = df_work.loc[t - 1, dominant_variant_col]
        prev_beta = _select_variant_param(prev_variant, beta_variant_selector)
        prev_hosp_rate = _select_variant_param(prev_variant, hosp_rate_variant_selector)
        prev_death_rate = _select_variant_param(
            prev_variant, death_rate_variant_selector
        )
        prev_recovery_rate = _select_variant_param(
            prev_variant, recovery_rate_variant_selector
        )

        mean_inf_t = (
            prev_beta
            * S[t - 1]
            * df_work.loc[t - 1, cycle_col]
            * df_work.loc[t - 1, delayed_c_col]
            / total_population
            * I[t - 1]
        )

        mean_hosp_t = (prev_hosp_rate * I[t - 1]) - (
            prev_recovery_rate + prev_death_rate
        ) * H[t - 1]

        mean_death_t = prev_death_rate * H[t]

        # v_inf[t] = var_inf * (current_susc * cycle * delayed_c * last_infections / total_population)
        v_inf_t = var_inf * (
            S[t - 1]
            * df_work.loc[t - 1, cycle_col]
            * df_work.loc[t - 1, delayed_c_col]
            * I[t - 1]
            / total_population
        )

        # v_hosp[t] = (var_hosp_hosp * hosp[t-1]) + (var_hosp_inf * last_infections)
        v_hosp_t = (var_hosp_hosp * H[t - 1]) + (var_hosp_inf * I[t - 1])

        # v_death[t] = var_death * hosp[t]
        v_death_t = var_death * H[t]

        v_inf_t = max(v_inf_t, 1e-10)
        v_hosp_t = max(v_hosp_t, 1e-10)
        v_death_t = max(v_death_t, 1e-10)

        v_inf_track[t] = v_inf_t
        v_hosp_track[t] = v_hosp_t
        v_death_track[t] = v_death_t

        I_diff[t] = np.random.normal(mean_inf_t, np.sqrt(v_inf_t))
        I_diff[t] = max(0, I_diff[t])  
        I[t] = I_diff[t]

        H_diff[t] = np.random.normal(mean_hosp_t, np.sqrt(v_hosp_t))
        H[t] = H[t - 1] + H_diff[t]
        H[t] = max(0, H[t])  

        D_diff[t] = np.random.normal(mean_death_t, np.sqrt(v_death_t))
        D_diff[t] = max(0, D_diff[t])  
        D_cum[t] = D_cum[t - 1] + D_diff[t]

        newly_recovered = I[t - 1] - H_diff[t] - D_diff[t]
        recovered_returning_to_susc = recovered_repopulation_rate * R[t - 1]
        R[t] = R[t - 1] + newly_recovered - recovered_returning_to_susc
        R[t] = max(0, R[t])

        newly_vaccinated = vac_incr[t]
        vacc_returning_to_susc = vacc_repopulation_rate * V[t - 1]
        V[t] = V[t - 1] + newly_vaccinated - vacc_returning_to_susc
        V[t] = max(0, V[t])

        S[t] = total_population - I[t] - H[t] - D_cum[t] - V[t] - R[t]
        S[t] = max(0, S[t])

    return {
        "S": S,
        "I": I,
        "R": R,
        "H": H,
        "D": D_cum,
        "V": V,
        "I_diff": I_diff,
        "H_diff": H_diff,
        "D_diff": D_diff,
        "df": df_work,
        "ar_adj_infected_col": ar_adj_infected_col,
        "start_index": start_index,
        "variances": {
            "v_inf": v_inf_track,
            "v_hosp": v_hosp_track,
            "v_death": v_death_track,
        },
    }


def plot_simulation_dynamics(
    simulation_results: dict,
    df: pd.DataFrame = None,
    infected_col: str = "I",
    hosp_col: str = "H",
    death_col: str = "D",
    show_observed: bool = True,
    total_population: int = total_population,
    title: str = None,
    figsize: tuple = (16, 16),
):
    """
    Plot the simulated dynamics of all 6 compartments (S, I, R, H, D, V).
    """

    S = simulation_results["S"]
    I = simulation_results["I"]
    R = simulation_results["R"]
    H = simulation_results["H"]
    D = simulation_results["D"]
    V = simulation_results["V"]
    I_diff = simulation_results["I_diff"]
    H_diff = simulation_results["H_diff"]
    D_diff = simulation_results["D_diff"]
    start_index = simulation_results["start_index"]

    T = len(S)
    time_idx = np.arange(T)

    # Create figure with subplots (5 rows, 2 columns)
    fig, axes = plt.subplots(5, 2, figsize=figsize)

    # Mark the start of simulation
    start_line_props = {
        "color": "red",
        "linestyle": "--",
        "linewidth": 2,
        "alpha": 0.5,
        "label": f"Simulation Start (t={start_index})",
    }

    # Row 1, Col 1: Susceptible
    axes[0, 0].plot(
        time_idx, S, "o-", color="brown", linewidth=2, label="Susceptible (Simulated)"
    )
    if start_index > 0:
        axes[0, 0].axvline(x=start_index, **start_line_props)
    axes[0, 0].set_ylabel("Population Count")
    axes[0, 0].set_title("Susceptible Population (S)")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Row 1, Col 2: Infected (AR-adjusted)
    axes[0, 1].plot(
        time_idx,
        I,
        "s-",
        color="red",
        linewidth=2,
        label="Infected (Simulated, AR-adjusted)",
    )
    if show_observed and df is not None:
        ar_adj_col = simulation_results["ar_adj_infected_col"]
        if ar_adj_col in df.columns:
            axes[0, 1].plot(
                time_idx,
                df[ar_adj_col].values,
                "x--",
                color="darkred",
                alpha=0.5,
                label="Infected (Observed, AR-adjusted)",
            )
    if start_index > 0:
        axes[0, 1].axvline(x=start_index, **start_line_props)
    axes[0, 1].set_ylabel("AR-Adjusted Infected Count")
    axes[0, 1].set_title("Infected Population (I, AR-adjusted)")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # Row 2, Col 1: Recovered
    axes[1, 0].plot(
        time_idx, R, "^-", color="magenta", linewidth=2, label="Recovered (Simulated)"
    )
    if start_index > 0:
        axes[1, 0].axvline(x=start_index, **start_line_props)
    axes[1, 0].set_ylabel("Population Count")
    axes[1, 0].set_title("Recovered Population (R)")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # Row 2, Col 2: Hospitalized
    axes[1, 1].plot(
        time_idx, H, "D-", color="orange", linewidth=2, label="Hospitalized (Simulated)"
    )
    if show_observed and df is not None and hosp_col in df.columns:
        axes[1, 1].plot(
            time_idx,
            df[hosp_col].values,
            "x--",
            color="darkorange",
            alpha=0.5,
            label="Hospitalized (Observed)",
        )
    if start_index > 0:
        axes[1, 1].axvline(x=start_index, **start_line_props)
    axes[1, 1].set_ylabel("Hospitalized Count")
    axes[1, 1].set_title("Hospitalized Population (H)")
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    # Row 3, Col 1: Deaths (cumulative)
    axes[2, 0].plot(
        time_idx,
        D,
        "v-",
        color="black",
        linewidth=2,
        label="Deaths Cumulative (Simulated)",
    )
    if show_observed and df is not None and death_col in df.columns:
        D_cum_obs = df[death_col].cumsum().values
        axes[2, 0].plot(
            time_idx,
            D_cum_obs,
            "x--",
            color="gray",
            alpha=0.5,
            label="Deaths Cumulative (Observed)",
        )
    if start_index > 0:
        axes[2, 0].axvline(x=start_index, **start_line_props)
    axes[2, 0].set_ylabel("Cumulative Deaths")
    axes[2, 0].set_title("Cumulative Deaths (D)")
    axes[2, 0].legend()
    axes[2, 0].grid(True, alpha=0.3)

    # Row 3, Col 2: Vaccinated
    axes[2, 1].plot(
        time_idx,
        V,
        "p-",
        color="cyan",
        linewidth=2,
        label="Vaccinated (Effective with waning effects)",
    )
    if show_observed and df is not None:
        vac_col = "VaccFull"
        if vac_col in df.columns:
            axes[2, 1].plot(
                time_idx,
                df[vac_col].values,
                "x--",
                color="darkcyan",
                alpha=0.5,
                label="Vaccinated (Total reported without waning)",
            )
    if start_index > 0:
        axes[2, 1].axvline(x=start_index, **start_line_props)
    axes[2, 1].set_ylabel("Vaccinated Count")
    axes[2, 1].set_title("Vaccinated Population (V)")
    axes[2, 1].legend()
    axes[2, 1].grid(True, alpha=0.3)

    # Row 4, Col 1: New Deaths (differentiated)
    axes[3, 0].plot(
        time_idx,
        D_diff,
        "o-",
        color="darkred",
        linewidth=2,
        label="New Deaths (Simulated)",
    )
    if show_observed and df is not None and death_col in df.columns:
        axes[3, 0].plot(
            time_idx,
            df[death_col].values,
            "x--",
            color="crimson",
            alpha=0.5,
            label="New Deaths (Observed)",
        )
    if start_index > 0:
        axes[3, 0].axvline(x=start_index, **start_line_props)
    axes[3, 0].set_ylabel("New Deaths per Time Step")
    axes[3, 0].set_xlabel("Time Index")
    axes[3, 0].set_title("New Deaths (D_diff)")
    axes[3, 0].legend()
    axes[3, 0].grid(True, alpha=0.3)

    # Row 4, Col 2: Population balance check
    total_accounted = S + I + R + H + V + D
    axes[3, 1].plot(
        time_idx, total_accounted, "o-", color="blue", linewidth=2, label="S+I+R+H+V+D"
    )
    axes[3, 1].axhline(
        y=total_population,
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Total Population ({total_population})",
    )
    if start_index > 0:
        axes[3, 1].axvline(x=start_index, **start_line_props)
    axes[3, 1].set_ylabel("Population Count")
    axes[3, 1].set_xlabel("Time Index")
    axes[3, 1].set_title("Population Balance Check")
    axes[3, 1].legend()
    axes[3, 1].grid(True, alpha=0.3)

    # Row 5, Col 1: All compartments stacked
    axes[4, 0].plot(time_idx, S, "-", linewidth=2, label="S", alpha=0.7)
    axes[4, 0].plot(time_idx, I, "-", linewidth=2, label="I", alpha=0.7)
    axes[4, 0].plot(time_idx, R, "-", linewidth=2, label="R", alpha=0.7)
    axes[4, 0].plot(time_idx, H, "-", linewidth=2, label="H", alpha=0.7)
    axes[4, 0].plot(time_idx, V, "-", linewidth=2, label="V", alpha=0.7)
    if start_index > 0:
        axes[4, 0].axvline(x=start_index, **start_line_props)
    axes[4, 0].set_ylabel("Population Count")
    axes[4, 0].set_xlabel("Time Index")
    axes[4, 0].set_title("All Compartments Over Time")
    axes[4, 0].legend()
    axes[4, 0].grid(True, alpha=0.3)

    # Row 5, Col 2: Hospitalization differences
    axes[4, 1].plot(
        time_idx,
        H_diff,
        "D-",
        color="darkorange",
        linewidth=2,
        label="H_diff (Simulated)",
    )
    if show_observed and df is not None and hosp_col in df.columns:
        H_diff_obs = df[hosp_col].diff().fillna(0).values
        axes[4, 1].plot(
            time_idx,
            H_diff_obs,
            "x--",
            color="orange",
            alpha=0.5,
            label="H_diff (Observed)",
        )
    if start_index > 0:
        axes[4, 1].axvline(x=start_index, **start_line_props)
    axes[4, 1].set_ylabel("Hospitalization Change")
    axes[4, 1].set_xlabel("Time Index")
    axes[4, 1].set_title("Hospitalization Differences (H_diff)")
    axes[4, 1].legend()
    axes[4, 1].grid(True, alpha=0.3)

    if title:
        fig.suptitle(title, fontsize=16, fontweight="bold")

    plt.tight_layout()
    plt.show()
