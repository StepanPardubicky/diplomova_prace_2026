"""
Module containing functions for maximum likelihood estimation (MLE).
Not part of the production workflow - seved as prior work for model estimation
"""

from typing import Optional

import numpy as np
from scipy.optimize import minimize
import pandas as pd
from scipy.stats import norm
import matplotlib.pyplot as plt

from config.constants import total_population

#########################################
### Negative Log-Likelihood Functions ###
#########################################



def negative_loglike_infected(
    params: tuple,
    df: pd.DataFrame,
    infected_col: str = "I",
    conj_inf_var_col: str = "conj_no_adj",
    conj_inf_mean_col: str = "conj_J",
) -> float:
    """
    Compute the negative log-likelihood for infected data assuming normal distribution.
    Used for MLE parameter estimation via scipy.optimize.minimize.
    """
    var_inf, beta_pre_alpha, beta_alpha, beta_delta = params

    variances = var_inf * df[conj_inf_var_col]

    means = (
        beta_pre_alpha
        * df[conj_inf_mean_col]
        * (df["dominant_variant"] == "pre-alpha").astype(int)
        + beta_alpha
        * df[conj_inf_mean_col]
        * (df["dominant_variant"] == "alpha").astype(int)
        + beta_delta
        * df[conj_inf_mean_col]
        * (df["dominant_variant"] == "delta").astype(int)
    )

    loglike_var = np.sum(np.log(variances))
    loglike_mean = np.sum((df[infected_col] - means) ** 2 / variances)

    nll = loglike_var + loglike_mean

    return nll


def negative_loglike_infected_v2(
    params: tuple,
    df: pd.DataFrame,
    infected_col: str = "I",
    conj_inf_col: str = "conj_J",
) -> float:
    """
    Compute the negative log-likelihood for infected data assuming normal distribution.
    Used for MLE parameter estimation via scipy.optimize.minimize.

    V2 - Alter variance computation so that variance scales with seasonal adjustment and contact rate.
    """
    var_inf, beta_pre_alpha, beta_alpha, beta_delta = params

    variances = var_inf * df[conj_inf_col]

    means = (
        beta_pre_alpha
        * df[conj_inf_col]
        * (df["dominant_variant"] == "pre-alpha").astype(int)
        + beta_alpha
        * df[conj_inf_col]
        * (df["dominant_variant"] == "alpha").astype(int)
        + beta_delta
        * df[conj_inf_col]
        * (df["dominant_variant"] == "delta").astype(int)
    )

    loglike_var = np.sum(np.log(variances))
    loglike_mean = np.sum((df[infected_col] - means) ** 2 / variances)

    nll = loglike_var + loglike_mean

    return nll


def negative_loglike_hosp_and_deaths(
    params: tuple,
    df: pd.DataFrame,
    hosp_col: str = "H",
    deaths_col: str = "D",
    hosp_diff_col: str = "H_diff",
    infected_col: str = "I",
) -> float:
    """
    Compute the negative log-likelihood for hospitalizations and deaths data assuming normal distribution.
    Used for MLE parameter estimation via scipy.optimize.minimize.
    """
    (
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
    ) = params

    hosp_variances = var_hosp_hosp * df[hosp_col] + var_hosp_inf * df[infected_col]

    death_variances = var_death * df[hosp_col]

    hosp_variances = np.maximum(hosp_variances, 1e-8)
    death_variances = np.maximum(death_variances, 1e-8)

    hosp_means = (
        (
            hosp_rate_pre_alpha * df[infected_col]
            - (recovery_rate_pre_alpha + death_rate_pre_alpha) * df[hosp_col]
        )
        * (df["dominant_variant"] == "pre-alpha").astype(int)
        + (
            hosp_rate_alpha * df[infected_col]
            - (recovery_rate_alpha + death_rate_alpha) * df[hosp_col]
        )
        * (df["dominant_variant"] == "alpha").astype(int)
        + (
            hosp_rate_delta * df[infected_col]
            - (recovery_rate_delta + death_rate_delta) * df[hosp_col]
        )
        * (df["dominant_variant"] == "delta").astype(int)
    )

    death_means = (
        death_rate_pre_alpha
        * df[hosp_col]
        * (df["dominant_variant"] == "pre-alpha").astype(int)
        + death_rate_alpha
        * df[hosp_col]
        * (df["dominant_variant"] == "alpha").astype(int)
        + death_rate_delta
        * df[hosp_col]
        * (df["dominant_variant"] == "delta").astype(int)
    )

    loglike_hosp_var = np.sum(np.log(hosp_variances))
    loglike_death_var = np.sum(np.log(death_variances))

    loglike_hosp_mean = np.sum((df[hosp_diff_col] - hosp_means) ** 2 / hosp_variances)
    loglike_death_mean = np.sum((df[deaths_col] - death_means) ** 2 / death_variances)

    ## Total Gausian NLL from hospitalizations and deaths
    nll = loglike_hosp_var + loglike_death_var + loglike_hosp_mean + loglike_death_mean

    return nll


def negative_loglike_infected_with_ascertainment(
    params: tuple,
    df_base: pd.DataFrame,
    infected_col: str = "I",
    vaccination_col: str = "VaccFull",
    total_pop: int = total_population,
    cycle_col: str = "cycle",
    contact_rate_col: str = "c",
    contact_rate_weeks_delay: int = 2,
    vac_reduc_col: str = "vacc_reduc",
) -> float:
    """
    Calculate the negative log-likelihood for an infectious disease model with ascertainment correction.
    This function computes the negative log-likelihood for observed infection data, accounting for
    under-reporting (ascertainment bias), vaccination effects, variant-specific transmission rates,
    and time-varying contact patterns.
    """
    var_inf, beta_pre_alpha, beta_alpha, beta_delta, ascertainment_rate = params

    I_AR_adj = df_base[infected_col] / ascertainment_rate
    I_cumsum_AR = I_AR_adj.cumsum()

    S = total_pop - I_cumsum_AR - df_base[vaccination_col]
    S = np.maximum(S, 0)

    conj_J = (
        df_base[infected_col]
        * S
        * df_base[cycle_col]
        * df_base[contact_rate_col].shift(contact_rate_weeks_delay)
        * df_base[vac_reduc_col]
    ) / total_pop
    conj_no_adj = (df_base[infected_col] * S) / total_pop

    conj_J = conj_J.fillna(0)

    variances = var_inf * conj_no_adj
    variances = np.maximum(variances, 1e-10)

    means = (
        beta_pre_alpha
        * conj_J
        * (df_base["dominant_variant"] == "pre-alpha").astype(int)
        + beta_alpha * conj_J * (df_base["dominant_variant"] == "alpha").astype(int)
        + beta_delta * conj_J * (df_base["dominant_variant"] == "delta").astype(int)
    )

    # Compute negative log-likelihood
    loglike_var = np.sum(np.log(variances))
    loglike_mean = np.sum((df_base[infected_col] - means) ** 2 / variances)

    nll = loglike_var + loglike_mean

    return nll


def negative_loglike_infected_lambda(
    params: tuple,
    df: pd.DataFrame,
    infected_col: str = "I",
    susceptible_col: str = "S_Vacc_Removed",
    # susceptible_col: str = "S",
    cycle_col: str = "cycle",
    delayed_contact_rate_col: str = "c_delay",
    total_population: int = total_population,
    lambda_: float = 0.5,
) -> float:
    """
    Log likelihood function for the semi-deterministic approach replacing infection term with a convex combination of observed infections and model-predicted infections.
    Lambda_ is the weight given to observed infections. 0 <= lambda_ <= 1.
    Lambda_ = 1 corresponds to fully observed infections, while lambda_ = 0 corresponds to fully model-predicted infections.
    """
    if not 0.0 <= lambda_ <= 1.0:
        raise ValueError(f"lambda_ must be between 0 and 1 (inclusive), got {lambda_!r}")
    var_inf, beta_pre_alpha, beta_alpha, beta_delta, m0 = params

    T = len(df)
    m = np.zeros(T)
    deltaJ_hat = np.zeros(T)
    m[0] = m0
    variances = np.zeros(T)

    deltaJ_hat[0] = lambda_ * df.loc[df.index[0], infected_col] + (1 - lambda_) * (m[0])

    for t in range(1, T):
        # Compute previous beta_0 based on dominant variant
        prev_beta = (
            beta_pre_alpha
            if df.loc[df.index[t - 1], "dominant_variant"] == "pre-alpha"
            else (
                beta_alpha
                if df.loc[df.index[t - 1], "dominant_variant"] == "alpha"
                else beta_delta
            )
        )

        conj_inf_t = (
            (
                lambda_ * df.loc[df.index[t - 1], infected_col]
                + (1 - lambda_) * (m[t - 1])
            )
            * df.loc[df.index[t - 1], susceptible_col]
            * df.loc[df.index[t - 1], cycle_col]
            * df.loc[df.index[t - 1], delayed_contact_rate_col]
            # * df.loc[df.index[t-1], vac_reduc_col]
            / total_population
        )

        raw_conj_inf_t = (
            df.loc[df.index[t - 1], infected_col]
            * df.loc[df.index[t - 1], susceptible_col]
            * df.loc[df.index[t - 1], cycle_col]
            * df.loc[df.index[t - 1], delayed_contact_rate_col]
            # * df.loc[df.index[t-1], vac_reduc_col]
            / total_population
        )

        m[t] = prev_beta * conj_inf_t

        # deltaJ_hat[t] = lambda_ * df.loc[df.index[t], infected_col] + (1 - lambda_) * (m[t])

        variances[t] = var_inf * raw_conj_inf_t

    variances = np.maximum(
        variances, 1e-10
    )

    loglike_var = np.sum(np.log(variances[1:]))
    loglike_mean = np.sum((df[infected_col][1:] - m[1:]) ** 2 / variances[1:])

    # loglike_var = np.sum(np.log(variances))
    # loglike_mean = np.sum((df[infected_col] - m)**2 / variances)

    nll = loglike_var + loglike_mean
    return nll


###########################################
### Three-Step MLE Estimation Functions ###
###########################################


def three_step_infected_mle(
    df: pd.DataFrame,
    infected_col: str = "I",
    conj_inf_var_col: str = "conj_no_adj",
    conj_inf_mean_col: str = "conj_J",
    initial_params: tuple = (1.0, 0.0001, 0.0001, 0.0001),
    verbose: bool = False,
) -> tuple[tuple[float, float, float, float], float]:
    """
    Perform three-step MLE estimation for infected data model.

    This function uses a three-step approach to estimate parameters:
    1. Fix variance, estimate beta parameters
    2. Fix beta parameters, estimate variance
    3. Estimate only beta parameters with fixed variance from step 2
    """
    initial_variance, initial_beta_pre_alpha, initial_beta_alpha, initial_beta_delta = (
        initial_params
    )

    result_step1 = minimize(
        lambda params: negative_loglike_infected(
            (initial_variance, params[0], params[1], params[2]),
            df,
            infected_col,
            conj_inf_var_col,
            conj_inf_mean_col,
        ),
        x0=(initial_beta_pre_alpha, initial_beta_alpha, initial_beta_delta),
        method="L-BFGS-B",
    )

    first_step_beta_pre_alpha, first_step_beta_alpha, first_step_beta_delta = (
        result_step1.x
    )

    if verbose:
        print("First Step Estimates:")
        print(f"Beta Pre-Alpha: {first_step_beta_pre_alpha}")
        print(f"Beta Alpha: {first_step_beta_alpha}")
        print(f"Beta Delta: {first_step_beta_delta}")

    result_step2 = minimize(
        lambda params: negative_loglike_infected(
            (
                params[0],
                first_step_beta_pre_alpha,
                first_step_beta_alpha,
                first_step_beta_delta,
            ),
            df,
            infected_col,
            conj_inf_var_col,
            conj_inf_mean_col,
        ),
        x0=(initial_variance,),
        method="L-BFGS-B",
    )

    second_step_variance = result_step2.x[0]

    if verbose:
        print("Second Step Estimate:")
        print(f"Variance: {second_step_variance}")

    result_step3 = minimize(
        lambda params: negative_loglike_infected(
            (second_step_variance, params[0], params[1], params[2]),
            df,
            infected_col,
            conj_inf_var_col,
            conj_inf_mean_col,
        ),
        x0=(
            first_step_beta_pre_alpha,
            first_step_beta_alpha,
            first_step_beta_delta,
        ),
        method="L-BFGS-B",
    )

    if verbose:
        print("Third Step Estimates:")
        print(f"Beta Pre-Alpha: {result_step3.x[0]}")
        print(f"Beta Alpha: {result_step3.x[1]}")
        print(f"Beta Delta: {result_step3.x[2]}")
        print(f"Optimal NLL Value: {result_step3.fun}")

    return (
        (
            second_step_variance,
            result_step3.x[0],
            result_step3.x[1],
            result_step3.x[2],
        ),
        result_step3.fun,
    )


def three_step_hosp_and_deaths_mle(
    df: pd.DataFrame,
    hosp_col: str = "H",
    deaths_col: str = "D",
    hosp_diff_col: str = "H_diff",
    infected_col: str = "I",
    initial_params: tuple = (
        1.0,  # var_hosp_hosp
        1.0,  # var_hosp_inf
        1.0,  # var_death
        0.01,  # hosp_rate_pre_alpha
        0.01,  # hosp_rate_alpha
        0.01,  # hosp_rate_delta
        0.01,  # death_rate_pre_alpha
        0.01,  # death_rate_alpha
        0.01,  # death_rate_delta
        0.01,  # recovery_rate_pre_alpha
        0.01,  # recovery_rate_alpha
        0.01,  # recovery_rate_delta
    ),
    verbose: bool = False,
) -> tuple[
    float, float, float, float, float, float, float, float, float, float, float, float
]:
    """
    Perform three-step MLE estimation for hospitalizations and deaths data model.

    This function uses a three-step approach to estimate parameters:
    1. Fix variances, estimate non-variance parameters
    2. Fix non-variance parameters, estimate variances
    3. Estimate only non-variance parameters with fixed variances from step 2
    """
    (
        initial_var_hosp_hosp,
        initial_var_hosp_inf,
        initial_var_death,
        initial_hosp_rate_pre_alpha,
        initial_hosp_rate_alpha,
        initial_hosp_rate_delta,
        initial_death_rate_pre_alpha,
        initial_death_rate_alpha,
        initial_death_rate_delta,
        initial_recovery_rate_pre_alpha,
        initial_recovery_rate_alpha,
        initial_recovery_rate_delta,
    ) = initial_params

    result_step1 = minimize(
        lambda params: negative_loglike_hosp_and_deaths(
            (
                initial_var_hosp_hosp,
                initial_var_hosp_inf,
                initial_var_death,
                params[0],
                params[1],
                params[2],
                params[3],
                params[4],
                params[5],
                params[6],
                params[7],
                params[8],
            ),
            df,
            hosp_col,
            deaths_col,
            hosp_diff_col,
            infected_col,
        ),
        x0=(
            initial_hosp_rate_pre_alpha,
            initial_hosp_rate_alpha,
            initial_hosp_rate_delta,
            initial_death_rate_pre_alpha,
            initial_death_rate_alpha,
            initial_death_rate_delta,
            initial_recovery_rate_pre_alpha,
            initial_recovery_rate_alpha,
            initial_recovery_rate_delta,
        ),
        method="L-BFGS-B",
    )

    (
        first_step_hosp_rate_pre_alpha,
        first_step_hosp_rate_alpha,
        first_step_hosp_rate_delta,
        first_step_death_rate_pre_alpha,
        first_step_death_rate_alpha,
        first_step_death_rate_delta,
        first_step_recovery_rate_pre_alpha,
        first_step_recovery_rate_alpha,
        first_step_recovery_rate_delta,
    ) = result_step1.x

    if verbose:
        print("First Step Estimates:")
        print(f"Hosp Rate Pre-Alpha: {first_step_hosp_rate_pre_alpha}")
        print(f"Hosp Rate Alpha: {first_step_hosp_rate_alpha}")
        print(f"Hosp Rate Delta: {first_step_hosp_rate_delta}")
        print(f"Death Rate Pre-Alpha: {first_step_death_rate_pre_alpha}")
        print(f"Death Rate Alpha: {first_step_death_rate_alpha}")
        print(f"Death Rate Delta: {first_step_death_rate_delta}")
        print(f"Recovery Rate Pre-Alpha: {first_step_recovery_rate_pre_alpha}")
        print(f"Recovery Rate Alpha: {first_step_recovery_rate_alpha}")
        print(f"Recovery Rate Delta: {first_step_recovery_rate_delta}")

    result_step2 = minimize(
        lambda params: negative_loglike_hosp_and_deaths(
            (
                params[0],
                params[1],
                params[2],
                first_step_hosp_rate_pre_alpha,
                first_step_hosp_rate_alpha,
                first_step_hosp_rate_delta,
                first_step_death_rate_pre_alpha,
                first_step_death_rate_alpha,
                first_step_death_rate_delta,
                first_step_recovery_rate_pre_alpha,
                first_step_recovery_rate_alpha,
                first_step_recovery_rate_delta,
            ),
            df,
            hosp_col,
            deaths_col,
            hosp_diff_col,
            infected_col,
        ),
        x0=(
            initial_var_hosp_hosp,
            initial_var_hosp_inf,
            initial_var_death,
        ),
        method="L-BFGS-B",
    )

    (
        second_step_var_hosp_hosp,
        second_step_var_hosp_inf,
        second_step_var_death,
    ) = result_step2.x

    if verbose:
        print("Second Step Estimates:")
        print(f"Variance Hosp-Hosp: {second_step_var_hosp_hosp}")
        print(f"Variance Hosp-Inf: {second_step_var_hosp_inf}")
        print(f"Variance Death: {second_step_var_death}")

    result_step3 = minimize(
        lambda params: negative_loglike_hosp_and_deaths(
            (
                second_step_var_hosp_hosp,
                second_step_var_hosp_inf,
                second_step_var_death,
                params[0],
                params[1],
                params[2],
                params[3],
                params[4],
                params[5],
                params[6],
                params[7],
                params[8],
            ),
            df,
            hosp_col,
            deaths_col,
            hosp_diff_col,
            infected_col,
        ),
        x0=(
            first_step_hosp_rate_pre_alpha,
            first_step_hosp_rate_alpha,
            first_step_hosp_rate_delta,
            first_step_death_rate_pre_alpha,
            first_step_death_rate_alpha,
            first_step_death_rate_delta,
            first_step_recovery_rate_pre_alpha,
            first_step_recovery_rate_alpha,
            first_step_recovery_rate_delta,
        ),
        method="L-BFGS-B",
    )

    if verbose:
        print("Third Step Estimates:")
        print(f"Hosp Rate Pre-Alpha: {result_step3.x[0]}")
        print(f"Hosp Rate Alpha: {result_step3.x[1]}")
        print(f"Hosp Rate Delta: {result_step3.x[2]}")
        print(f"Death Rate Pre-Alpha: {result_step3.x[3]}")
        print(f"Death Rate Alpha: {result_step3.x[4]}")
        print(f"Death Rate Delta: {result_step3.x[5]}")
        print(f"Recovery Rate Pre-Alpha: {result_step3.x[6]}")
        print(f"Recovery Rate Alpha: {result_step3.x[7]}")
        print(f"Recovery Rate Delta: {result_step3.x[8]}")
        print("-" * 30)
        print(f"Optimal NLL Value: {result_step3.fun}")
    return (
        (
            second_step_var_hosp_hosp,
            second_step_var_hosp_inf,
            second_step_var_death,
            result_step3.x[0],
            result_step3.x[1],
            result_step3.x[2],
            result_step3.x[3],
            result_step3.x[4],
            result_step3.x[5],
            result_step3.x[6],
            result_step3.x[7],
            result_step3.x[8],
        ),
        result_step3.fun,
    )


def three_step_infected_mle_with_variance_cap(
    df: pd.DataFrame,
    infected_col: str = "I",
    conj_inf_var_col: str = "conj_no_adj",
    conj_inf_mean_col: str = "conj_J",
    initial_params: tuple = (1.0, 0.0001, 0.0001, 0.0001),
    variance_cap: Optional[float] = None,
    verbose: bool = False,
) -> tuple[float, float, float, float]:
    """
    Perform three-step MLE estimation for infected data model with optional variance cap.

    This function uses a three-step approach to estimate parameters:
    1. Fix variance, estimate beta parameters
    2. Fix beta parameters, estimate variance (with optional cap)
    3. Estimate only beta parameters with fixed variance from step 2
    """
    initial_variance, initial_beta_pre_alpha, initial_beta_alpha, initial_beta_delta = (
        initial_params
    )

    result_step1 = minimize(
        lambda params: negative_loglike_infected(
            (initial_variance, params[0], params[1], params[2]),
            df,
            infected_col,
            conj_inf_var_col,
            conj_inf_mean_col,
        ),
        x0=(initial_beta_pre_alpha, initial_beta_alpha, initial_beta_delta),
        method="L-BFGS-B",
    )

    first_step_beta_pre_alpha, first_step_beta_alpha, first_step_beta_delta = (
        result_step1.x
    )

    if verbose:
        print("First Step Estimates:")
        print(f"Beta Pre-Alpha: {first_step_beta_pre_alpha}")
        print(f"Beta Alpha: {first_step_beta_alpha}")
        print(f"Beta Delta: {first_step_beta_delta}")

    var_bounds = (
        [(1e-10, variance_cap)] if variance_cap is not None else [(1e-10, None)]
    )

    result_step2 = minimize(
        lambda params: negative_loglike_infected(
            (
                params[0],
                first_step_beta_pre_alpha,
                first_step_beta_alpha,
                first_step_beta_delta,
            ),
            df,
            infected_col,
            conj_inf_var_col,
            conj_inf_mean_col,
        ),
        x0=(initial_variance,),
        method="L-BFGS-B",
        bounds=var_bounds,
    )

    second_step_variance = result_step2.x[0]

    if verbose:
        print("Second Step Estimate:")
        print(f"Variance: {second_step_variance}")

    result_step3 = minimize(
        lambda params: negative_loglike_infected(
            (second_step_variance, params[0], params[1], params[2]),
            df,
            infected_col,
            conj_inf_var_col,
            conj_inf_mean_col,
        ),
        x0=(
            first_step_beta_pre_alpha,
            first_step_beta_alpha,
            first_step_beta_delta,
        ),
        method="L-BFGS-B",
    )

    if verbose:
        print("Third Step Estimates:")
        print(f"Beta Pre-Alpha: {result_step3.x[0]}")
        print(f"Beta Alpha: {result_step3.x[1]}")
        print(f"Beta Delta: {result_step3.x[2]}")
        print("-" * 30)
        print(f"Optimal NLL Value: {result_step3.fun}")

    return (
        (
            second_step_variance,
            result_step3.x[0],
            result_step3.x[1],
            result_step3.x[2],
        ),
        result_step3.fun,
    )


def three_step_infected_mle_with_ascertainment(
    df: pd.DataFrame,
    infected_col: str = "I",
    vaccination_col: str = "VaccFull",
    initial_params: tuple = (1.0, 0.0001, 0.0001, 0.0001, 0.65),
    ascertainment_bounds: tuple = (0.6, 1.0),
    verbose: bool = False,
) -> tuple[tuple[float, float, float, float, float], float]:
    """
    Perform three-step MLE estimation with ascertainment rate parameter.
    """
    (
        initial_variance,
        initial_beta_pre_alpha,
        initial_beta_alpha,
        initial_beta_delta,
        initial_ascertainment_rate,
    ) = initial_params

    bounds = [
        (1e-10, None),  # variance
        (None, None),  # beta_pre_alpha
        (None, None),  # beta_alpha
        (None, None),  # beta_delta
        ascertainment_bounds,  # ascertainment_rate
    ]

    result_step1 = minimize(
        lambda params: negative_loglike_infected_with_ascertainment(
            (initial_variance, params[0], params[1], params[2], params[3]),
            df,
            infected_col,
            vaccination_col,
        ),
        x0=(
            initial_beta_pre_alpha,
            initial_beta_alpha,
            initial_beta_delta,
            initial_ascertainment_rate,
        ),
        method="L-BFGS-B",
        bounds=bounds[1:],
    )

    first_step_params = result_step1.x

    if verbose:
        print("Step 1 - Beta and Ascertainment Rate estimates:")
        print(f"Beta Pre-Alpha: {first_step_params[0]:.4f}")
        print(f"Beta Alpha: {first_step_params[1]:.4f}")
        print(f"Beta Delta: {first_step_params[2]:.4f}")
        print(f"Ascertainment Rate: {first_step_params[3]:.4f}")

    result_step2 = minimize(
        lambda params: negative_loglike_infected_with_ascertainment(
            (
                params[0],
                first_step_params[0],
                first_step_params[1],
                first_step_params[2],
                first_step_params[3],
            ),
            df,
            infected_col,
            vaccination_col,
        ),
        x0=(initial_variance),
        method="L-BFGS-B",
        bounds=[(1e-10, None)],
    )

    second_step_variance = result_step2.x[0]

    if verbose:
        print("Step 2 - Variance estimates:")
        print(f"Variance: {second_step_variance:.4f}")

    result_step3 = minimize(
        lambda params: negative_loglike_infected_with_ascertainment(
            (second_step_variance, params[0], params[1], params[2], params[3]),
            df,
            infected_col,
            vaccination_col,
        ),
        x0=(
            first_step_params[0],  # beta_pre_alpha
            first_step_params[1],  # beta_alpha
            first_step_params[2],  # beta_delta
            first_step_params[3],  # ascertainment rate
        ),
        method="L-BFGS-B",
        bounds=bounds[1:],
    )

    if verbose:
        print("Step 3 - Final estimates:")
        print(f"Variance: {second_step_variance:.4f}")
        print(f"Beta Pre-Alpha: {result_step3.x[0]:.4f}")
        print(f"Beta Alpha: {result_step3.x[1]:.4f}")
        print(f"Beta Delta: {result_step3.x[2]:.4f}")
        print(f"Ascertainment Rate: {result_step3.x[3]:.4f}")
        print("-" * 30)
        print(f"Negative Log-Likelihood: {result_step3.fun:.4f}")

    return (
        (
            second_step_variance,
            result_step3.x[0],  # beta_pre_alpha
            result_step3.x[1],  # beta_alpha
            result_step3.x[2],  # beta_delta
            result_step3.x[3],  # ascertainment rate
        ),
        result_step3.fun,
    )


def infected_mle_with_ascertainment(
    df: pd.DataFrame,
    infected_col: str = "I",
    vaccination_col: str = "VaccFull",
    initial_params: tuple = (1.0, 0.0001, 0.0001, 0.0001, 0.65),
    ascertainment_bounds: tuple = (0.6, 1.0),
    verbose: bool = False,
) -> tuple[tuple[float, float, float, float, float], float]:
    """
    Perform one-step MLE estimation with ascertainment rate parameter.
    """
    bounds = [
        (1e-10, None),  # variance
        (None, None),  # beta_pre_alpha
        (None, None),  # beta_alpha
        (None, None),  # beta_delta
        ascertainment_bounds,  # ascertainment_rate
    ]

    result = minimize(
        lambda params: negative_loglike_infected_with_ascertainment(
            params,
            df,
            infected_col,
            vaccination_col,
        ),
        x0=initial_params,
        method="L-BFGS-B",
        bounds=bounds,
    )

    if verbose:
        print("One-step MLE estimates:")
        print(f"Variance: {result.x[0]:.4f}")
        print(f"Beta Pre-Alpha: {result.x[1]:.4f}")
        print(f"Beta Alpha: {result.x[2]:.4f}")
        print(f"Beta Delta: {result.x[3]:.4f}")
        print(f"Ascertainment Rate: {result.x[4]:.4f}")
        print("-" * 30)
        print(f"Negative Log-Likelihood: {result.fun:.4f}")

    return (
        (
            result.x[0],  # variance
            result.x[1],  # beta_pre_alpha
            result.x[2],  # beta_alpha
            result.x[3],  # beta_delta
            result.x[4],  # ascertainment rate
        ),
        result.fun,
    )


def three_step_infected_mle_lambda(
    df: pd.DataFrame,
    infected_col: str = "I",
    susceptible_col: str = "S_Vacc_Removed",
    cycle_col: str = "cycle",
    delayed_contact_rate_col: str = "c_delay",
    total_population: int = total_population,
    vac_reduc_col: str = "vacc_reduc",
    lambda_: float = 0.5,
    initial_params: tuple = (1.0, 0.0001, 0.0001, 0.0001, 0.5),
    verbose: bool = False,
) -> tuple[tuple[float, float, float, float, float], float]:
    """
    Perform three-step MLE estimation for semi-deterministic infected data model.

    This function uses a three-step approach to estimate parameters:
    1. Fix variance, estimate beta parameters and m0
    2. Fix beta parameters and m0, estimate variance
    3. Estimate beta parameters and m0 with fixed variance from step 2
    """
    (
        initial_variance,
        initial_beta_pre_alpha,
        initial_beta_alpha,
        initial_beta_delta,
        initial_m0,
    ) = initial_params

    result_step1 = minimize(
        lambda params: negative_loglike_infected_lambda(
            (initial_variance, params[0], params[1], params[2], params[3]),
            df,
            infected_col,
            susceptible_col,
            cycle_col,
            delayed_contact_rate_col,
            total_population,
            vac_reduc_col,
            lambda_,
        ),
        x0=(initial_beta_pre_alpha, initial_beta_alpha, initial_beta_delta, initial_m0),
        method="L-BFGS-B",
    )

    (
        first_step_beta_pre_alpha,
        first_step_beta_alpha,
        first_step_beta_delta,
        first_step_m0,
    ) = result_step1.x

    if verbose:
        print("First Step Estimates:")
        print(f"Beta Pre-Alpha: {first_step_beta_pre_alpha:.6f}")
        print(f"Beta Alpha: {first_step_beta_alpha:.6f}")
        print(f"Beta Delta: {first_step_beta_delta:.6f}")
        print(f"m0: {first_step_m0:.6f}")
        print(f"NLL: {result_step1.fun:.4f}")
        print("-" * 30)

    result_step2 = minimize(
        lambda params: negative_loglike_infected_lambda(
            (
                params[0],
                first_step_beta_pre_alpha,
                first_step_beta_alpha,
                first_step_beta_delta,
                first_step_m0,
            ),
            df,
            infected_col,
            susceptible_col,
            cycle_col,
            delayed_contact_rate_col,
            total_population,
            vac_reduc_col,
            lambda_,
        ),
        x0=(initial_variance,),
        method="L-BFGS-B",
        bounds=[(1e-10, None)],  # Ensure positive variance
    )

    second_step_variance = result_step2.x[0]

    if verbose:
        print("Second Step Estimate:")
        print(f"Variance: {second_step_variance:.6f}")
        print(f"NLL: {result_step2.fun:.4f}")
        print("-" * 30)

    result_step3 = minimize(
        lambda params: negative_loglike_infected_lambda(
            (second_step_variance, params[0], params[1], params[2], params[3]),
            df,
            infected_col,
            susceptible_col,
            cycle_col,
            delayed_contact_rate_col,
            total_population,
            vac_reduc_col,
            lambda_,
        ),
        x0=(
            first_step_beta_pre_alpha,
            first_step_beta_alpha,
            first_step_beta_delta,
            first_step_m0,
        ),
        method="L-BFGS-B",
    )

    if verbose:
        print("Third Step Estimates:")
        print(f"Variance: {second_step_variance:.6f}")
        print(f"Beta Pre-Alpha: {result_step3.x[0]:.6f}")
        print(f"Beta Alpha: {result_step3.x[1]:.6f}")
        print(f"Beta Delta: {result_step3.x[2]:.6f}")
        print(f"m0: {result_step3.x[3]:.6f}")
        print(f"Final NLL: {result_step3.fun:.4f}")
        print("=" * 40)

    return (
        (
            second_step_variance,
            result_step3.x[0],  # beta_pre_alpha
            result_step3.x[1],  # beta_alpha
            result_step3.x[2],  # beta_delta
            result_step3.x[3],  # m0
        ),
        result_step3.fun,
    )


########################################
### Displaying MLE Results Functions ###
########################################


def _plot_predictions_with_ci(
    x,
    observed,
    predicted,
    ci_lower,
    ci_upper,
    alpha,
    observed_label,
    predicted_label,
    ylabel,
    title,
):
    """
    Helper function to create plots with predictions and confidence intervals.
    """
    plt.figure(figsize=(12, 8))

    plt.plot(x, observed, "o-", color="blue", label=observed_label, alpha=0.7)

    plt.plot(x, predicted, "s-", color="red", label=predicted_label, alpha=0.8)

    plt.fill_between(
        x,
        ci_lower,
        ci_upper,
        color="red",
        alpha=0.2,
        label=f"{int((1-alpha)*100)}% Confidence Interval",
    )

    plt.xlabel("Date")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


def plot_inf_mle_predictions_with_ci(
    result,
    df,
    infected_col="I",
    conj_inf_var_col="conj_no_adj",
    conj_inf_mean_col="conj_J",
    alpha=0.05,
    title: Optional[str] = None,
):
    """
    Plot MLE predictions with confidence intervals alongside original data.
    """

    var_inf, beta_pre_alpha, beta_alpha, beta_delta = result

    means = (
        beta_pre_alpha
        * df[conj_inf_mean_col]
        * (df["dominant_variant"] == "pre-alpha").astype(int)
        + beta_alpha
        * df[conj_inf_mean_col]
        * (df["dominant_variant"] == "alpha").astype(int)
        + beta_delta
        * df[conj_inf_mean_col]
        * (df["dominant_variant"] == "delta").astype(int)
    )

    variances = var_inf * df[conj_inf_var_col]
    std_devs = np.sqrt(variances)

    z_score = norm.ppf(1 - alpha / 2)
    ci_lower = means - z_score * std_devs
    ci_upper = means + z_score * std_devs

    _plot_predictions_with_ci(
        df.index,
        df[infected_col],
        means,
        ci_lower,
        ci_upper,
        alpha,
        "Observed",
        "Predicted",
        "Infected Count",
        (
            title
            if title is not None
            else "MLE Model: Predicted vs Observed Infections with Confidence Intervals"
        ),
    )

    print("Model Parameters:")
    print(f"var_inf: {var_inf:.2e}")
    print(f"beta_pre_alpha: {beta_pre_alpha:.4f}")
    print(f"beta_alpha: {beta_alpha:.4f}")
    print(f"beta_delta: {beta_delta:.4f}")


def plot_hosp_and_death_predictions_with_ci(
    result,
    df,
    hosp_col="H",
    deaths_col="D",
    hosp_diff_col="H_diff",
    infected_col="I",
    alpha=0.05,
    title: Optional[str] = None,
):
    """
    Plot MLE predictions for hospitalizations and deaths with confidence intervals alongside original data.
    """
    (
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
    ) = result

    hosp_means = (
        (
            hosp_rate_pre_alpha * df[infected_col]
            - (recovery_rate_pre_alpha + death_rate_pre_alpha) * df[hosp_col]
        )
        * (df["dominant_variant"] == "pre-alpha").astype(int)
        + (
            hosp_rate_alpha * df[infected_col]
            - (recovery_rate_alpha + death_rate_alpha) * df[hosp_col]
        )
        * (df["dominant_variant"] == "alpha").astype(int)
        + (
            hosp_rate_delta * df[infected_col]
            - (recovery_rate_delta + death_rate_delta) * df[hosp_col]
        )
        * (df["dominant_variant"] == "delta").astype(int)
    )

    death_means = (
        death_rate_pre_alpha
        * df[hosp_col]
        * (df["dominant_variant"] == "pre-alpha").astype(int)
        + death_rate_alpha
        * df[hosp_col]
        * (df["dominant_variant"] == "alpha").astype(int)
        + death_rate_delta
        * df[hosp_col]
        * (df["dominant_variant"] == "delta").astype(int)
    )

    hosp_variances = var_hosp_hosp * df[hosp_col] + var_hosp_inf * df[infected_col]
    hosp_std_devs = np.sqrt(hosp_variances)

    death_variances = var_death * df[hosp_col]
    death_std_devs = np.sqrt(death_variances)

    z_score = norm.ppf(1 - alpha / 2)
    hosp_ci_lower = hosp_means - z_score * hosp_std_devs
    hosp_ci_upper = hosp_means + z_score * hosp_std_devs

    death_ci_lower = death_means - z_score * death_std_devs
    death_ci_upper = death_means + z_score * death_std_devs

    _plot_predictions_with_ci(
        df.index,
        df[hosp_diff_col],
        hosp_means,
        hosp_ci_lower,
        hosp_ci_upper,
        alpha,
        "Observed Hospitalizations",
        "Predicted Hospitalizations",
        "Hospitalizations",
        (
            title + " - Hospitalizations"
            if title is not None
            else "MLE Model: Predicted vs Observed Hospitalizations with Confidence Intervals"
        ),
    )

    _plot_predictions_with_ci(
        df.index,
        df[deaths_col],
        death_means,
        death_ci_lower,
        death_ci_upper,
        alpha,
        "Observed Deaths",
        "Predicted Deaths",
        "Deaths",
        (
            title + " - Deaths"
            if title is not None
            else "MLE Model: Predicted vs Observed Deaths with Confidence Intervals"
        ),
    )

    print("Model Parameters:")
    print(f"var_hosp_hosp: {var_hosp_hosp:.2e}")
    print(f"var_hosp_inf: {var_hosp_inf:.2e}")
    print(f"var_death: {var_death:.2e}")
    print(f"hosp_rate_pre_alpha: {hosp_rate_pre_alpha:.4f}")
    print(f"hosp_rate_alpha: {hosp_rate_alpha:.4f}")
    print(f"hosp_rate_delta: {hosp_rate_delta:.4f}")
    print(f"death_rate_pre_alpha: {death_rate_pre_alpha:.4f}")
    print(f"death_rate_alpha: {death_rate_alpha:.4f}")
    print(f"death_rate_delta: {death_rate_delta:.4f}")
    print(f"recovery_rate_pre_alpha: {recovery_rate_pre_alpha:.4f}")
    print(f"recovery_rate_alpha: {recovery_rate_alpha:.4f}")
    print(f"recovery_rate_delta: {recovery_rate_delta:.4f}")


def plot_lambda_mle_predictions_with_ci(
    result,
    df,
    infected_col="I",
    susceptible_col="S_Vacc_Removed_repop_adjusted",
    cycle_col="cycle",
    delayed_contact_rate_col="c_delay",
    total_population=total_population,
    lambda_=0.5,
    alpha=0.05,
    title: Optional[str] = None,
):
    """
    Plot semi-deterministic MLE predictions with confidence intervals.
    """
    var_inf, beta_pre_alpha, beta_alpha, beta_delta, m0 = result

    T = len(df)
    m = np.zeros(T)
    variances = np.zeros(T)
    m[0] = m0

    for t in range(1, T):
        prev_beta = (
            beta_pre_alpha
            if df.loc[df.index[t - 1], "dominant_variant"] == "pre-alpha"
            else (
                beta_alpha
                if df.loc[df.index[t - 1], "dominant_variant"] == "alpha"
                else beta_delta
            )
        )

        conj_inf_t = (
            (lambda_ * df.loc[df.index[t - 1], infected_col] + (1 - lambda_) * m[t - 1])
            * df.loc[df.index[t - 1], susceptible_col]
            * df.loc[df.index[t - 1], cycle_col]
            * df.loc[df.index[t - 1], delayed_contact_rate_col]
            / total_population
        )

        raw_conj_inf_t = (
            df.loc[df.index[t - 1], infected_col]
            * df.loc[df.index[t - 1], susceptible_col]
            * df.loc[df.index[t - 1], cycle_col]
            * df.loc[df.index[t - 1], delayed_contact_rate_col]
            / total_population
        )

        m[t] = prev_beta * conj_inf_t
        variances[t] = var_inf * raw_conj_inf_t

    variances = np.maximum(variances, 1e-10)
    std_devs = np.sqrt(variances)

    z_score = norm.ppf(1 - alpha / 2)
    ci_lower = m - z_score * std_devs
    ci_upper = m + z_score * std_devs

    _plot_predictions_with_ci(
        df.index,
        df[infected_col],
        m,
        ci_lower,
        ci_upper,
        alpha,
        "Observed",
        "Semi-Deterministic Predicted",
        "Infected Count",
        (
            title
            if title
            else f"Semi-Deterministic MLE (λ={lambda_}): Predicted vs Observed Infections"
        ),
    )

    print("Semi-Deterministic Model Parameters:")
    print(f"var_inf: {var_inf:.2e}")
    print(f"beta_pre_alpha: {beta_pre_alpha:.4f}")
    print(f"beta_alpha: {beta_alpha:.4f}")
    print(f"beta_delta: {beta_delta:.4f}")
    print(f"m0: {m0:.4f}")
    print(f"lambda: {lambda_:.2f}")
