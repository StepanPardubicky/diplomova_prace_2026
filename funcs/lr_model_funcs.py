"""
Functions for preparing data, training and evaluating linear regression models (OLS, WLS, ...)
Not part of the production workflow
"""

from typing import Optional, Callable, Union
import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.nonparametric.smoothers_lowess import lowess
import matplotlib.pyplot as plt

from config.constants import total_population


def fit_linear_model(
    X: pd.DataFrame,
    y: Union[pd.Series, pd.DataFrame],
    fit_intercept: bool = True,
) -> sm.regression.linear_model.RegressionResultsWrapper:
    """
    Fits a linear regression model using statsmodels.
    """
    if fit_intercept:
        X = sm.add_constant(X)
    model = sm.OLS(y, X).fit()
    return model


def show_lm_results(
    model: sm.regression.linear_model.RegressionResultsWrapper,
    title: Optional[str] = None,
) -> None:
    """
    Displays estimated parameters with confidence intervals and p-values,
    and plots the residuals of the linear model with a LOWESS line.
    """
    if title is None:
        title = "Residuals vs Fitted Values"
    params = model.params
    conf = model.conf_int()
    pvals = model.pvalues

    results_df = pd.DataFrame(
        {"coef": params, "CI_lower": conf[0], "CI_upper": conf[1], "p-value": pvals}
    )
    print("Estimated parameters with 95% CI and p-values:")
    print(results_df)
    print(f"\nCoefficient of determination (R^2): {model.rsquared:.4f}")

    plt.figure(figsize=(10, 5))
    plt.scatter(model.fittedvalues, model.resid, alpha=0.7, label="Residuals")
    lowess_fit = lowess(model.resid, model.fittedvalues, frac=0.6)
    plt.plot(
        lowess_fit[:, 0], lowess_fit[:, 1], color="orange", linewidth=2, label="LOWESS"
    )
    plt.axhline(0, color="red", linestyle="--")
    plt.xlabel("Fitted values")
    plt.ylabel("Residuals")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.show()


def plot_fitted_vs_actual(
    model: sm.regression.linear_model.RegressionResultsWrapper,
    X,
    y,
    title: Optional[str] = None,
) -> None:
    """
    Plots actual values and fitted values as time series lines.
    """
    if title is None:
        title = "Actual vs Fitted Values Over Time"

    fitted_values = model.predict(X)

    plt.figure(figsize=(12, 6))
    plt.plot(y.index, y, label="Actual Values", color="blue", linewidth=2)
    plt.plot(
        y.index,
        fitted_values,
        label="Fitted Values",
        color="red",
        linewidth=2,
        linestyle="--",
    )
    plt.xlabel("Date")
    plt.ylabel("Values")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


def dummy_create_vacc_reduc_col(
    df: pd.DataFrame,
    col_name: str = "vacc_reduc",
    const: float = 1.0,
) -> pd.DataFrame:
    """
    Creates a dummy column for vaccination reduction.
    """
    df_copy = df.copy()
    df_copy[col_name] = const
    return df_copy


def create_conj_inf_col(
    df: pd.DataFrame,
    col_name: str = "conj_inf",
    infected_col: str = "I_AR_adj",
    susceptible_col: str = "S",
    seasonal_adj_col: Optional[str] = None,
    contact_rate_col: Optional[str] = None,
    contact_rate_weeks_delay: int = 2,
    vac_reduc_col: Optional[str] = None,
    total_population: int = total_population,
) -> pd.DataFrame:
    """
    Create a new column as the product of selected columns (optionally with delay), divided by total population.
    Useful for constructing features for infection modeling, e.g. for SIR-type models.
    """
    df_copy = df.copy()
    possible_cols = [
        infected_col,
        susceptible_col,
        seasonal_adj_col,
        contact_rate_col,
        vac_reduc_col,
    ]
    used_cols = [col for col in possible_cols if col is not None]

    for col in used_cols:
        if col not in df_copy.columns:
            raise ValueError(f"Column '{col}' not found in the DataFrame.")

    if contact_rate_col is not None:
        df_copy[f"{contact_rate_col}_delay"] = (
            df_copy[contact_rate_col]
            .shift(contact_rate_weeks_delay)
            .bfill()  ## Backfill to handle NaNs at start (clearly adjustment befor data start should be 1)
        )
        used_cols.remove(contact_rate_col)
        used_cols.append(f"{contact_rate_col}_delay")

    df_copy[col_name] = 1 / total_population
    for col in used_cols:
        df_copy[col_name] *= df_copy[col]

    return df_copy


def fit_heteroskedasticity_robust_model(
    X: pd.DataFrame,
    y: pd.Series,
    fit_intercept: bool = True,
    display_ols_results: bool = False,
    display_wls_results: bool = True,
    display_var_model_results: bool = False,
    title: Optional[str] = None,
) -> sm.regression.linear_model.RegressionResultsWrapper:
    """
    Two-step modeling approach to handle heteroskedasticity using statsmodels:
    1. Fit a simple linear model (OLS).
    2. Fit a model for squared residuals using the same covariates (estimate conditional variance).
    3. Fit a weighted least squares (WLS) model using the inverse of the estimated variance as weights.
    """
    ##Fit OLS
    ols_model = fit_linear_model(X, y, fit_intercept=fit_intercept)
    if display_ols_results:
        show_lm_results(ols_model, title=title or "OLS Residuals vs Fitted Values")

    ##Fit squared residuals on covariates to estimate variance
    resid_sq = ols_model.resid**2
    X_var = sm.add_constant(X, has_constant="add")
    var_model = sm.OLS(resid_sq, X_var).fit()
    var_pred = var_model.predict(X_var)
    var_pred = np.clip(var_pred, a_min=1e-8, a_max=None)

    if display_var_model_results:
        print("\nVariance Model (squared residuals) estimates:")
        print(var_model.summary())

    ##Fit WLS using inverse of estimated variance as weights
    wls_model = sm.WLS(
        y, sm.add_constant(X) if fit_intercept else X, weights=1 / var_pred
    ).fit()
    if display_wls_results:
        show_lm_results(wls_model, title=title or "WLS Residuals vs Fitted Values")
    return wls_model


def fit_variants_wls_model(
    df: pd.DataFrame,
    data_prep_func: Callable,
    data_prep_kwargs: dict,
    wls_kwargs: dict,
    plot_fitted: bool = True,
) -> sm.regression.linear_model.RegressionResultsWrapper:
    """
    Fits a WLS regression model for variants approach using provided data preparation and WLS fitting parameters.
    """
    X, y = data_prep_func(df, **data_prep_kwargs)
    wls_model = fit_heteroskedasticity_robust_model(X, y, **wls_kwargs)
    if plot_fitted:
        plot_fitted_vs_actual(wls_model, X, y, "WLS Fitted vs Actual values")
    return wls_model
