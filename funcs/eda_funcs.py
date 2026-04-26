"""
Functions for exploratory data analysis (EDA) on time series data.
"""

import matplotlib.pyplot as plt
import statsmodels.api as sm
import pandas as pd
from typing import List, Dict, Optional, Tuple

from config.constants import alpha_start_date, delta_start_date, omicron_start_date


def plot_time_series(
    data: pd.DataFrame,
    columns: List[str],
    name_dict: Optional[Dict[str, str]] = None,
    title: str = "Time Series Plot",
    log_y: bool = False,
    show: bool = True,
    highlight_variants: bool = False,
) -> None:
    """
    Plots specified columns from a DataFrame over time.

    Parameters:
    - data (pd.DataFrame): The DataFrame containing the time series data.
    - columns (list): List of column names to plot.
    - name_dict (dict, optional): Dictionary to rename columns for the plot legend.
    - title (str, optional): Title of the plot.
    - log_y (bool, optional): Whether to use a logarithmic scale for the y-axis
    - highlight_variants (bool, optional): Whether to highlight the variants in the plot. 
    """
    if name_dict is None:
        name_dict = {col: col for col in columns}

    plt.figure(figsize=(12, 6))
    for col in columns:
        plt.plot(data.index, data[col], label=name_dict.get(col, col))

    plt.title(title)
    plt.xlabel("Date")
    if log_y:
        plt.yscale("log")
        plt.ylabel("Log-Count")
    else:
        plt.yscale("linear")
        plt.ylabel("Count")
    plt.xticks(rotation=45)
    plt.legend()
    plt.grid()

    if highlight_variants:
        ## Highlight variant start dates
        variant_starts = [
            ("Alpha", alpha_start_date),
            ("Delta", delta_start_date),
            ("Omicron", omicron_start_date)
        ]
        for variant, start_date in variant_starts:
            if pd.to_datetime(start_date) >= pd.to_datetime(data.index.min()) and pd.to_datetime(start_date) <= pd.to_datetime(data.index.max()):
                plt.axvline(
                    x=pd.to_datetime(start_date),
                    color="red",
                    alpha=0.2,
                    linestyle="--",
                    linewidth=2,
                    label=f"{variant} Start" if not plt.gca().get_legend_handles_labels()[1].count(f"{variant} Start") else ""
                )

    if show:
        plt.show()
    plt.close()


def compute_shifted_correlation(
    df: pd.DataFrame, var1: str, var2: str, max_shift: int = 10
) -> Tuple[List[int], List[Optional[float]]]:
    """
    Computes correlations of shifted values between two variables.
    """
    shifts = list(range(-max_shift, max_shift + 1))
    correlations: List[Optional[float]] = []

    for shift in shifts:
        shifted_df = df.copy()
        shifted_df[var2] = shifted_df[var2].shift(shift)
        correlation = shifted_df[[var1, var2]].corr().iloc[0, 1]
        correlations.append(correlation)

    return shifts, correlations


def plot_shifted_correlations(
    df: pd.DataFrame,
    var1: str,
    other_vars: List[str],
    max_shift: int = 10,
    show: bool = True,
    title: Optional[str] = None,
) -> None:
    """
    Computes and plots correlations of shifted values between one variable and multiple others.
    """
    if title is None:
        title = f"Časově posunuté korelace: {var1} vs ostatní"
    plt.figure(figsize=(12, 8))

    for var2 in other_vars:
        shifts, correlations = compute_shifted_correlation(df, var1, var2, max_shift)
        plt.plot(shifts, correlations, marker="o", label=f"Korelace s {var2}")

    plt.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    plt.title(title)
    plt.xlabel("Posunutí")
    plt.ylabel("Korelace")
    plt.legend()
    plt.grid()
    if show:
        plt.show()
    plt.close()


def plot_acf(
    df: pd.DataFrame,
    column: str,
    lags: int = 20,
    title: Optional[str] = None,
    show: bool = True,
) -> None:
    """
    Plots the autocorrelation function (ACF) for a specified column in the DataFrame.
    """
    if title is None:
        title = f"Autokorelační funkce pro {column}"

    ## Compute and plot the ACF
    plt.figure(figsize=(10, 6))
    sm.graphics.tsa.plot_acf(df[column].dropna(), lags=lags, ax=plt.gca())
    plt.title(title)
    plt.xlabel("Posunutí")
    plt.ylabel("Autokorelace")
    plt.grid()
    if show:
        plt.show()
    plt.close()
