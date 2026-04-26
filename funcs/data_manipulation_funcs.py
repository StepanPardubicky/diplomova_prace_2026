"""
Data manipulation functions for loading and preparing datasets.
"""

import pandas as pd
import numpy as np
from typing import Optional
import warnings
from config.constants import (
    alpha_start_date,
    delta_start_date,
    omicron_start_date,
)

COVID_PATH: str = r"..\..\data\data-covid.ods"


def load_and_prepare_data(
    file_path: str = COVID_PATH, date_column: str = "date"
) -> pd.DataFrame:
    """
    Loads a dataset, converts the specified date column to datetime, and sets it as the index.
    """
    df = pd.read_excel(file_path, engine="odf")
    df[date_column] = pd.to_datetime(df[date_column])
    df.set_index(date_column, inplace=True)
    return df


def filter_data_by_date(
    df: pd.DataFrame, start_date: Optional[str] = None, end_date: Optional[str] = None
) -> pd.DataFrame:
    """
    Filters the DataFrame to include only rows within the specified date range.
    If start_date or end_date is None, the range is open-ended on that side.
    """
    if start_date is None and end_date is None:
        return df
    if start_date is None:
        return df.loc[:end_date]
    if end_date is None:
        return df.loc[start_date:]
    return df.loc[start_date:end_date]


def add_dominant_variant_column(
    df: pd.DataFrame,
    alpha_start_date: pd.Timestamp = alpha_start_date,
    delta_start_date: pd.Timestamp = delta_start_date,
    omicron_start_date: pd.Timestamp = omicron_start_date,
) -> pd.DataFrame:
    """
    Adds a column to the DataFrame indicating the dominant COVID variant in each time period.
    """
    conditions = [
        (df.index < alpha_start_date),
        (df.index >= alpha_start_date) & (df.index < delta_start_date),
        (df.index >= delta_start_date) & (df.index < omicron_start_date),
        (df.index >= omicron_start_date),
    ]
    choices = ["pre-alpha", "alpha", "delta", "omicron"]
    df["dominant_variant"] = np.select(conditions, choices, default="unknown")
    return df


def compute_diff_columns(
    df: pd.DataFrame, columns: list[str], diff_suffix: str = "_diff"
) -> pd.DataFrame:
    """
    Computes difference (_diff) columns for specified columns in a DataFrame.
    """
    df_copy = df.copy()
    for col in columns:
        if col in df_copy.columns:
            df_copy[f"{col}{diff_suffix}"] = df_copy[col].diff()
        else:
            raise ValueError(f"Column '{col}' not found in the DataFrame.")
    return df_copy


def handle_ascertainment_rate(
    df: pd.DataFrame,
    ascertainment_rate: float,
    infected_col: str = "I",
    output_col: str = "I_AR_adj",
) -> pd.DataFrame:
    """
    Adjust a speciffic infection column for ascertainment rate.
    """
    df_copy = df.copy()
    if infected_col in df_copy.columns:
        df_copy[output_col] = (
            (df_copy[infected_col] / ascertainment_rate).round().astype(int)
        )
    else:
        raise ValueError(f"Column '{infected_col}' not found in the DataFrame.")
    return df_copy


def add_susceptible_col(
    df: pd.DataFrame,
    N: int,
    I_col: str = "I",
    remove_vac_from_susc: bool = False,
    vac_col: Optional[str] = None,
    output_col: str = "S",
) -> pd.DataFrame:
    """
    Add a susceptible-population column output_col to a copy of the provided DataFrame.
    Behavior
    - Computes S per row as S = N - cumulative_I, where cumulative_I is the running
      cumulative sum of the column specified by I_col.
    - Optionally subtracts cumulative vaccinations from S when remove_vac_from_susc is True.
    """
    df_copy = df.copy()

    ## Checks
    if I_col not in df_copy.columns:
        raise ValueError(f"Infected column '{I_col}' is not in the DataFrame.")
    if remove_vac_from_susc and vac_col is None:
        raise ValueError("vac_col must be provided if remove_vac_from_susc is True.")
    if remove_vac_from_susc and vac_col not in df_copy.columns:
        raise ValueError(f"Vaccination column '{vac_col}' is not in the DataFrame.")

    df_copy["I_cumsum"] = df_copy[I_col].cumsum()

    ## Compute susceptible population
    df_copy[output_col] = N - df_copy["I_cumsum"]
    if remove_vac_from_susc:
        df_copy[output_col] = df_copy[output_col] - df_copy[vac_col]

    df_copy.drop(columns=["I_cumsum"], inplace=True)
    
    ## Simple validation check
    if (df_copy[output_col] < 0).any():
        warnings.warn(
            "Computed susceptible population contains negative values. "
            "Check the input data and parameter N (total population).",
            UserWarning,
        )
        df_copy[output_col] = df_copy[output_col].clip(lower=0)

    return df_copy
