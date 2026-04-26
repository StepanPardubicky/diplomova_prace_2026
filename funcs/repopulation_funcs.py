"""
Manipulations functions for repopulation adjustments in the dataset.
"""

from typing import Optional
import pandas as pd
from funcs.data_manipulation_funcs import handle_ascertainment_rate


def compute_recovered_col(
    df: pd.DataFrame,
    infected_col: str = "I",
    hospitalized_col: str = "H",
    deaths_col: str = "D",
    ascertainment_rate: float = 0.4,
) -> pd.DataFrame:
    """
    Compute the number of recovered individuals over time.
    """

    df = df.copy()

    df = handle_ascertainment_rate(
        df,
        ascertainment_rate=ascertainment_rate,
        infected_col=infected_col,
        output_col=f"{infected_col}_AR_adj",
    )

    ## TODO: Consider whether to shift hospitalized column or not
    df["R"] = (
        df[f"{infected_col}_AR_adj"]
        .cumsum()
        .shift(1)  ## All those who were infected before current period
        - df[hospitalized_col]  ## Minus currently hospitalized
        - df[deaths_col].cumsum()  ## Minus all those who died
    ).fillna(0)

    return df


def compute_repop_from_compartment(
    df: pd.DataFrame,
    compartment_col: str,
    weekly_repop_rate: float = 0.0125,
    compartment_name: str = None,
) -> pd.DataFrame:
    """
    Compute the number of individuals repopulated from a compartment losing immunity.
    """
    df = df.copy()

    if compartment_name is None:
        compartment_name = compartment_col.lower().replace("_", "")

    weekly_col = f"Weekly_repop_from_{compartment_name}"
    cumulative_col = f"Cumulative_repop_from_{compartment_name}"

    df[weekly_col] = 0.0
    df[cumulative_col] = 0.0

    for index in df.index:
        if index == df.index[0]:
            current_week_repop = 0.0
        else:
            prev_index = df.index[df.index.get_loc(index) - 1]
            current_week_repop = (
                df.at[prev_index, compartment_col] - df.at[prev_index, cumulative_col]
            ) * weekly_repop_rate

        if index == df.index[0]:
            cumulative_repop = current_week_repop
        else:
            prev_index = df.index[df.index.get_loc(index) - 1]
            cumulative_repop = df.at[prev_index, cumulative_col] + current_week_repop

        df.at[index, weekly_col] = current_week_repop
        df.at[index, cumulative_col] = cumulative_repop

    return df


def repopulate_from_compartments_to_susceptible(
    df: pd.DataFrame,
    susceptible_col: str = "S",
    compartments: Optional[dict] = None,
    weekly_repop_rates: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Repopulate susceptible population from multiple compartments losing immunity.
    """

    df = df.copy()
    default_rate = 0.01

    if compartments is None:
        compartments = {"VaccFull": "vaccinated", "R": "recovered"}

    if weekly_repop_rates is None:
        weekly_repop_rates = {"VaccFull": 0.03, "R": 0.02}

    df["Total_weekly_repop_to_susc"] = 0.0

    for comp_col, comp_name in compartments.items():
        weekly_rate = weekly_repop_rates.get(comp_col, default_rate)
        df = compute_repop_from_compartment(
            df,
            compartment_col=comp_col,
            weekly_repop_rate=weekly_rate,
            compartment_name=comp_name,
        )
        weekly_col = f"Weekly_repop_from_{comp_name}"
        df["Total_weekly_repop_to_susc"] += df[weekly_col]

    df[susceptible_col + "_repop_adjusted"] = (
        df[susceptible_col] + df["Total_weekly_repop_to_susc"].cumsum()
    )

    return df
