"""
Constants used throughout the project.
"""

import pandas as pd


total_population: int = 10_600_000  # 10.6 million

e_1: float = 0.7  # Effectiveness of first dose of covid vaccine
e_2: float = 0.85  # Effectiveness of second dose of covid vaccine

default_ascertainment_rate: float = 0.4  # Proportion of actual cases detected/reported
# ascertainment_rate: float = (
#     0.65  # Value used to handle "negative susceptible population" issue
# )


default_recovered_repopulation_rate: float = 0.01
default_vaccinated_repopulation_rate: float = 0.02

default_recovered_repopulation_rate_v2: float = 0.0044
default_vaccinated_repopulation_rate_v2: float = 0.019

quartic_disutility_a0: float = 11.2942
quartic_disutility_a1: float = 6.56755
quartic_disutility_a2: float = -81.8255
quartic_disutility_a3: float = 99.4164
quartic_disutility_a4: float = -35.4526

alpha_start_date: pd.Timestamp = pd.to_datetime(
    "2021-01-01"
)  # Alpha variant dominance in Czechia started around this date
delta_start_date: pd.Timestamp = pd.to_datetime(
    "2021-07-01"
)  # Delta variant dominance in Czechia started around this date
omicron_start_date: pd.Timestamp = pd.to_datetime(
    "2022-01-01"
)  # Omicron variant dominance in Czechia started around this date


inf_params_scenario_1: dict[str, float] = {
    "ascertainment_rate": 1.0,
    "var_inf": 2530.0,
    "beta_pre_alpha": 1.3627,
    "beta_alpha": 2.0245,
    "beta_delta": 5.4696,
}


## optimized parameters for AR: 0.4, RR: 0.01, VR: 0.02
OPTIMIZED_PARAMS = (
    1.004267e04,  # var_inf
    1.614022,     # beta_pre_alpha
    2.267615,     # beta_alpha
    4.773730,     # beta_delta
    100.000000,   # inf_m0
    1.154004e-01, # var_hosp_hosp
    1.296522e00,  # var_hosp_inf
    1.037428e00,  # var_death
    0.017615,     # hosp_rate_pre_alpha
    0.020385,     # hosp_rate_alpha
    0.027043,     # hosp_rate_delta
    0.170105,     # death_rate_pre_alpha
    0.149806,     # death_rate_alpha
    0.122460,     # death_rate_delta
    0.182399,     # recovery_rate_pre_alpha
    0.296254,     # recovery_rate_alpha
    1.000000,     # recovery_rate_delta (at upper bound)
    1.000000,     # hosp_m0
    1.000000,     # deaths_m0
)

OPTIMIZED_PARAMS_KEYS = [
    "var_inf",
    "beta_pre_alpha",
    "beta_alpha",
    "beta_delta",
    "inf_m0",
    "var_hosp_hosp",
    "var_hosp_inf",
    "var_death",
    "hosp_rate_pre_alpha",
    "hosp_rate_alpha",
    "hosp_rate_delta",
    "death_rate_pre_alpha",
    "death_rate_alpha",
    "death_rate_delta",
    "recovery_rate_pre_alpha",
    "recovery_rate_alpha",
    "recovery_rate_delta",
    "hosp_m0",
    "deaths_m0",
]

mean_based_params_dict: dict[str, float] = dict(zip(OPTIMIZED_PARAMS_KEYS, OPTIMIZED_PARAMS))


OPTIMIZED_PARAMS_V2 = (
    6.969450e03,  # var_inf
    1.627339,     # beta_pre_alpha
    2.331529,     # beta_alpha
    6.798649,     # beta_delta
    100.000000,   # inf_m0
    1.347017e01,  # var_hosp_hosp
    6.437445e-01, # var_hosp_inf
    1.037349e00,  # var_death
    0.017314,     # hosp_rate_pre_alpha
    0.019734,     # hosp_rate_alpha
    0.024523,     # hosp_rate_delta
    0.170044,     # death_rate_pre_alpha
    0.149475,     # death_rate_alpha
    0.122381,     # death_rate_delta
    0.177588,     # recovery_rate_pre_alpha
    0.285921,     # recovery_rate_alpha
    0.893074,     # recovery_rate_delta
    1.000000,     # hosp_m0
    1.000000,     # deaths_m0
)

# Same keys as OPTIMIZED_PARAMS_KEYS; dict for RR=0.0044, VR=0.019
MEAN_BASED_PARAMS_DICT_V2: dict[str, float] = dict(
    zip(OPTIMIZED_PARAMS_KEYS, OPTIMIZED_PARAMS_V2)
)