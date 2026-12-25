# Age-specific breast cancer mortality trajectories and mammography screening attribution across 77 countries and territories

Reproducible Python and R age-period-cohort (APC) modeling, staggered difference-in-differences and extended two-way fixed effects (ETWFE) quasi-experimental analyses, independent R 4.5.3 cross-verification suite, vector figure scripts, and frozen country-level aggregate summary outputs across 77 countries and territories. All analyses rely exclusively on open-access WHO Mortality Database, IARC CI5plus, OECD Health Statistics, and World Bank macro-indicator datasets.

> **Versioning note:** The immutable `v1.0-submitted` tag preserves the initial submission snapshot, while the `main` branch provides the updated reproducible analysis suite and frozen aggregate results.

## Contents

### `code/`
- `code/01_build_harmonized_panel.py`
- `code/02_apc_and_macro_mediation.py`
- `code/03_quasi_experimental_did_ascm.py`
- `code/04_r_cross_verification.R`
- `code/05_cohort_age_period_sensitivity.py`
- `code/06_extended_apc_screening_analysis.py`
- `code/07_r_cross_verification_extended.R`
- `code/08_generate_figures.py`

### `results/`
- `results/country_apc_incidence_41countries.csv`
- `results/country_apc_mortality_77countries.csv`
- `results/country_drift_incidence_20_74.csv`
- `results/country_drift_mortality_77_profiled.csv`
- `results/extended_apc_screening_results.json`
- `results/incidence_mortality_decoupling_36countries.csv`
- `results/matched_national_decoupling_19.csv`
- `results/post_covid_deviation_63.csv`
- `results/post_covid_mortality_audit.csv`
- `results/r_cross_verification_extended.json`
- `results/screening_policy_table_77_verified.csv`
- `results/step1_panel_summary.json`
- `results/step2_apc_macro_results.json`
- `results/step3_quasi_experimental_results.json`
- `results/step4_r_cross_verification.json`

### `environment/`
- `environment/python_environment.txt`
- `environment/r_session_info.txt`
- `environment/manifest_sha256.json`

## Reproduction

1. Install the Python (3.10) and R (4.5.3) package dependencies recorded in `environment/python_environment.txt` and `environment/r_session_info.txt`.
2. Obtain the open-access public datasets from their upstream repositories as documented in the data-preparation scripts inside `code/`.
3. Execute the primary Python analytical scripts and the independent R 4.5.3 cross-verification scripts inside `code/` to regenerate the aggregate outputs in `results/`.
4. Execute the figure-generation script(s) inside `code/` to reproduce the publication vector figures.
5. Verify file integrity of all scripts and frozen aggregate outputs against `environment/manifest_sha256.json`.
