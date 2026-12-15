# Breast cancer incidence and mortality across 77 countries and the limits of evaluating organised mammography from national trends, 1975–2024

Reproducible statistical code, plotting routines, and frozen aggregate summary tables for the study above, based solely on open-access public datasets.

## Contents

### `code/`
- `code/01_build_harmonized_panel.py`
- `code/02_apc_and_macro_mediation.py`
- `code/03_quasi_experimental_did_ascm.py`
- `code/04_r_cross_verification.R`
- `code/05_generate_figures.py`
- `code/08_ije_upgrade.py`
- `code/tnr_nogrid_mpl.py`

### `results/`
- `results/country_apc_incidence_41countries.csv`
- `results/country_apc_mortality_77countries.csv`
- `results/country_drift_incidence_20_74.csv`
- `results/country_drift_mortality_20_74.csv`
- `results/incidence_mortality_decoupling_36countries.csv`
- `results/master_results.json`
- `results/matched_national_decoupling.csv`
- `results/post_covid_deviation_20_74.csv`
- `results/post_covid_mortality_audit.csv`
- `results/raw_data_sha256.json`
- `results/references_cited_ije.csv`
- `results/references_cited_ije_supplement.csv`
- `results/references_cited_universal.csv`
- `results/screening_policy_table_77countries.csv`
- `results/step1_panel_summary.json`
- `results/step2_apc_macro_results.json`
- `results/step3_quasi_experimental_results.json`
- `results/step4_r_cross_verification.json`
- `results/step8_ije_upgrade_results.json`

### `environment/`
- `environment/raw_data_sha256.json`
- `environment/r_session_info.txt`

## Reproduction

1. Install the Python and/or R dependencies listed in `environment/`.
2. Retrieve the public source datasets using the acquisition scripts in `code/`.
3. Execute the analytical and statistical scripts in `code/` to regenerate `results/master_results.json` and derived summary tables.
4. Run the figure-generation script(s) in `code/` to reproduce the publication figures in `figures/`.
