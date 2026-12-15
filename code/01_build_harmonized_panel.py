#!/usr/bin/env python3
"""
Step 1 — Harmonized Global Breast Cancer Mortality (WHO 1975–2024),
Observed Registry Incidence (IARC CI5plus 1975–2017, strict 2017 ceiling),
National Organized Mammography Screening Policy Registry (IARC Vol. 15 / Ponti 2017 / OECD),
and Macro-Determinant Covariate Panel (World Bank WDI + WHO GHO + OECD DF_SCREEN).

Zero fabricated values; zero extrapolation past CI5plus 2017 ceiling;
explicit ICD-8/9/10 bridge continuity audit and WHO vs UN-WPP denominator concordance audit.
"""
import gzip
import json
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[2]
RAW = BASE / "_WORK/01_raw_data"
RES = BASE / "_WORK/03_results"
RES.mkdir(parents=True, exist_ok=True)

# Standard 5-year age bands (12 bands 20-79 + open 80+)
AGE_BANDS_12 = [
    "20_24", "25_29", "30_34", "35_39", "40_44", "45_49",
    "50_54", "55_59", "60_64", "65_69", "70_74", "75_79",
]
AGE_BANDS_ALL = AGE_BANDS_12 + ["80_plus"]

# Segi-Doll (1960 / IARC standard) World Standard Population weights (per 100,000 total world pop)
# Standard weights: 0-4:12, 5-9:10, 10-14:9, 15-19:9, 20-24:8, 25-29:8, 30-34:6, 35-39:6,
# 40-44:6, 45-49:6, 50-54:5, 55-59:4, 60-64:4, 65-69:3, 70-74:2, 75-79:1, 80+:1 (80-84:0.5 + 85+:0.5 = 1.0)
SEGI_WEIGHTS = {
    "20_24": 8.0, "25_29": 8.0, "30_34": 6.0, "35_39": 6.0,
    "40_44": 6.0, "45_49": 6.0, "50_54": 5.0, "55_59": 4.0,
    "60_64": 4.0, "65_69": 3.0, "70_74": 2.0, "75_79": 1.0,
    "80_plus": 1.0,
}

# Exact WHO Country Code -> (ISO3, Clean Name, Super-Region)
# Covering all 77 sovereign nations meeting pre-specified criteria (>=20 yrs 1975-2024, Frmat 0/1/2, >=1,000 C50 deaths, max_yr>=2015)
WHO_TO_META = {
    2020: ("ARG", "Argentina", "Latin America & Caribbean"),
    4007: ("ARM", "Armenia", "Central & Eastern Europe / Central Asia"),
    5020: ("AUS", "Australia", "North America & Oceania"),
    4010: ("AUT", "Austria", "Western & Northern Europe"),
    2030: ("BHS", "Bahamas", "Latin America & Caribbean"),
    4020: ("BEL", "Belgium", "Western & Northern Europe"),
    2070: ("BRA", "Brazil", "Latin America & Caribbean"),
    4030: ("BGR", "Bulgaria", "Central & Eastern Europe / Central Asia"),
    2090: ("CAN", "Canada", "North America & Oceania"),
    2120: ("CHL", "Chile", "Latin America & Caribbean"),
    2130: ("COL", "Colombia", "Latin America & Caribbean"),
    2140: ("CRI", "Costa Rica", "Latin America & Caribbean"),
    4038: ("HRV", "Croatia", "Central & Eastern Europe / Central Asia"),
    2150: ("CUB", "Cuba", "Latin America & Caribbean"),
    3080: ("CYP", "Cyprus", "Western & Northern Europe"),
    4045: ("CZE", "Czechia", "Central & Eastern Europe / Central Asia"),
    4050: ("DNK", "Denmark", "Western & Northern Europe"),
    2170: ("DOM", "Dominican Republic", "Latin America & Caribbean"),
    2180: ("ECU", "Ecuador", "Latin America & Caribbean"),
    2190: ("SLV", "El Salvador", "Latin America & Caribbean"),
    4055: ("EST", "Estonia", "Central & Eastern Europe / Central Asia"),
    4070: ("FIN", "Finland", "Western & Northern Europe"),
    4080: ("FRA", "France", "Western & Northern Europe"),
    4084: ("GEO", "Georgia", "Central & Eastern Europe / Central Asia"),
    4085: ("DEU", "Germany", "Western & Northern Europe"),
    4140: ("GRC", "Greece", "Western & Northern Europe"),
    2250: ("GTM", "Guatemala", "Latin America & Caribbean"),
    2260: ("GUY", "Guyana", "Latin America & Caribbean"),
    3090: ("HKG", "Hong Kong SAR", "High-Income East Asia & Pacific"),
    4150: ("HUN", "Hungary", "Central & Eastern Europe / Central Asia"),
    4160: ("ISL", "Iceland", "Western & Northern Europe"),
    4170: ("IRL", "Ireland", "Western & Northern Europe"),
    3150: ("ISR", "Israel", "Middle East, Africa & Other Asia"),
    4180: ("ITA", "Italy", "Western & Northern Europe"),
    2290: ("JAM", "Jamaica", "Latin America & Caribbean"),
    3160: ("JPN", "Japan", "High-Income East Asia & Pacific"),
    4182: ("KAZ", "Kazakhstan", "Central & Eastern Europe / Central Asia"),
    3190: ("KWT", "Kuwait", "Middle East, Africa & Other Asia"),
    4184: ("KGZ", "Kyrgyzstan", "Central & Eastern Europe / Central Asia"),
    4186: ("LVA", "Latvia", "Central & Eastern Europe / Central Asia"),
    4188: ("LTU", "Lithuania", "Central & Eastern Europe / Central Asia"),
    4190: ("LUX", "Luxembourg", "Western & Northern Europe"),
    3236: ("MYS", "Malaysia", "Middle East, Africa & Other Asia"),
    4200: ("MLT", "Malta", "Western & Northern Europe"),
    1300: ("MUS", "Mauritius", "Middle East, Africa & Other Asia"),
    2310: ("MEX", "Mexico", "Latin America & Caribbean"),
    4210: ("NLD", "Netherlands", "Western & Northern Europe"),
    5150: ("NZL", "New Zealand", "North America & Oceania"),
    2340: ("NIC", "Nicaragua", "Latin America & Caribbean"),
    4195: ("MKD", "North Macedonia", "Central & Eastern Europe / Central Asia"),
    4220: ("NOR", "Norway", "Western & Northern Europe"),
    2350: ("PAN", "Panama", "Latin America & Caribbean"),
    2360: ("PRY", "Paraguay", "Latin America & Caribbean"),
    2370: ("PER", "Peru", "Latin America & Caribbean"),
    3300: ("PHL", "Philippines", "Middle East, Africa & Other Asia"),
    4230: ("POL", "Poland", "Central & Eastern Europe / Central Asia"),
    4240: ("PRT", "Portugal", "Western & Northern Europe"),
    2380: ("PRI", "Puerto Rico", "Latin America & Caribbean"),
    3325: ("KOR", "Republic of Korea", "High-Income East Asia & Pacific"),
    4260: ("MDA", "Republic of Moldova", "Central & Eastern Europe / Central Asia"),
    4270: ("ROU", "Romania", "Central & Eastern Europe / Central Asia"),
    4273: ("SRB", "Serbia", "Central & Eastern Europe / Central Asia"),
    3350: ("SGP", "Singapore", "High-Income East Asia & Pacific"),
    4274: ("SVK", "Slovakia", "Central & Eastern Europe / Central Asia"),
    4276: ("SVN", "Slovenia", "Central & Eastern Europe / Central Asia"),
    1430: ("ZAF", "South Africa", "Middle East, Africa & Other Asia"),
    4280: ("ESP", "Spain", "Western & Northern Europe"),
    4290: ("SWE", "Sweden", "Western & Northern Europe"),
    4300: ("CHE", "Switzerland", "Western & Northern Europe"),
    4301: ("TJK", "Tajikistan", "Central & Eastern Europe / Central Asia"),
    3380: ("THA", "Thailand", "Middle East, Africa & Other Asia"),
    2440: ("TTO", "Trinidad and Tobago", "Latin America & Caribbean"),
    4308: ("GBR", "United Kingdom", "Western & Northern Europe"),
    2450: ("USA", "United States", "North America & Oceania"),
    2460: ("URY", "Uruguay", "Latin America & Caribbean"),
    4335: ("UZB", "Uzbekistan", "Central & Eastern Europe / Central Asia"),
    2470: ("VEN", "Venezuela", "Latin America & Caribbean"),
}

# Literature-verified National Organized Population-Based Mammography Screening Rollout Registry
# Anchored on IARC Handbooks of Cancer Prevention Vol. 15 (2016), Ponti et al. EC Second Report (2017),
# Altobelli et al. (2014/2017), and cross-validated against OECD DF_SCREEN Programme Data.
# Format: iso3 -> (regime, start_year, alt_start_year_sensitivity, target_age, source_ref)
# Regimes:
#   - organized_50_69: Nationwide organized screening targeting women aged 50-69 (or 50-74) — Primary staggered DiD treated cohort
#   - organized_40_49_early: Nationwide organized screening explicitly inviting women aged 40-49 — Small-cluster ASCM cohort (n=4)
#   - high_opportunistic_excluded: High-uptake opportunistic/cantonal screening without unified national invitation year (USA, CHE) — excluded from primary DiD control pool, tested in sensitivity
#   - no_organized_program: Never implemented nationwide organized population-based invitation screening through 2018 (or <10% coverage e.g. ROU/SRB/MKD/SVK-2019)
SCREENING_POLICY = {
    # --- Cohort A: Organized 50-69 (28 countries with 1987-2014 staggered initiation) ---
    "FIN": ("organized_50_69", 1987, 1987, "50–69", "IARC Vol. 15; Ponti 2017"),
    "GBR": ("organized_50_69", 1988, 1988, "50–70", "IARC Vol. 15; NHSBSP 1988"),
    "CAN": ("organized_50_69", 1988, 1991, "50–69", "IARC Vol. 15; CPAC provincial rollout 1988–1998"),
    "NLD": ("organized_50_69", 1990, 1990, "50–74", "IARC Vol. 15; Ponti 2017"),
    "ESP": ("organized_50_69", 1990, 1996, "50–69", "IARC Vol. 15; Ponti 2017 (regional 1990–2000)"),
    "PRT": ("organized_50_69", 1990, 1995, "50–69", "IARC Vol. 15; Ponti 2017"),
    "AUS": ("organized_50_69", 1991, 1991, "50–74", "IARC Vol. 15; BreastScreen Australia 1991"),
    "LUX": ("organized_50_69", 1992, 1992, "50–69", "IARC Vol. 15; Ponti 2017"),
    "NOR": ("organized_50_69", 1996, 2004, "50–69", "IARC Vol. 15; NBCSP 1996 pilot / 2004 full"),
    "ISR": ("organized_50_69", 1998, 1998, "50–74", "IARC Vol. 15; Israel MoH 1998"),
    "NZL": ("organized_50_69", 1998, 1998, "50–69", "IARC Vol. 15; BreastScreen Aotearoa 1998"),
    "IRL": ("organized_50_69", 2000, 2000, "50–69", "IARC Vol. 15; BreastCheck 2000"),
    "ITA": ("organized_50_69", 2000, 1998, "50–69", "IARC Vol. 15; Ponti 2017 (LEA 2000)"),
    "BEL": ("organized_50_69", 2001, 2002, "50–69", "IARC Vol. 15; Ponti 2017"),
    "CZE": ("organized_50_69", 2002, 2002, "45–69*", "IARC Vol. 15; Ponti 2017 (Czech Mamo 2002)"),
    "EST": ("organized_50_69", 2002, 2004, "50–62/69", "IARC Vol. 15; Ponti 2017"),
    "HUN": ("organized_50_69", 2002, 2002, "45–65", "IARC Vol. 15; Ponti 2017"),
    "SGP": ("organized_50_69", 2002, 2002, "50–69", "IARC Vol. 15; BreastScreen Singapore 2002"),
    "FRA": ("organized_50_69", 2004, 2004, "50–74", "IARC Vol. 15; Ponti 2017 (nationwide 2004)"),
    "DEU": ("organized_50_69", 2005, 2009, "50–69", "IARC Vol. 15; Ponti 2017 (2005–2009 rollout)"),
    "LTU": ("organized_50_69", 2005, 2005, "50–69", "IARC Vol. 15; Ponti 2017"),
    "CHL": ("organized_50_69", 2005, 2005, "50–59/69", "IARC Vol. 15; Chile GES 2005"),
    "HRV": ("organized_50_69", 2006, 2006, "50–69", "IARC Vol. 15; Ponti 2017 (Mamma 2006)"),
    "POL": ("organized_50_69", 2006, 2006, "50–69", "IARC Vol. 15; Ponti 2017"),
    "CYP": ("organized_50_69", 2007, 2007, "50–69", "IARC Vol. 15; Ponti 2017"),
    "DNK": ("organized_50_69", 2007, 1991, "50–69", "IARC Vol. 15; Ponti 2017 (nationwide 2007; Cph/Fyn 1991)"),
    "SVN": ("organized_50_69", 2008, 2008, "50–69", "IARC Vol. 15; Ponti 2017 (DORA 2008)"),
    "LVA": ("organized_50_69", 2009, 2009, "50–69", "IARC Vol. 15; Ponti 2017"),
    "MLT": ("organized_50_69", 2009, 2009, "50–69", "IARC Vol. 15; Ponti 2017"),
    "AUT": ("organized_50_69", 2014, 2014, "45–69", "Ponti 2017; Austrian BKFP 2014"),

    # --- Cohort B: Organized 40-49 Early-Start (4 countries, small-cluster ASCM) ---
    "SWE": ("organized_40_49_early", 1986, 1986, "40–74", "IARC Vol. 15; Swedish NBSP 1986"),
    "ISL": ("organized_40_49_early", 1987, 1987, "40–69", "IARC Vol. 15; Icelandic Cancer Society 1987"),
    "KOR": ("organized_40_49_early", 1999, 2002, "40+", "IARC Vol. 15; Korea NCSP 1999"),
    "JPN": ("organized_40_49_early", 2000, 2004, "40+", "IARC Vol. 15; Japan MHLW 2000/2004"),

    # --- High-Opportunistic Excluded from Primary DiD Controls (tested in sensitivity) ---
    "USA": ("high_opportunistic_excluded", None, None, "Opportunistic", "IARC Vol. 15; no national invitation registry"),
    "CHE": ("high_opportunistic_excluded", None, None, "Cantonal/Opp.", "IARC Vol. 15; cantonal heterogeneity"),
}
# Note on Czechia (45-69), Hungary (45-65), Austria (45-69): their target band encompasses 50-69 and includes 45-49,
# so in primary 50-69 vs 40-49 within-country boundary DiD we ALSO run a strict-50-only sensitivity excluding CZE/HUN/AUT!


def extract_who_age_bands(df: pd.DataFrame, prefix: str = "Deaths") -> pd.DataFrame:
    """Extract standardized 5-yr bands 20-24..75-79 and open 80+ from WHO Mortality / Pop tables (Frmat in {0,1,2})."""
    out = pd.DataFrame(index=df.index)
    col_map = {
        "20_24": f"{prefix}10", "25_29": f"{prefix}11", "30_34": f"{prefix}12",
        "35_39": f"{prefix}13", "40_44": f"{prefix}14", "45_49": f"{prefix}15",
        "50_54": f"{prefix}16", "55_59": f"{prefix}17", "60_64": f"{prefix}18",
        "65_69": f"{prefix}19", "70_74": f"{prefix}20", "75_79": f"{prefix}21",
    }
    for band, col in col_map.items():
        out[band] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    # 80+ = col22 (80-84) + col23 (85-89 or 85+) + col24 (90-94) + col25 (95+)
    c80 = pd.Series(0.0, index=df.index)
    for k in [22, 23, 24, 25]:
        cname = f"{prefix}{k}"
        if cname in df.columns:
            c80 = c80 + pd.to_numeric(df[cname], errors="coerce").fillna(0.0)
    out["80_plus"] = c80
    return out


def compute_asmr(deaths_df: pd.DataFrame, pop_df: pd.DataFrame, bands: list) -> pd.Series:
    """Segi-Doll direct age-standardized rate per 100,000 person-years."""
    w_sum = sum(SEGI_WEIGHTS[b] for b in bands)
    num = pd.Series(0.0, index=deaths_df.index)
    for b in bands:
        rate_b = np.where(pop_df[b] > 0, (deaths_df[b] / pop_df[b]) * 100000.0, np.nan)
        num = num + rate_b * SEGI_WEIGHTS[b]
    return num / w_sum


def build_who_mortality_panel():
    print("[1/4] Building WHO Mortality 1975–2024 Panel (ICD-8 + ICD-9 + ICD-10 + Norway addendum)...")
    # Load ICD-10
    m10 = pd.read_csv(RAW / "primary/who_mortality_icd10_c50_c56_c25_observed.csv.gz", low_memory=False)
    m10 = m10[(m10["Sex"] == 2) & m10["Admin1"].isna() & m10["SubDiv"].isna() & m10["Frmat"].isin([0, 1, 2])].copy()
    m10["Cause"] = m10["Cause"].astype(str).str.strip()
    m10["site"] = np.where(m10["Cause"].str.startswith("C50"), "C50",
                  np.where(m10["Cause"].str.startswith("C56"), "C56",
                  np.where(m10["Cause"].str.startswith("C25"), "C25", None)))
    m10 = m10[m10["site"].notna()].copy()
    m10["icd_rev"] = 10

    # Add Norway 2017-2024 from morticd10_add.zip (verified unsuppressed complete 5-yr bands!)
    with zipfile.ZipFile(RAW / "primary/morticd10_add.zip") as z:
        nor = pd.read_excel(z.open("Norway.xlsx"), sheet_name="mortICD_NOR")
    nor = nor[(nor["Sex"] == 2) & nor["Admin1"].isna() & nor["SubDiv"].isna() & nor["Frmat"].isin([0, 1, 2])].copy()
    nor["Cause"] = nor["Cause"].astype(str).str.strip()
    nor["site"] = np.where(nor["Cause"].str.startswith("C50"), "C50",
                  np.where(nor["Cause"].str.startswith("C56"), "C56",
                  np.where(nor["Cause"].str.startswith("C25"), "C25", None)))
    nor = nor[nor["site"].notna() & (nor["Year"] >= 2017)].copy()
    nor["icd_rev"] = 10
    m10 = pd.concat([m10, nor], ignore_index=True)

    # Load ICD-9 (B113=Breast 174, B123=Ovary 183, B096=Pancreas 157; strictly excluding duplicate 1830 sub-row)
    with zipfile.ZipFile(RAW / "primary/morticd09.zip") as z:
        m9 = pd.read_csv(z.open("Morticd9"), low_memory=False)
    m9["Cause"] = m9["Cause"].astype(str).str.strip()
    m9 = m9[(m9["Sex"] == 2) & m9["Admin1"].isna() & m9["SubDiv"].isna() &
            m9["Frmat"].isin([0, 1, 2]) & m9["Cause"].isin(["B113", "B123", "B096"])].copy()
    m9["site"] = m9["Cause"].map({"B113": "C50", "B123": "C56", "B096": "C25"})
    m9["icd_rev"] = 9

    # Load ICD-8 (A054=Breast 174, 183=Ovary, 157=Pancreas; strictly excluding A056 which is other uterus!)
    with zipfile.ZipFile(RAW / "primary/morticd08.zip") as z:
        m8 = pd.read_csv(z.open("Morticd8"), low_memory=False)
    m8["Cause"] = m8["Cause"].astype(str).str.strip()
    m8 = m8[(m8["Sex"] == 2) & m8["Admin1"].isna() & m8["SubDiv"].isna() &
            m8["Frmat"].isin([0, 1, 2]) & m8["Cause"].isin(["A054", "183", "157"])].copy()
    m8["site"] = m8["Cause"].map({"A054": "C50", "183": "C56", "157": "C25"})
    m8["icd_rev"] = 8

    comb = pd.concat([m8, m9, m10], ignore_index=True)
    comb = comb[(comb["Year"] >= 1975) & (comb["Country"].isin(WHO_TO_META.keys()))].copy()

    # Extract standardized 5-yr age columns and sum across subcodes within (Country, Year, site, icd_rev)
    age_df = extract_who_age_bands(comb, prefix="Deaths")
    for b in AGE_BANDS_ALL:
        comb[f"d_{b}"] = age_df[b]

    # Verify zero multi-ICD overlap for same Country-Year-site
    n_revs = comb.groupby(["Country", "Year", "site"])["icd_rev"].nunique()
    assert (n_revs > 1).sum() == 0, "Unexpected overlapping ICD revisions in same Country-Year-site!"

    agg_cols = {f"d_{b}": "sum" for b in AGE_BANDS_ALL}
    agg_cols["icd_rev"] = "first"
    mort = comb.groupby(["Country", "Year", "site"], as_index=False).agg(agg_cols)
    mort["iso3"] = mort["Country"].map(lambda c: WHO_TO_META[c][0])
    mort["country_name"] = mort["Country"].map(lambda c: WHO_TO_META[c][1])
    mort["region"] = mort["Country"].map(lambda c: WHO_TO_META[c][2])

    # Load WHO native female population denominators (Frmat in {0,1,2})
    with zipfile.ZipFile(RAW / "primary/mort_pop.zip") as z:
        pop_who = pd.read_csv(z.open("pop"), low_memory=False)
    pop_who = pop_who[(pop_who["Sex"] == 2) & pop_who["Admin1"].isna() & pop_who["SubDiv"].isna() &
                      pop_who["Frmat"].isin([0, 1, 2]) & (pop_who["Year"] >= 1975) &
                      (pop_who["Country"].isin(WHO_TO_META.keys()))].copy()
    # Deduplicate if multiple Frmats exist in same country-year (prefer Frmat 0)
    pop_who = pop_who.sort_values(["Country", "Year", "Frmat"]).drop_duplicates(["Country", "Year"])
    p_who_bands = extract_who_age_bands(pop_who, prefix="Pop")
    for b in AGE_BANDS_ALL:
        pop_who[f"who_p_{b}"] = p_who_bands[b]
    pop_who = pop_who[["Country", "Year"] + [f"who_p_{b}" for b in AGE_BANDS_ALL]].copy()
    pop_who["iso3"] = pop_who["Country"].map(lambda c: WHO_TO_META[c][0])

    # Load World Bank UN-WPP 5-year female population denominators (1970-2024)
    pop_wb = pd.read_csv(RAW / "validation/worldbank_unwpp_female_pop_5yr_1970_2024.csv.gz")
    pop_wb = pop_wb.rename(columns={"year": "Year"})
    for b in AGE_BANDS_ALL:
        pop_wb = pop_wb.rename(columns={f"pop_{b}": f"wb_p_{b}"})
    pop_wb = pop_wb[["iso3", "Year"] + [f"wb_p_{b}" for b in AGE_BANDS_ALL]].copy()

    # Audit concordance between native WHO mort_pop and World Bank UN-WPP across all overlapping country-years
    ov_pop = pop_who.merge(pop_wb, on=["iso3", "Year"], how="inner")
    who_20_79 = ov_pop[[f"who_p_{b}" for b in AGE_BANDS_12]].sum(axis=1)
    wb_20_79 = ov_pop[[f"wb_p_{b}" for b in AGE_BANDS_12]].sum(axis=1)
    valid = (who_20_79 > 0) & (wb_20_79 > 0)
    ratio = wb_20_79[valid] / who_20_79[valid]
    pop_audit = {
        "overlapping_country_years": int(valid.sum()),
        "overlapping_countries": int(ov_pop.loc[valid, "iso3"].nunique()),
        "pearson_r_20_79": float(np.corrcoef(who_20_79[valid], wb_20_79[valid])[0, 1]),
        "median_ratio_wb_to_who": float(np.median(ratio)),
        "iqr_ratio_wb_to_who": [float(np.percentile(ratio, 25)), float(np.percentile(ratio, 75))],
    }
    print(f"  Denominator Concordance Audit: n={pop_audit['overlapping_country_years']} country-years across "
          f"{pop_audit['overlapping_countries']} countries, r={pop_audit['pearson_r_20_79']:.6f}, "
          f"median ratio={pop_audit['median_ratio_wb_to_who']:.4f} (IQR {pop_audit['iqr_ratio_wb_to_who'][0]:.4f}–{pop_audit['iqr_ratio_wb_to_who'][1]:.4f})")

    # Merge primary WHO pop + UN-WPP fallback
    mort = mort.merge(pop_who.drop(columns=["iso3"]), on=["Country", "Year"], how="left")
    mort = mort.merge(pop_wb, on=["iso3", "Year"], how="left")

    has_who = mort["who_p_50_54"].notna() & (mort["who_p_50_54"] > 0)
    mort["pop_source"] = np.where(has_who, "WHO", np.where(mort["wb_p_50_54"].notna(), "UN_WPP", "MISSING"))
    for b in AGE_BANDS_ALL:
        mort[f"p_{b}"] = np.where(has_who, mort[f"who_p_{b}"], mort[f"wb_p_{b}"])

    # Drop any row with missing denominator (check count)
    n_miss = (mort["pop_source"] == "MISSING").sum()
    if n_miss > 0:
        print(f"  WARNING: dropping {n_miss} rows with missing denominator:", mort[mort["pop_source"] == "MISSING"][["iso3", "Year"]].drop_duplicates().to_dict("records"))
    mort = mort[mort["pop_source"] != "MISSING"].copy()

    # Compute exact counts and Segi-Doll ASMRs
    d_cols = pd.DataFrame({b: mort[f"d_{b}"] for b in AGE_BANDS_ALL}, index=mort.index)
    p_cols = pd.DataFrame({b: mort[f"p_{b}"] for b in AGE_BANDS_ALL}, index=mort.index)

    band_groups = {
        "20_49": ["20_24", "25_29", "30_34", "35_39", "40_44", "45_49"],
        "20_39": ["20_24", "25_29", "30_34", "35_39"],
        "40_49": ["40_44", "45_49"],
        "50_69": ["50_54", "55_59", "60_64", "65_69"],
        "70_79": ["70_74", "75_79"],
        "50_79": ["50_54", "55_59", "60_64", "65_69", "70_74", "75_79"],
        "50_plus": ["50_54", "55_59", "60_64", "65_69", "70_74", "75_79", "80_plus"],
        "20_79": AGE_BANDS_12,
        "20_plus": AGE_BANDS_ALL,
    }
    for grp_name, b_list in band_groups.items():
        mort[f"deaths_{grp_name}"] = d_cols[b_list].sum(axis=1)
        mort[f"pop_{grp_name}"] = p_cols[b_list].sum(axis=1)
        mort[f"asmr_{grp_name}"] = compute_asmr(d_cols, p_cols, b_list)

    # ICD-8->9 and ICD-9->10 bridge continuity audit
    bridge_audit = {}
    for site in ["C50", "C56", "C25"]:
        sub = mort[mort["site"] == site].sort_values(["iso3", "Year"])
        for r_from, r_to in [(8, 9), (9, 10)]:
            ratios = []
            for iso, g in sub.groupby("iso3"):
                g = g.reset_index(drop=True)
                for idx in range(1, len(g)):
                    if g.loc[idx - 1, "icd_rev"] == r_from and g.loc[idx, "icd_rev"] == r_to and g.loc[idx, "Year"] - g.loc[idx - 1, "Year"] == 1:
                        r0, r1 = g.loc[idx - 1, "asmr_20_79"], g.loc[idx, "asmr_20_79"]
                        if r0 > 0 and r1 > 0:
                            ratios.append(r1 / r0)
            bridge_audit[f"{site}_ICD{r_from}_to_ICD{r_to}"] = {
                "n_transitions": len(ratios),
                "median_ratio": float(np.median(ratios)) if ratios else None,
                "iqr_ratio": [float(np.percentile(ratios, 25)), float(np.percentile(ratios, 75))] if ratios else None,
            }
    print("  ICD Bridge Continuity Audit (ASMR 20–79 transition-year ratio):")
    for k, v in bridge_audit.items():
        if v["n_transitions"] > 0:
            print(f"    {k:18s}: n={v['n_transitions']:2d}, median={v['median_ratio']:.4f} (IQR {v['iqr_ratio'][0]:.4f}–{v['iqr_ratio'][1]:.4f})")

    # Keep clean columns and save
    keep_cols = (["Country", "iso3", "country_name", "region", "Year", "site", "icd_rev", "pop_source"] +
                 [f"d_{b}" for b in AGE_BANDS_ALL] + [f"p_{b}" for b in AGE_BANDS_ALL] +
                 [f"deaths_{g}" for g in band_groups] + [f"pop_{g}" for g in band_groups] +
                 [f"asmr_{g}" for g in band_groups])
    mort = mort[keep_cols].sort_values(["site", "iso3", "Year"]).reset_index(drop=True)
    mort.to_csv(RES / "who_mortality_panel_77countries.csv.gz", index=False, compression="gzip")

    c50 = mort[mort["site"] == "C50"]
    c56 = mort[mort["site"] == "C56"]
    c25 = mort[mort["site"] == "C25"]
    summary = {
        "n_countries": int(c50["iso3"].nunique()),
        "year_min": int(c50["Year"].min()),
        "year_max": int(c50["Year"].max()),
        "c50_country_years": int(len(c50)),
        "c50_who_pop_pct": round(float((c50["pop_source"] == "WHO").mean() * 100.0), 2),
        "c50_deaths_20_plus": int(round(c50["deaths_20_plus"].sum())),
        "c50_deaths_20_49": int(round(c50["deaths_20_49"].sum())),
        "c50_deaths_50_plus": int(round(c50["deaths_50_plus"].sum())),
        "c50_deaths_50_69": int(round(c50["deaths_50_69"].sum())),
        "c50_deaths_70_79": int(round(c50["deaths_70_79"].sum())),
        "c50_early_share_pct": round(float(c50["deaths_20_49"].sum() / c50["deaths_20_plus"].sum() * 100.0), 2),
        "c56_deaths_20_plus": int(round(c56["deaths_20_plus"].sum())),
        "c56_countries": int(c56["iso3"].nunique()),
        "c25_deaths_20_plus": int(round(c25["deaths_20_plus"].sum())),
        "c25_countries": int(c25["iso3"].nunique()),
        "pop_concordance_audit": pop_audit,
        "icd_bridge_audit": bridge_audit,
    }
    print(f"  WHO Panel Saved: {summary['n_countries']} countries, {summary['c50_country_years']} C50 country-years "
          f"({summary['year_min']}–{summary['year_max']}), C50 deaths(20+)={summary['c50_deaths_20_plus']:,} "
          f"(Early 20-49={summary['c50_deaths_20_49']:,} [{summary['c50_early_share_pct']}%], Late 50+={summary['c50_deaths_50_plus']:,}); "
          f"Neg controls: C56={summary['c56_deaths_20_plus']:,} ({summary['c56_countries']} countries), "
          f"C25={summary['c25_deaths_20_plus']:,} ({summary['c25_countries']} countries).")
    return mort, summary


def build_ci5plus_panel():
    print("\n[2/4] Building IARC CI5plus Observed Incidence Panel (strict 2017 ceiling, zero registry overlap)...")
    # Strictly curated non-overlapping country-level registry map:
    # (iso3, country_name, region, list_of_id_codes, min_year_constant_set, max_year_constant_set)
    # Every multi-registry country uses a 100% CONSTANT set of non-overlapping total-population registries
    # across its entire [min_year, max_year] window so registry entry/exit NEVER distorts incidence slopes!
    CI5_CURATED = [
        # National or single-registry sovereign countries (all ethnicities, ending 99)
        ("CAN", "Canada", "North America & Oceania", [12400099], 1978, 2017),
        ("USA", "United States (SEER-9)", "North America & Oceania", [84002099], 1978, 2017),
        ("NZL", "New Zealand", "North America & Oceania", [55400099], 1983, 2017),
        ("CRI", "Costa Rica", "Latin America & Caribbean", [18800099], 1982, 2016),
        ("PRI", "Puerto Rico", "Latin America & Caribbean", [63000099], 2003, 2017),
        ("ARG", "Argentina (Mendoza)", "Latin America & Caribbean", [3200799], 2003, 2017),
        ("CHL", "Chile (Valdivia)", "Latin America & Caribbean", [15200199], 1998, 2017),
        ("COL", "Colombia (Cali)", "Latin America & Caribbean", [17000199], 1983, 2017),
        ("ECU", "Ecuador (Quito)", "Latin America & Caribbean", [21800199], 1985, 2017),
        ("ISR", "Israel", "Middle East, Africa & Other Asia", [37600099], 1975, 2017),
        ("KOR", "Republic of Korea", "High-Income East Asia & Pacific", [41000099], 1999, 2017),
        ("PHL", "Philippines (Manila)", "Middle East, Africa & Other Asia", [60800299], 1983, 2017),
        ("UGA", "Uganda (Kyadondo)", "Middle East, Africa & Other Asia", [80000299], 1993, 2017),
        ("AUT", "Austria", "Western & Northern Europe", [4000099], 1998, 2017),
        ("BLR", "Belarus", "Central & Eastern Europe / Central Asia", [11200099], 1983, 2017),
        ("HRV", "Croatia", "Central & Eastern Europe / Central Asia", [19100099], 1988, 2017),
        ("CYP", "Cyprus", "Western & Northern Europe", [19600099], 1998, 2017),
        ("CZE", "Czechia", "Central & Eastern Europe / Central Asia", [20300099], 1983, 2017),
        ("DNK", "Denmark", "Western & Northern Europe", [20800099], 1975, 2017),
        ("EST", "Estonia", "Central & Eastern Europe / Central Asia", [23300099], 1983, 2017),
        ("ISL", "Iceland", "Western & Northern Europe", [35200099], 1975, 2017),
        ("IRL", "Ireland", "Western & Northern Europe", [37200099], 1994, 2017),
        ("LVA", "Latvia", "Central & Eastern Europe / Central Asia", [42800099], 1983, 2017),
        ("LTU", "Lithuania", "Central & Eastern Europe / Central Asia", [44000099], 1988, 2017),
        ("MLT", "Malta", "Western & Northern Europe", [47000099], 1993, 2017),
        ("NLD", "Netherlands", "Western & Northern Europe", [52800099], 1989, 2017),
        ("NOR", "Norway", "Western & Northern Europe", [57800099], 1975, 2017),
        ("POL", "Poland (Kielce)", "Central & Eastern Europe / Central Asia", [61600799], 1999, 2017),
        ("SVN", "Slovenia", "Central & Eastern Europe / Central Asia", [70500099], 1983, 2017),
        # Multi-registry non-overlapping constant sets (zero registry entry/exit step artifacts!)
        ("AUS", "Australia (5 States)", "North America & Oceania", [3600299, 3600499, 3600599, 3600699, 3600799], 1983, 2017),
        ("GBR", "United Kingdom (Eng & Scot)", "Western & Northern Europe", [82600199, 82602099], 1978, 2017),
        ("JPN", "Japan (Miyagi & Osaka)", "High-Income East Asia & Pacific", [39200299, 39200499], 1978, 2015),
        ("CHN", "China (8 Registries)", "High-Income East Asia & Pacific", [15600199, 15600299, 15600399, 15600799, 15600999, 15601499, 15601599, 15601899], 2003, 2017),
        ("IND", "India (Mumbai & Chennai)", "Middle East, Africa & Other Asia", [35600399, 35600499], 1983, 2017),
        ("THA", "Thailand (4 Provinces)", "Middle East, Africa & Other Asia", [76400199, 76400299, 76400499, 76400599], 1993, 2017),
        ("TUR", "Türkiye (Izmir & Antalya)", "Middle East, Africa & Other Asia", [79200199, 79200299], 1998, 2017),
        ("FRA", "France (5 Départements)", "Western & Northern Europe", [25000299, 25000399, 25000599, 25000699, 25000499], 1988, 2017),
        ("DEU", "Germany (Saarland)", "Western & Northern Europe", [27603099], 1975, 2017),
        ("ITA", "Italy (5 Registries)", "Western & Northern Europe", [38001499, 38001999, 38002999, 38003399, 38003499], 2003, 2016),
        ("ESP", "Spain (5 Registries)", "Western & Northern Europe", [72400199, 72400299, 72400399, 72400499, 72400699], 1988, 2016),
        ("CHE", "Switzerland (Geneva & Vaud)", "Western & Northern Europe", [75600299, 75600599], 1988, 2017),
    ]
    # Also save Korea Seoul (1993-2017) & Japan Miyagi (1978-2017) & USA NPCR (1998-2017) diagnostics

    with zipfile.ZipFile(RAW / "primary/CI5plus_Summary.zip") as z:
        dat = pd.read_csv(z.open("data.csv"))
    # Strict filter: female (sex==2), C50 (15), C56 (18), C25 (9), age 5..18 (20-24 .. 85+), year <= 2017
    dat = dat[(dat["sex"] == 2) & (dat["cancer_code"].isin([15, 18, 9])) &
              (dat["age"].between(5, 18)) & (dat["year"] <= 2017)].copy()
    assert dat["year"].max() == 2017, f"CI5plus max year mismatch: {dat['year'].max()}"

    age_map = {
        5: "20_24", 6: "25_29", 7: "30_34", 8: "35_39", 9: "40_44", 10: "45_49",
        11: "50_54", 12: "55_59", 13: "60_64", 14: "65_69", 15: "70_74", 16: "75_79",
        17: "80_plus", 18: "80_plus",
    }
    site_map = {15: "C50", 18: "C56", 9: "C25"}
    dat["band"] = dat["age"].map(age_map)
    dat["site"] = dat["cancer_code"].map(site_map)

    rows = []
    reg_used = set()
    for iso3, cname, reg_name, id_list, y0, y1 in CI5_CURATED:
        sub = dat[(dat["id_code"].isin(id_list)) & (dat["year"].between(y0, y1))].copy()
        # Verify constant registry presence for every year in [y0, y1]
        c50_yrs = sub[sub["site"] == "C50"].groupby("year")["id_code"].nunique()
        full_yrs = c50_yrs[c50_yrs == len(id_list)].index.tolist()
        sub = sub[sub["year"].isin(full_yrs)].copy()
        reg_used.update(id_list)
        # Sum across non-overlapping registries within country-year-site-band
        agg = sub.groupby(["year", "site", "band"], as_index=False)[["cases", "py"]].sum()
        piv_c = agg.pivot(index=["year", "site"], columns="band", values="cases").fillna(0.0)
        piv_p = agg.pivot(index=["year", "site"], columns="band", values="py").fillna(0.0)
        for b in AGE_BANDS_ALL:
            if b not in piv_c.columns:
                piv_c[b] = 0.0
                piv_p[b] = 0.0
        for (yr, site) in piv_c.index:
            rec = {
                "iso3": iso3, "country_name": cname, "region": reg_name,
                "Year": int(yr), "site": site, "n_registries": len(id_list),
            }
            for b in AGE_BANDS_ALL:
                rec[f"c_{b}"] = float(piv_c.loc[(yr, site), b])
                rec[f"py_{b}"] = float(piv_p.loc[(yr, site), b])
            rows.append(rec)

    ci5 = pd.DataFrame(rows)
    c_cols = pd.DataFrame({b: ci5[f"c_{b}"] for b in AGE_BANDS_ALL}, index=ci5.index)
    p_cols = pd.DataFrame({b: ci5[f"py_{b}"] for b in AGE_BANDS_ALL}, index=ci5.index)

    band_groups = {
        "20_49": ["20_24", "25_29", "30_34", "35_39", "40_44", "45_49"],
        "20_39": ["20_24", "25_29", "30_34", "35_39"],
        "40_49": ["40_44", "45_49"],
        "50_69": ["50_54", "55_59", "60_64", "65_69"],
        "70_79": ["70_74", "75_79"],
        "50_79": ["50_54", "55_59", "60_64", "65_69", "70_74", "75_79"],
        "50_plus": ["50_54", "55_59", "60_64", "65_69", "70_74", "75_79", "80_plus"],
        "20_79": AGE_BANDS_12,
        "20_plus": AGE_BANDS_ALL,
    }
    for grp_name, b_list in band_groups.items():
        ci5[f"cases_{grp_name}"] = c_cols[b_list].sum(axis=1)
        ci5[f"py_{grp_name}"] = p_cols[b_list].sum(axis=1)
        ci5[f"asir_{grp_name}"] = compute_asmr(c_cols, p_cols, b_list)

    ci5 = ci5.sort_values(["site", "iso3", "Year"]).reset_index(drop=True)
    ci5.to_csv(RES / "ci5plus_incidence_panel_41countries.csv.gz", index=False, compression="gzip")

    c50 = ci5[ci5["site"] == "C50"]
    summary = {
        "n_countries": int(c50["iso3"].nunique()),
        "n_non_overlapping_registries": len(reg_used),
        "year_min": int(c50["Year"].min()),
        "year_max": int(c50["Year"].max()),
        "c50_country_years": int(len(c50)),
        "c50_cases_20_plus": int(round(c50["cases_20_plus"].sum())),
        "c50_cases_20_49": int(round(c50["cases_20_49"].sum())),
        "c50_cases_50_plus": int(round(c50["cases_50_plus"].sum())),
        "c50_early_share_pct": round(float(c50["cases_20_49"].sum() / c50["cases_20_plus"].sum() * 100.0), 2),
    }
    print(f"  CI5plus Panel Saved: {summary['n_countries']} countries ({summary['n_non_overlapping_registries']} constant non-overlapping registries), "
          f"{summary['year_min']}–{summary['year_max']} (strict 2017 ceiling!), "
          f"C50 cases(20+)={summary['c50_cases_20_plus']:,} (Early 20-49={summary['c50_cases_20_49']:,} [{summary['c50_early_share_pct']}%]).")
    return ci5, summary


def build_covariates_and_policy(mort: pd.DataFrame):
    print("\n[3/4] Building Macro-Determinants (World Bank WDI + WHO GHO) & OECD Mammography Policy Table...")
    iso3_set = sorted(mort["iso3"].unique())

    # 1. World Bank WDI covariates
    wb_files = [
        ("tfr", "worldbank_fertility_tfr_1960_2024.csv"),
        ("gdp_ppp", "worldbank_gdp_pcap_ppp_1960_2024.csv"),
        ("female_labor", "worldbank_female_labor_force_1960_2024.csv"),
        ("female_tertiary_edu", "worldbank_female_tertiary_edu_1960_2024.csv"),
        ("health_exp_pcap", "worldbank_health_exp_pcap_2000_2024.csv"),
    ]
    cov_frames = []
    for varname, fname in wb_files:
        df = pd.read_csv(RAW / "validation" / fname)
        # Normalize column names
        cols = {c.lower(): c for c in df.columns}
        iso_col = cols.get("iso3") or cols.get("countryiso3code") or list(df.columns)[0]
        yr_col = cols.get("year") or cols.get("date")
        val_col = cols.get("value") or [c for c in df.columns if c not in (iso_col, yr_col, "country", "country_name")][0]
        sub = df[[iso_col, yr_col, val_col]].copy()
        sub.columns = ["iso3", "Year", varname]
        sub["Year"] = pd.to_numeric(sub["Year"], errors="coerce")
        sub[varname] = pd.to_numeric(sub[varname], errors="coerce")
        sub = sub[sub["iso3"].isin(iso3_set) & sub["Year"].notna()].copy()
        sub["Year"] = sub["Year"].astype(int)
        sub = sub.groupby(["iso3", "Year"], as_index=False)[varname].mean()
        cov_frames.append(sub)

    # 2. WHO GHO female obesity (BMI>=30), female mean BMI, recorded alcohol per capita
    def parse_gho(fname: str, varname: str, sex_filter=None, dim2_filter=None):
        with gzip.open(RAW / "validation" / fname, "rt", encoding="utf-8") as f:
            raw_obj = json.load(f)
        recs = raw_obj if isinstance(raw_obj, list) else raw_obj.get("value", [])
        rows = []
        for r in recs:
            iso = r.get("SpatialDim")
            if iso not in iso3_set:
                continue
            if sex_filter and r.get("Dim1") != sex_filter:
                continue
            if dim2_filter and r.get("Dim2") != dim2_filter:
                continue
            yr = r.get("TimeDim")
            val = r.get("NumericValue")
            if yr is not None and val is not None:
                rows.append((iso, int(yr), float(val)))
        d = pd.DataFrame(rows, columns=["iso3", "Year", varname])
        return d.groupby(["iso3", "Year"], as_index=False)[varname].mean()

    gho_ob = parse_gho("who_gho_female_bmi30_obesity.json.gz", "female_obesity_pct", sex_filter="SEX_FMLE")
    gho_bmi = parse_gho("who_gho_female_bmi_mean.json.gz", "female_bmi_mean", sex_filter="SEX_FMLE")
    gho_alc = parse_gho("who_gho_alcohol_per_capita.json.gz", "alcohol_liters_pcap", dim2_filter="ALCOHOLTYPE_SA_TOTAL")
    if len(gho_alc) < 500:
        with gzip.open(RAW / "validation/who_gho_alcohol_per_capita.json.gz", "rt", encoding="utf-8") as f:
            raw_obj = json.load(f)
        recs = raw_obj if isinstance(raw_obj, list) else raw_obj.get("value", [])
        d1_vals = pd.Series([r.get("Dim1") for r in recs]).value_counts().head(5).to_dict()
        print("  WHO GHO alcohol Dim1 top:", d1_vals)
        rows = [(r["SpatialDim"], int(r["TimeDim"]), float(r["NumericValue"])) for r in recs
                if r.get("SpatialDim") in iso3_set and r.get("Dim1") == "ALCOHOLTYPE_SA_TOTAL" and r.get("NumericValue") is not None]
        if len(rows) < 500:
            rows = [(r["SpatialDim"], int(r["TimeDim"]), float(r["NumericValue"])) for r in recs
                    if r.get("SpatialDim") in iso3_set and r.get("Dim1") in ("SA_TOTAL", "ALCOHOLTYPE_SA_TOTAL", None) and r.get("NumericValue") is not None]
        gho_alc = pd.DataFrame(rows, columns=["iso3", "Year", "alcohol_liters_pcap"]).groupby(["iso3", "Year"], as_index=False)["alcohol_liters_pcap"].mean()

    cov_frames.extend([gho_ob, gho_bmi, gho_alc])

    # 3. OECD DF_SCREEN mammography screening coverage (% of women 50-69)
    oecd = pd.read_csv(RAW / "validation/oecd_cancer_screening_df_screen.csv", low_memory=False)
    oecd_b = oecd[oecd["CANCER_SITE"] == "CICDMNBR"].copy()
    oecd_b["Year"] = pd.to_numeric(oecd_b["TIME_PERIOD"], errors="coerce")
    oecd_b["OBS_VALUE"] = pd.to_numeric(oecd_b["OBS_VALUE"], errors="coerce")
    oecd_prog = oecd_b[(oecd_b["Data source"] == "Programme data") & oecd_b["OBS_VALUE"].notna()][["REF_AREA", "Year", "OBS_VALUE"]].copy()
    oecd_prog.columns = ["iso3", "Year", "oecd_mammo_prog_pct"]
    oecd_prog["Year"] = oecd_prog["Year"].astype(int)
    oecd_prog = oecd_prog.groupby(["iso3", "Year"], as_index=False)["oecd_mammo_prog_pct"].mean()

    oecd_surv = oecd_b[(oecd_b["Data source"] == "Survey data") & oecd_b["OBS_VALUE"].notna()][["REF_AREA", "Year", "OBS_VALUE"]].copy()
    oecd_surv.columns = ["iso3", "Year", "oecd_mammo_surv_pct"]
    oecd_surv["Year"] = oecd_surv["Year"].astype(int)
    oecd_surv = oecd_surv.groupby(["iso3", "Year"], as_index=False)["oecd_mammo_surv_pct"].mean()

    cov_frames.extend([oecd_prog, oecd_surv])

    # Build full (iso3 x 1960..2024) covariate grid
    grid = pd.MultiIndex.from_product([iso3_set, range(1960, 2025)], names=["iso3", "Year"]).to_frame(index=False)
    for cf in cov_frames:
        grid = grid.merge(cf, on=["iso3", "Year"], how="left")
    grid.to_csv(RES / "macro_covariates_1960_2024.csv.gz", index=False, compression="gzip")

    # Build Country-Level Screening Policy & Metadata Table
    c50 = mort[mort["site"] == "C50"]
    pol_rows = []
    for who_code, (iso3, cname, reg) in sorted(WHO_TO_META.items(), key=lambda x: x[1][1]):
        sub = c50[c50["iso3"] == iso3]
        if len(sub) == 0:
            continue
        regime, g_yr, g_alt, tgt, src = SCREENING_POLICY.get(
            iso3, ("no_organized_program", None, None, "None", "IARC Vol. 15 / WHO / OECD")
        )
        o_p = oecd_prog[oecd_prog["iso3"] == iso3]["oecd_mammo_prog_pct"]
        o_s = oecd_surv[oecd_surv["iso3"] == iso3]["oecd_mammo_surv_pct"]
        pol_rows.append({
            "who_code": who_code,
            "iso3": iso3,
            "country_name": cname,
            "region": reg,
            "who_yr_min": int(sub["Year"].min()),
            "who_yr_max": int(sub["Year"].max()),
            "who_n_yrs": int(sub["Year"].nunique()),
            "c50_deaths_20_plus": int(round(sub["deaths_20_plus"].sum())),
            "c50_deaths_20_49": int(round(sub["deaths_20_49"].sum())),
            "c50_deaths_50_69": int(round(sub["deaths_50_69"].sum())),
            "screening_regime": regime,
            "screening_start_year": g_yr,
            "screening_start_year_alt": g_alt,
            "target_age_band": tgt,
            "policy_source": src,
            "oecd_prog_max_pct": round(float(o_p.max()), 1) if len(o_p) else np.nan,
            "oecd_prog_latest_pct": round(float(o_p.iloc[-1]), 1) if len(o_p) else np.nan,
            "oecd_surv_max_pct": round(float(o_s.max()), 1) if len(o_s) else np.nan,
        })
    pol_df = pd.DataFrame(pol_rows)
    pol_df.to_csv(RES / "screening_policy_table_77countries.csv", index=False)

    print("  Screening Regime Counts across 77 Countries:")
    print(pol_df["screening_regime"].value_counts().to_string())
    # Cross-validate OECD programmatic coverage: organized_50_69 vs no_organized_program
    org_cov = pol_df[pol_df["screening_regime"] == "organized_50_69"]["oecd_prog_max_pct"].dropna()
    no_cov = pol_df[pol_df["screening_regime"] == "no_organized_program"]["oecd_prog_max_pct"].dropna()
    print(f"  OECD DF_SCREEN Validation — Organized 50–69 (n={len(org_cov)} w/ OECD prog data): median peak coverage = {org_cov.median():.1f}% (IQR {org_cov.quantile(0.25):.1f}–{org_cov.quantile(0.75):.1f}%)")
    if len(no_cov) > 0:
        print(f"  OECD DF_SCREEN Validation — No Organized Program (n={len(no_cov)} w/ OECD prog data): median peak coverage = {no_cov.median():.1f}% (IQR {no_cov.quantile(0.25):.1f}–{no_cov.quantile(0.75):.1f}%)")
    return pol_df, grid


if __name__ == "__main__":
    mort, who_sum = build_who_mortality_panel()
    ci5, ci5_sum = build_ci5plus_panel()
    pol_df, cov_grid = build_covariates_and_policy(mort)

    # Check exact overlap of CI5plus and WHO Mortality
    overlap_iso3 = sorted(set(mort["iso3"].unique()) & set(ci5["iso3"].unique()))
    print(f"\n[4/4] Exact WHO Mortality ∩ IARC CI5plus Overlap: {len(overlap_iso3)} countries: {overlap_iso3}")
    out_meta = {
        "who_mortality_summary": who_sum,
        "ci5plus_summary": ci5_sum,
        "overlap_countries_n": len(overlap_iso3),
        "overlap_iso3": overlap_iso3,
        "screening_regime_counts": pol_df["screening_regime"].value_counts().to_dict(),
    }
    (RES / "step1_panel_summary.json").write_text(json.dumps(out_meta, indent=2), encoding="utf-8")
    print("DONE -> step1_panel_summary.json saved.")
