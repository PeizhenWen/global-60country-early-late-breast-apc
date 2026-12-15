#!/usr/bin/env python3
"""
LEGACY SPECIFICATION, retained so the pre-correction output can be audited.
Primary estimates are produced by 08_ije_upgrade.py: observed calendar years
(no consecutive re-indexing of gaps), ages 20–74, joint country-clustered drifts,
and low-rank cohort curvature. Do not treat this file's JSON as the submission result.

Step 2 (v2 — Country-FE-Adjusted Balanced-Safe Regional APC) —
Formal Holford–Carstensen Estimable Age-Period-Cohort (APC) Decomposition
(77 Countries WHO Mortality 1975–2024 & 41 Countries IARC CI5plus Incidence 1975–2017),
Incidence-to-Mortality Decoupling (36 Overlapping Countries, strict <=2017 ceiling),
Post-COVID 2020–2024 Mortality Disruption Audit, and Gelbach (2016) Exact Order-Invariant
Macro-Determinant Cohort Mediation/Decomposition (World Bank WDI + WHO GHO).
"""
import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

warnings.filterwarnings("ignore", category=RuntimeWarning)

BASE = Path(__file__).resolve().parents[2]
RES = BASE / "_WORK/03_results"

AGE_BANDS_12 = [
    "20_24", "25_29", "30_34", "35_39", "40_44", "45_49",
    "50_54", "55_59", "60_64", "65_69", "70_74", "75_79",
]
AGE_MIDS = np.array([22.5, 27.5, 32.5, 37.5, 42.5, 47.5, 52.5, 57.5, 62.5, 67.5, 72.5, 77.5])


def _orth_curvature(idx_arr: np.ndarray, n_levels: int):
    """Build orthogonalized curvature basis (orthogonal to intercept & linear trend)."""
    D = np.eye(n_levels)[idx_arr]
    x = np.arange(n_levels, dtype=float)
    X_lin = np.column_stack([np.ones(n_levels), x - x.mean()])
    Q_lin, _ = np.linalg.qr(X_lin)
    Proj_orth = np.eye(n_levels) - Q_lin @ Q_lin.T
    U, S, _ = np.linalg.svd(Proj_orth)
    B = U[:, S > 1e-10]
    return D @ B, B


def fit_holford_apc_panel(df_lexis: pd.DataFrame, periods: np.ndarray, ages: np.ndarray, with_country_fe: bool = False):
    """
    Exact Holford (1983) / Rosenberg et al. (2014) / Carstensen (2007) Estimable Quasi-Poisson APC Model.
    When `with_country_fe=True` (for multi-country regional/global pooling), includes country fixed effects
    so staggered country entry/exit NEVER introduces compositional step bias!
    `df_lexis` must have columns: ['iso3', 'ai', 'pi', 'ci', 'age', 'period', 'cohort', 'y', 'py'].
    """
    df = df_lexis[df_lexis["py"] > 0].copy().reset_index(drop=True)
    A = len(ages)
    P = len(periods)
    C_levels = A + P - 1
    n_obs = len(df)

    a_lin = df["age"].values - np.mean(ages)
    p_lin = df["period"].values - np.mean(periods)
    A_curv, B_a = _orth_curvature(df["ai"].values, A)
    P_curv, B_p = _orth_curvature(df["pi"].values, P)
    C_curv, B_c = _orth_curvature(df["ci"].values, C_levels)

    parts = [np.ones((n_obs, 1)), a_lin[:, None], p_lin[:, None], A_curv, P_curv, C_curv]
    idx_a_curv = slice(3, 3 + A_curv.shape[1])
    idx_p_curv = slice(3 + A_curv.shape[1], 3 + A_curv.shape[1] + P_curv.shape[1])
    idx_c_curv = slice(3 + A_curv.shape[1] + P_curv.shape[1], 3 + A_curv.shape[1] + P_curv.shape[1] + C_curv.shape[1])

    if with_country_fe and df["iso3"].nunique() > 1:
        fe_c = pd.get_dummies(df["iso3"], drop_first=True, dtype=float).values
        parts.append(fe_c)
    else:
        fe_c = None

    X = np.hstack(parts)
    glm = sm.GLM(df["y"].values, X, family=sm.families.Poisson(), offset=np.log(df["py"].values))
    res = glm.fit(maxiter=200)
    df_resid = max(1, n_obs - X.shape[1])
    phi = float(res.pearson_chi2 / df_resid)
    scale = max(1.0, phi)
    cov_qp = res.cov_params() * scale
    params = res.params

    # 1. Identifiable Net Drift (%/yr)
    drift = float(params[2])
    drift_se = float(np.sqrt(max(0.0, cov_qp[2, 2])))
    net_drift_pct = float(100.0 * (np.exp(drift) - 1.0))
    net_drift_lo = float(100.0 * (np.exp(drift - 1.96 * drift_se) - 1.0))
    net_drift_hi = float(100.0 * (np.exp(drift + 1.96 * drift_se) - 1.0))
    net_drift_p = float(2.0 * (1.0 - stats.norm.cdf(abs(drift / drift_se)))) if drift_se > 0 else 1.0

    # 2. Identifiable Local Drifts by 5-year age band (with Country FE when regional!)
    X_loc_parts = [np.column_stack([(df["ai"].values == ai).astype(float) for ai in range(A)]),
                   np.column_stack([(df["ai"].values == ai).astype(float) * p_lin for ai in range(A)])]
    if fe_c is not None:
        X_loc_parts.append(fe_c)
    X_loc = np.hstack(X_loc_parts)
    res_loc = sm.GLM(df["y"].values, X_loc, family=sm.families.Poisson(), offset=np.log(df["py"].values)).fit(maxiter=200)
    phi_loc = max(1.0, float(res_loc.pearson_chi2 / max(1, n_obs - X_loc.shape[1])))
    cov_loc = res_loc.cov_params() * phi_loc
    slopes = res_loc.params[A:2 * A]
    cov_slopes = cov_loc[A:2 * A, A:2 * A]

    local_drifts = []
    for ai in range(A):
        b = float(slopes[ai])
        se = float(np.sqrt(max(0.0, cov_slopes[ai, ai])))
        local_drifts.append({
            "age_band": AGE_BANDS_12[ai],
            "age_mid": float(ages[ai]),
            "drift_pct": float(100.0 * (np.exp(b) - 1.0)),
            "ci_lo": float(100.0 * (np.exp(b - 1.96 * se) - 1.0)),
            "ci_hi": float(100.0 * (np.exp(b + 1.96 * se) - 1.0)),
            "p_value": float(2.0 * (1.0 - stats.norm.cdf(abs(b / se)))) if se > 0 else 1.0,
        })

    # Wald heterogeneity test across 12 age bands
    R_het = np.zeros((A - 1, A))
    for i in range(A - 1):
        R_het[i, i] = 1.0
        R_het[i, i + 1] = -1.0
    diff_het = R_het @ slopes
    V_het = R_het @ cov_slopes @ R_het.T
    chi2_het = float(diff_het.T @ np.linalg.pinv(V_het) @ diff_het)
    p_het = float(1.0 - stats.chi2.cdf(chi2_het, df=A - 1))

    # Exact Stratum Drifts (20-49, 20-39, 40-49, 50-79, 50-69, 70-79) with Country FE when regional
    def fit_stratum(age_indices):
        sub = df[df["ai"].isin(age_indices)].copy()
        a_u = sorted(sub["ai"].unique())
        D_a = np.column_stack([(sub["ai"].values == k).astype(float) for k in a_u])
        t_c = (sub["period"].values - sub["period"].mean())[:, None]
        p_list = [D_a, t_c]
        if with_country_fe and sub["iso3"].nunique() > 1:
            p_list.append(pd.get_dummies(sub["iso3"], drop_first=True, dtype=float).values)
        Xs = np.hstack(p_list)
        rs = sm.GLM(sub["y"].values, Xs, family=sm.families.Poisson(), offset=np.log(sub["py"].values)).fit(maxiter=200)
        sc = max(1.0, float(rs.pearson_chi2 / max(1, len(sub) - Xs.shape[1])))
        t_idx = len(a_u)
        b = float(rs.params[t_idx])
        se = float(np.sqrt(max(0.0, rs.cov_params()[t_idx, t_idx] * sc)))
        return (b, se, float(100.0 * (np.exp(b) - 1.0)),
                float(100.0 * (np.exp(b - 1.96 * se) - 1.0)),
                float(100.0 * (np.exp(b + 1.96 * se) - 1.0)),
                float(2.0 * (1.0 - stats.norm.cdf(abs(b / se)))) if se > 0 else 1.0)

    b_e, se_e, d_e, d_e_lo, d_e_hi, p_e = fit_stratum([0, 1, 2, 3, 4, 5])
    b_l, se_l, d_l, d_l_lo, d_l_hi, p_l = fit_stratum([6, 7, 8, 9, 10, 11])
    _, _, d_2039, d_2039_lo, d_2039_hi, _ = fit_stratum([0, 1, 2, 3])
    _, _, d_4049, d_4049_lo, d_4049_hi, _ = fit_stratum([4, 5])
    _, _, d_5069, d_5069_lo, d_5069_hi, _ = fit_stratum([6, 7, 8, 9])
    _, _, d_7079, d_7079_lo, d_7079_hi, _ = fit_stratum([10, 11])

    div_b = b_e - b_l
    div_se = float(np.sqrt(se_e ** 2 + se_l ** 2))
    div_p = float(2.0 * (1.0 - stats.norm.cdf(abs(div_b / div_se)))) if div_se > 0 else 1.0

    # 3. Identifiable Cohort Curvature Deviations & Holford Cohort RR (anchored at ref ~1945)
    theta_c = params[idx_c_curv]
    cov_c = cov_qp[idx_c_curv, idx_c_curv]
    chi2_coh = float(theta_c.T @ np.linalg.pinv(cov_c) @ theta_c)
    p_coh_curv = float(1.0 - stats.chi2.cdf(chi2_coh, df=len(theta_c)))

    c_dev = B_c @ theta_c
    cov_c_dev = B_c @ cov_c @ B_c.T
    c_mids = np.array([periods[0] - ages[-1] + 5.0 * k for k in range(C_levels)])
    ref_idx = int(np.argmin(np.abs(c_mids - 1945.0)))

    cohort_rows = []
    for k in range(C_levels):
        sub_k = df[df["ci"] == k]
        tot_y_k = float(sub_k["y"].sum())
        n_ap_cells = int(sub_k[["ai", "pi"]].drop_duplicates().shape[0])
        if tot_y_k < 25 or n_ap_cells < 2:
            continue
        dc_yr = c_mids[k] - c_mids[ref_idx]
        L = np.zeros(X.shape[1])
        L[2] = dc_yr
        L[idx_c_curv] = B_c[k, :] - B_c[ref_idx, :]
        est_log_rr = float(L @ params)
        se_log_rr = float(np.sqrt(max(0.0, L @ cov_qp @ L)))
        dev_se = float(np.sqrt(max(0.0, cov_c_dev[k, k])))
        if se_log_rr > 3.0 or dev_se > 3.0:
            continue
        cohort_rows.append({
            "cohort_mid": float(c_mids[k]),
            "n_ap_cells": n_ap_cells,
            "total_events": tot_y_k,
            "dev_log": float(c_dev[k]),
            "dev_rr": float(np.exp(c_dev[k])),
            "dev_lo": float(np.exp(c_dev[k] - 1.96 * dev_se)),
            "dev_hi": float(np.exp(c_dev[k] + 1.96 * dev_se)),
            "holford_rr": float(np.exp(est_log_rr)),
            "holford_rr_lo": float(np.exp(est_log_rr - 1.96 * se_log_rr)),
            "holford_rr_hi": float(np.exp(est_log_rr + 1.96 * se_log_rr)),
        })

    # 4. Identifiable Period Deviations
    theta_p = params[idx_p_curv]
    cov_p = cov_qp[idx_p_curv, idx_p_curv]
    chi2_per = float(theta_p.T @ np.linalg.pinv(cov_p) @ theta_p)
    p_per_curv = float(1.0 - stats.chi2.cdf(chi2_per, df=len(theta_p)))
    p_dev = B_p @ theta_p
    cov_p_dev = B_p @ cov_p @ B_p.T
    period_rows = []
    for pi in range(P):
        se_p = float(np.sqrt(max(0.0, cov_p_dev[pi, pi])))
        period_rows.append({
            "period_mid": float(periods[pi]),
            "dev_log": float(p_dev[pi]),
            "dev_rr": float(np.exp(p_dev[pi])),
            "dev_lo": float(np.exp(p_dev[pi] - 1.96 * se_p)),
            "dev_hi": float(np.exp(p_dev[pi] + 1.96 * se_p)),
        })

    return {
        "n_cells": n_obs,
        "dispersion_phi": phi,
        "country_fe_adjusted": bool(with_country_fe and fe_c is not None),
        "net_drift_20_79_pct": net_drift_pct,
        "net_drift_20_79_ci": [net_drift_lo, net_drift_hi],
        "net_drift_20_79_p": net_drift_p,
        "early_20_49_drift_pct": d_e,
        "early_20_49_drift_ci": [d_e_lo, d_e_hi],
        "early_20_49_drift_p": p_e,
        "early_20_39_drift_pct": d_2039,
        "early_20_39_drift_ci": [d_2039_lo, d_2039_hi],
        "early_40_49_drift_pct": d_4049,
        "early_40_49_drift_ci": [d_4049_lo, d_4049_hi],
        "late_50_79_drift_pct": d_l,
        "late_50_79_drift_ci": [d_l_lo, d_l_hi],
        "late_50_79_drift_p": p_l,
        "late_50_69_drift_pct": d_5069,
        "late_50_69_drift_ci": [d_5069_lo, d_5069_hi],
        "late_70_79_drift_pct": d_7079,
        "late_70_79_drift_ci": [d_7079_lo, d_7079_hi],
        "early_minus_late_pct_pt": float(d_e - d_l),
        "early_minus_late_p": div_p,
        "local_drift_het_chi2": chi2_het,
        "local_drift_het_p": p_het,
        "cohort_curvature_chi2": chi2_coh,
        "cohort_curvature_p": p_coh_curv,
        "period_curvature_chi2": chi2_per,
        "period_curvature_p": p_per_curv,
        "ref_cohort_mid": float(c_mids[ref_idx]),
        "local_drifts": local_drifts,
        "cohort_effects": cohort_rows,
        "period_effects": period_rows,
    }


def build_country_lexis_df(df_sub: pd.DataFrame, d_prefix: str, p_prefix: str, yr_min: int, yr_max: int):
    """Build country x 5-yr age x 5-yr period Lexis panel (exact 5-yr step)."""
    p_starts = list(range(yr_min, yr_max - 2, 5))
    periods_all = [ps + 2.5 for ps in p_starts]
    rows = []
    for iso3, g in df_sub.groupby("iso3"):
        for pi, ps in enumerate(p_starts):
            sub = g[(g["Year"] >= ps) & (g["Year"] <= ps + 4)]
            if len(sub) >= 3:
                for ai, b in enumerate(AGE_BANDS_12):
                    y_val = float(sub[f"{d_prefix}{b}"].sum())
                    py_val = float(sub[f"{p_prefix}{b}"].sum())
                    if py_val > 0:
                        ci = (len(AGE_BANDS_12) - 1 - ai) + pi
                        rows.append((iso3, ai, pi, ci, AGE_MIDS[ai], periods_all[pi], periods_all[pi] - AGE_MIDS[ai], y_val, py_val))
    if not rows:
        return None, None
    lex = pd.DataFrame(rows, columns=["iso3", "ai", "pi", "ci", "age", "period", "cohort", "y", "py"])
    # Reindex pi consecutively if leading/trailing periods are empty
    obs_pis = sorted(lex["pi"].unique())
    if len(obs_pis) < 4:
        return None, None
    pi_remap = {old: new for new, old in enumerate(obs_pis)}
    lex["pi"] = lex["pi"].map(pi_remap)
    lex["ci"] = (len(AGE_BANDS_12) - 1 - lex["ai"]) + lex["pi"]
    periods_obs = np.array([periods_all[old] for old in obs_pis])
    return lex, periods_obs


def run_all_apc(mort: pd.DataFrame, ci5: pd.DataFrame, pol: pd.DataFrame):
    print("[1/4] Fitting Country-FE-Adjusted Holford–Carstensen Estimable APC Models...")
    c50_m = mort[mort["site"] == "C50"].copy()
    c50_i = ci5[ci5["site"] == "C50"].copy()

    # A. Global & Super-Regional Mortality APC (1975-2024, Country-FE-adjusted!)
    reg_apc_mort = {}
    for label, sub in [("Global (77 Countries)", c50_m)] + [(r, g) for r, g in c50_m.groupby("region")]:
        lex, pers = build_country_lexis_df(sub, "d_", "p_", 1975, 2024)
        res = fit_holford_apc_panel(lex, pers, AGE_MIDS, with_country_fe=True)
        res["n_countries"] = int(sub["iso3"].nunique())
        res["total_deaths_20_79"] = int(round(sub["deaths_20_79"].sum()))
        res["total_deaths_20_49"] = int(round(sub["deaths_20_49"].sum()))
        res["total_deaths_50_79"] = int(round(sub["deaths_50_79"].sum()))
        reg_apc_mort[label] = res
        print(f"  Mort APC (CFE) [{label:40s}] (N={res['n_countries']:2d}): Net={res['net_drift_20_79_pct']:+.2f}% | "
              f"Early={res['early_20_49_drift_pct']:+.2f}% vs Late={res['late_50_79_drift_pct']:+.2f}% | "
              f"E-L={res['early_minus_late_pct_pt']:+.2f} pp (P={res['early_minus_late_p']:.2e})")

    # B. Global & Super-Regional Incidence APC (1978-2017, strict <=2017 ceiling, Country-FE-adjusted!)
    reg_apc_inc = {}
    for label, sub in [("Global CI5plus (41 Countries)", c50_i)] + [(r, g) for r, g in c50_i.groupby("region")]:
        lex, pers = build_country_lexis_df(sub, "c_", "py_", 1978, 2017)
        if lex is None:
            continue
        res = fit_holford_apc_panel(lex, pers, AGE_MIDS, with_country_fe=True)
        res["n_countries"] = int(sub["iso3"].nunique())
        res["total_cases_20_79"] = int(round(sub["cases_20_79"].sum()))
        res["year_max"] = int(sub["Year"].max())
        reg_apc_inc[label] = res
        print(f"  Inc  APC (CFE) [{label:40s}] (N={res['n_countries']:2d}, max={res['year_max']}): Net={res['net_drift_20_79_pct']:+.2f}% | "
              f"Early={res['early_20_49_drift_pct']:+.2f}% vs Late={res['late_50_79_drift_pct']:+.2f}% | "
              f"E-L={res['early_minus_late_pct_pt']:+.2f} pp (P={res['early_minus_late_p']:.2e})")

    # C. Country-by-Country Mortality APC (all 77 countries)
    country_mort_rows = []
    for iso3, g in c50_m.groupby("iso3"):
        g_s = g.sort_values("Year")
        y0, y1 = int(g_s["Year"].min()), int(g_s["Year"].max())
        p0 = max(1975, (y0 // 5) * 5)
        lex, pers = build_country_lexis_df(g_s, "d_", "p_", p0, y1)
        if lex is None:
            continue
        r = fit_holford_apc_panel(lex, pers, AGE_MIDS, with_country_fe=False)
        # Modern 2000-2024 drift
        g_mod = g_s[g_s["Year"] >= 2000]
        lex_m, pers_m = build_country_lexis_df(g_mod, "d_", "p_", 2000, y1)
        r_mod = fit_holford_apc_panel(lex_m, pers_m, AGE_MIDS, with_country_fe=False) if lex_m is not None else None
        country_mort_rows.append({
            "iso3": iso3,
            "country_name": g_s["country_name"].iloc[0],
            "region": g_s["region"].iloc[0],
            "yr_min": y0, "yr_max": y1, "n_yrs": int(g_s["Year"].nunique()),
            "deaths_20_plus": int(round(g_s["deaths_20_plus"].sum())),
            "deaths_20_49": int(round(g_s["deaths_20_49"].sum())),
            "early_share_latest_pct": float(g_s.tail(5)["deaths_20_49"].sum() / g_s.tail(5)["deaths_20_plus"].sum() * 100.0),
            "asmr_20_49_first5": float(g_s.head(5)["asmr_20_49"].mean()),
            "asmr_20_49_last5": float(g_s.tail(5)["asmr_20_49"].mean()),
            "asmr_50_79_first5": float(g_s.head(5)["asmr_50_79"].mean()),
            "asmr_50_79_last5": float(g_s.tail(5)["asmr_50_79"].mean()),
            "net_drift_20_79": r["net_drift_20_79_pct"],
            "early_drift_20_49": r["early_20_49_drift_pct"],
            "early_drift_lo": r["early_20_49_drift_ci"][0],
            "early_drift_hi": r["early_20_49_drift_ci"][1],
            "early_drift_p": r["early_20_49_drift_p"],
            "late_drift_50_79": r["late_50_79_drift_pct"],
            "late_drift_lo": r["late_50_79_drift_ci"][0],
            "late_drift_hi": r["late_50_79_drift_ci"][1],
            "late_drift_p": r["late_50_79_drift_p"],
            "early_minus_late_pp": r["early_minus_late_pct_pt"],
            "early_minus_late_p": r["early_minus_late_p"],
            "cohort_curv_p": r["cohort_curvature_p"],
            "modern_2000_early_drift": r_mod["early_20_49_drift_pct"] if r_mod else np.nan,
            "modern_2000_late_drift": r_mod["late_50_79_drift_pct"] if r_mod else np.nan,
        })
    cm_df = pd.DataFrame(country_mort_rows).merge(
        pol[["iso3", "screening_regime", "screening_start_year", "oecd_prog_max_pct"]], on="iso3", how="left"
    )
    cm_df.to_csv(RES / "country_apc_mortality_77countries.csv", index=False)

    # D. Country-by-Country Incidence APC (all 41 CI5plus countries, strict <=2017)
    country_inc_rows = []
    for iso3, g in c50_i.groupby("iso3"):
        g_s = g.sort_values("Year")
        y0, y1 = int(g_s["Year"].min()), int(g_s["Year"].max())
        offset = (y1 - 4) % 5
        p0 = y0 if (y0 % 5 == offset) else y0 + ((offset - y0) % 5)
        if y1 - p0 + 1 < 15:
            p0 = max(y0, y1 - 19)
        lex_i, pers_i = build_country_lexis_df(g_s, "c_", "py_", p0, y1)
        if lex_i is None:
            def ann_drift(bands):
                rr = []
                t0 = g_s["Year"].mean()
                for _, row in g_s.iterrows():
                    for ai, b in enumerate(bands):
                        if row[f"py_{b}"] > 0:
                            rr.append((ai, row["Year"] - t0, row[f"c_{b}"], row[f"py_{b}"]))
                dd = pd.DataFrame(rr, columns=["ai", "t", "y", "py"])
                X = np.column_stack([np.eye(len(bands))[dd["ai"].values], dd["t"].values])
                fit = sm.GLM(dd["y"].values, X, family=sm.families.Poisson(), offset=np.log(dd["py"].values)).fit(maxiter=100)
                sc = max(1.0, float(fit.pearson_chi2 / max(1, len(dd) - X.shape[1])))
                b = float(fit.params[-1])
                se = float(np.sqrt(fit.cov_params()[-1, -1] * sc))
                return float(100 * (np.exp(b) - 1)), float(100 * (np.exp(b - 1.96 * se) - 1)), float(100 * (np.exp(b + 1.96 * se) - 1)), float(2 * (1 - stats.norm.cdf(abs(b / se))))
            de, delo, dehi, dep = ann_drift(AGE_BANDS_12[:6])
            dl, dllo, dlhi, dlp = ann_drift(AGE_BANDS_12[6:])
            dn, _, _, _ = ann_drift(AGE_BANDS_12)
            diff_pp = de - dl
        else:
            ri = fit_holford_apc_panel(lex_i, pers_i, AGE_MIDS, with_country_fe=False)
            de, delo, dehi, dep = ri["early_20_49_drift_pct"], ri["early_20_49_drift_ci"][0], ri["early_20_49_drift_ci"][1], ri["early_20_49_drift_p"]
            dl, dllo, dlhi, dlp = ri["late_50_79_drift_pct"], ri["late_50_79_drift_ci"][0], ri["late_50_79_drift_ci"][1], ri["late_50_79_drift_p"]
            dn = ri["net_drift_20_79_pct"]
            diff_pp = ri["early_minus_late_pct_pt"]
        country_inc_rows.append({
            "iso3": iso3,
            "country_name": g_s["country_name"].iloc[0],
            "region": g_s["region"].iloc[0],
            "inc_yr_min": y0, "inc_yr_max": y1, "inc_n_yrs": int(g_s["Year"].nunique()),
            "cases_20_plus": int(round(g_s["cases_20_plus"].sum())),
            "early_inc_share_latest_pct": float(g_s.tail(5)["cases_20_49"].sum() / g_s.tail(5)["cases_20_plus"].sum() * 100.0),
            "asir_20_49_first5": float(g_s.head(5)["asir_20_49"].mean()),
            "asir_20_49_last5": float(g_s.tail(5)["asir_20_49"].mean()),
            "asir_50_79_first5": float(g_s.head(5)["asir_50_79"].mean()),
            "asir_50_79_last5": float(g_s.tail(5)["asir_50_79"].mean()),
            "inc_net_drift_20_79": dn,
            "inc_early_drift_20_49": de, "inc_early_lo": delo, "inc_early_hi": dehi, "inc_early_p": dep,
            "inc_late_drift_50_79": dl, "inc_late_lo": dllo, "inc_late_hi": dlhi, "inc_late_p": dlp,
            "inc_early_minus_late_pp": diff_pp,
        })
    ci_df = pd.DataFrame(country_inc_rows)
    ci_df.to_csv(RES / "country_apc_incidence_41countries.csv", index=False)

    # E. Common-Window Incidence-to-Mortality Decoupling (36 Overlapping Countries, strict <=2017)
    ov_iso3 = sorted(set(c50_m["iso3"].unique()) & set(c50_i["iso3"].unique()))
    dec_rows = []
    for iso3 in ov_iso3:
        gm = c50_m[(c50_m["iso3"] == iso3) & (c50_m["Year"] <= 2017)]
        gi = c50_i[(c50_i["iso3"] == iso3) & (c50_i["Year"] <= 2017)]
        common_yrs = sorted(set(gm["Year"]) & set(gi["Year"]))
        if len(common_yrs) < 12:
            continue
        gm = gm[gm["Year"].isin(common_yrs)].sort_values("Year")
        gi = gi[gi["Year"].isin(common_yrs)].sort_values("Year")

        def exact_ann_drift(df_x, d_pre, p_pre, bands):
            rr = []
            t0 = df_x["Year"].mean()
            for _, row in df_x.iterrows():
                for ai, b in enumerate(bands):
                    if row[f"{p_pre}{b}"] > 0:
                        rr.append((ai, row["Year"] - t0, row[f"{d_pre}{b}"], row[f"{p_pre}{b}"]))
            dd = pd.DataFrame(rr, columns=["ai", "t", "y", "py"])
            X = np.column_stack([np.eye(len(bands))[dd["ai"].values], dd["t"].values])
            fit = sm.GLM(dd["y"].values, X, family=sm.families.Poisson(), offset=np.log(dd["py"].values)).fit(maxiter=100)
            sc = max(1.0, float(fit.pearson_chi2 / max(1, len(dd) - X.shape[1])))
            b = float(fit.params[-1])
            se = float(np.sqrt(fit.cov_params()[-1, -1] * sc))
            return float(100 * (np.exp(b) - 1)), se

        inc_e, _ = exact_ann_drift(gi, "c_", "py_", AGE_BANDS_12[:6])
        mort_e, _ = exact_ann_drift(gm, "d_", "p_", AGE_BANDS_12[:6])
        inc_l, _ = exact_ann_drift(gi, "c_", "py_", AGE_BANDS_12[6:])
        mort_l, _ = exact_ann_drift(gm, "d_", "p_", AGE_BANDS_12[6:])
        mir_e_first = float(gm.head(5)["asmr_20_49"].mean() / gi.head(5)["asir_20_49"].mean())
        mir_e_last = float(gm.tail(5)["asmr_20_49"].mean() / gi.tail(5)["asir_20_49"].mean())
        mir_l_first = float(gm.head(5)["asmr_50_79"].mean() / gi.head(5)["asir_50_79"].mean())
        mir_l_last = float(gm.tail(5)["asmr_50_79"].mean() / gi.tail(5)["asir_50_79"].mean())
        dec_rows.append({
            "iso3": iso3, "country_name": gm["country_name"].iloc[0], "region": gm["region"].iloc[0],
            "common_yr_min": int(min(common_yrs)), "common_yr_max": int(max(common_yrs)), "common_n_yrs": len(common_yrs),
            "inc_early_drift": inc_e, "mort_early_drift": mort_e, "decoupling_early_pp": inc_e - mort_e,
            "inc_late_drift": inc_l, "mort_late_drift": mort_l, "decoupling_late_pp": inc_l - mort_l,
            "mir_early_first5": mir_e_first, "mir_early_last5": mir_e_last,
            "mir_early_rel_chg_pct": 100.0 * (mir_e_last / mir_e_first - 1.0),
            "mir_late_first5": mir_l_first, "mir_late_last5": mir_l_last,
            "mir_late_rel_chg_pct": 100.0 * (mir_l_last / mir_l_first - 1.0),
        })
    dec_df = pd.DataFrame(dec_rows).merge(pol[["iso3", "screening_regime"]], on="iso3", how="left")
    dec_df.to_csv(RES / "incidence_mortality_decoupling_36countries.csv", index=False)

    # F. Post-COVID 2020-2024 vs 2010-2019 Trend Audit
    covid_rows = []
    for iso3, g in c50_m.groupby("iso3"):
        pre = g[g["Year"].between(2015, 2019)]
        post = g[g["Year"].between(2020, 2024)]
        base10 = g[g["Year"].between(2010, 2019)]
        if len(pre) >= 3 and len(post) >= 2 and len(base10) >= 6:
            rec = {"iso3": iso3, "region": g["region"].iloc[0], "n_post_yrs": len(post), "max_post_yr": int(post["Year"].max())}
            for band in ["20_49", "50_69", "50_79"]:
                slope, intercept = np.polyfit(base10["Year"].values, np.log(np.maximum(base10[f"asmr_{band}"].values, 1e-4)), 1)
                pred_post = np.exp(intercept + slope * post["Year"].values)
                rec[f"pct_dev_{band}"] = float(100.0 * (post[f"asmr_{band}"].values.mean() / pred_post.mean() - 1.0))
                rec[f"raw_chg_{band}"] = float(100.0 * (post[f"asmr_{band}"].mean() / pre[f"asmr_{band}"].mean() - 1.0))
            covid_rows.append(rec)
    cov_audit_df = pd.DataFrame(covid_rows)
    cov_audit_df.to_csv(RES / "post_covid_mortality_audit.csv", index=False)
    covid_summary = {"n_countries": len(cov_audit_df)}
    for band in ["20_49", "50_69", "50_79"]:
        vals = cov_audit_df[f"pct_dev_{band}"].dropna()
        _, p_w = stats.wilcoxon(vals)
        covid_summary[f"median_excess_vs_trend_{band}_pct"] = float(vals.median())
        covid_summary[f"iqr_excess_vs_trend_{band}_pct"] = [float(vals.quantile(0.25)), float(vals.quantile(0.75))]
        covid_summary[f"wilcoxon_p_{band}"] = float(p_w)
        covid_summary[f"median_raw_chg_{band}_pct"] = float(cov_audit_df[f"raw_chg_{band}"].median())

    return reg_apc_mort, reg_apc_inc, cm_df, ci_df, dec_df, covid_summary


def run_macro_mediation_gelbach(mort: pd.DataFrame, ci5: pd.DataFrame, cov: pd.DataFrame):
    print("\n[2/4] Running Macro-Determinant Cohort Mediation & Gelbach (2016) Exact Order-Invariant Decomposition...")
    cov_s = cov.sort_values(["iso3", "Year"]).copy()
    for lag in [10, 15, 20]:
        cov_s[f"tfr_lag{lag}"] = cov_s.groupby("iso3")["tfr"].shift(lag)
    cov_s["ob_lag10"] = cov_s.groupby("iso3")["female_obesity_pct"].shift(10)
    cov_s["alc_lag10"] = cov_s.groupby("iso3")["alcohol_liters_pcap"].shift(10)
    cov_s["log_gdp"] = np.log(np.maximum(cov_s["gdp_ppp"], 100.0))

    c50_m = mort[mort["site"] == "C50"].merge(cov_s, on=["iso3", "Year"], how="left")
    c50_m["log_asmr_early"] = np.log(np.maximum(c50_m["asmr_20_49"], 0.05))
    c50_m["log_asmr_late"] = np.log(np.maximum(c50_m["asmr_50_79"], 0.05))
    c50_m["log_ratio_e_to_l"] = c50_m["log_asmr_early"] - c50_m["log_asmr_late"]

    req_vars = ["tfr_lag15", "ob_lag10", "alc_lag10", "log_gdp", "female_labor"]
    pan = c50_m.dropna(subset=req_vars + ["log_asmr_early", "log_asmr_late"]).copy()
    pan["t_dec"] = (pan["Year"] - 1990.0) / 10.0

    def fit_twfe(df_in, y_col, x_cols):
        fe_c = pd.get_dummies(df_in["iso3"], drop_first=True, dtype=float)
        fe_y = pd.get_dummies(df_in["Year"], drop_first=True, dtype=float)
        X = sm.add_constant(pd.concat([df_in[x_cols].astype(float), fe_y, fe_c], axis=1))
        fit = sm.OLS(df_in[y_col].astype(float), X).fit(cov_type="cluster", cov_kwds={"groups": df_in["iso3"]})
        out = {"n_obs": int(len(df_in)), "n_countries": int(df_in["iso3"].nunique()), "r2": float(fit.rsquared)}
        for col in x_cols:
            b, se, p = float(fit.params[col]), float(fit.bse[col]), float(fit.pvalues[col])
            out[col] = {
                "beta": b, "se": se, "ci_lo": b - 1.96 * se, "ci_hi": b + 1.96 * se,
                "pct_change_per_unit": float(100.0 * (np.exp(b) - 1.0)),
                "pct_ci": [float(100.0 * (np.exp(b - 1.96 * se) - 1.0)), float(100.0 * (np.exp(b + 1.96 * se) - 1.0))],
                "p_value": p,
            }
        return out

    twfe_early = fit_twfe(pan, "log_asmr_early", req_vars)
    twfe_late = fit_twfe(pan, "log_asmr_late", req_vars)
    twfe_ratio = fit_twfe(pan, "log_ratio_e_to_l", req_vars)

    c50_i = ci5[ci5["site"] == "C50"].merge(cov_s, on=["iso3", "Year"], how="left")
    c50_i["log_asir_early"] = np.log(np.maximum(c50_i["asir_20_49"], 0.1))
    c50_i["log_asir_late"] = np.log(np.maximum(c50_i["asir_50_79"], 0.1))
    pan_i = c50_i.dropna(subset=req_vars + ["log_asir_early", "log_asir_late"]).copy()
    twfe_inc_early = fit_twfe(pan_i, "log_asir_early", req_vars)
    twfe_inc_late = fit_twfe(pan_i, "log_asir_late", req_vars)

    # Exact Gelbach (2016) Decomposition with Country-Clustered Bootstrap (B=1,000) on ALL 73 Countries:
    # Transitioning & Non-Western Economies (N=49) vs High-Income Western Economies (Western/Northern Europe + North America/Oceania, N=24)
    sub_all = pan.copy()
    sub_all["is_nonwest"] = (~sub_all["region"].isin(["Western & Northern Europe", "North America & Oceania"])).astype(float)
    sub_all["nw_x_t"] = sub_all["is_nonwest"] * sub_all["t_dec"]
    fe_all = pd.get_dummies(sub_all["iso3"], drop_first=True, dtype=float)
    Xb = sm.add_constant(pd.concat([sub_all[["t_dec", "nw_x_t"]], fe_all], axis=1))
    Xf = sm.add_constant(pd.concat([sub_all[["t_dec", "nw_x_t"] + req_vars], fe_all], axis=1))
    fb = sm.OLS(sub_all["log_asmr_early"], Xb).fit(cov_type="cluster", cov_kwds={"groups": sub_all["iso3"]})
    ff = sm.OLS(sub_all["log_asmr_early"], Xf).fit(cov_type="cluster", cov_kwds={"groups": sub_all["iso3"]})
    bb, bf = float(fb.params["nw_x_t"]), float(ff.params["nw_x_t"])
    tot_exp = bb - bf

    comps = {}
    for v in req_vars:
        ga = float(sm.OLS(sub_all[v], Xb).fit().params["nw_x_t"])
        bv = float(ff.params[v])
        dv = ga * bv
        comps[v] = {
            "aux_exposure_trend_diff": ga, "full_model_beta": bv, "delta_explained": dv,
            "pct_of_base_gap": float(100.0 * dv / bb),
        }
    assert abs(sum(c["delta_explained"] for c in comps.values()) - tot_exp) < 1e-8

    # Cluster bootstrap (B=1,000 stratified by Non-West / West country clusters)
    rng = np.random.default_rng(20261211)
    nw_isos = sorted(sub_all[sub_all["is_nonwest"] == 1]["iso3"].unique())
    w_isos = sorted(sub_all[sub_all["is_nonwest"] == 0]["iso3"].unique())
    # Pre-split dataframes for fast bootstrap
    by_iso = {iso: sub_all[sub_all["iso3"] == iso] for iso in nw_isos + w_isos}
    b_tot_pct = []
    b_comp = {v: [] for v in req_vars}
    for _ in range(1000):
        s_nw = rng.choice(nw_isos, size=len(nw_isos), replace=True)
        s_w = rng.choice(w_isos, size=len(w_isos), replace=True)
        chunks = []
        for idx_c, iso in enumerate(list(s_nw) + list(s_w)):
            d0 = by_iso[iso].copy()
            d0["bid"] = idx_c
            chunks.append(d0)
        bd = pd.concat(chunks, ignore_index=True)
        # Fast within-cluster demeaning (exact Frisch-Waugh equivalence to country FE!)
        cols_dm = ["log_asmr_early", "t_dec", "nw_x_t"] + req_vars
        bd_dm = bd[cols_dm] - bd.groupby("bid")[cols_dm].transform("mean")
        Xb_m = bd_dm[["t_dec", "nw_x_t"]].values
        Xf_m = bd_dm[["t_dec", "nw_x_t"] + req_vars].values
        y_m = bd_dm["log_asmr_early"].values
        pb = np.linalg.lstsq(Xb_m, y_m, rcond=None)[0]
        pf = np.linalg.lstsq(Xf_m, y_m, rcond=None)[0]
        bb_i, bf_i = float(pb[1]), float(pf[1])
        if abs(bb_i) > 1e-5:
            b_tot_pct.append(100.0 * (bb_i - bf_i) / bb_i)
            # Auxiliary regressions for all 5 mediators simultaneously via single lstsq!
            P_aux = np.linalg.lstsq(Xb_m, bd_dm[req_vars].values, rcond=None)[0]  # shape (2, 5)
            for vi, v in enumerate(req_vars):
                b_comp[v].append(100.0 * (float(P_aux[1, vi]) * float(pf[2 + vi])) / bb_i)

    for v in req_vars:
        comps[v]["pct_ci_boot"] = [float(np.percentile(b_comp[v], 2.5)), float(np.percentile(b_comp[v], 97.5))]

    gelbach_global = {
        "n_obs": int(len(sub_all)), "n_countries": int(sub_all["iso3"].nunique()),
        "n_nonwest": len(nw_isos), "n_west": len(w_isos),
        "beta_base_per_decade": bb, "se_base": float(fb.bse["nw_x_t"]), "p_base": float(fb.pvalues["nw_x_t"]),
        "beta_full_per_decade": bf, "se_full": float(ff.bse["nw_x_t"]), "p_full": float(ff.pvalues["nw_x_t"]),
        "total_delta_explained": tot_exp,
        "total_pct_explained": float(100.0 * tot_exp / bb),
        "total_pct_ci_boot": [float(np.percentile(b_tot_pct, 2.5)), float(np.percentile(b_tot_pct, 97.5))],
        "components": comps,
    }

    # Sensitivity: Lag-20 TFR instead of Lag-15 TFR
    pan20 = c50_m.dropna(subset=["tfr_lag20", "ob_lag10", "alc_lag10", "log_gdp", "female_labor", "log_asmr_early"]).copy()
    twfe_early_lag20 = fit_twfe(pan20, "log_asmr_early", ["tfr_lag20", "ob_lag10", "alc_lag10", "log_gdp", "female_labor"])

    print(f"  Gelbach Global Transitioning (N={len(nw_isos)}) vs High-Income Western (N={len(w_isos)}) Early-Onset Trend Gap:")
    print(f"    Base={bb:+.4f} (P={gelbach_global['p_base']:.2e}) -> Full={bf:+.4f} (P={gelbach_global['p_full']:.2e})")
    print(f"    Total Explained = {gelbach_global['total_pct_explained']:.1f}% (95% boot CI: {gelbach_global['total_pct_ci_boot'][0]:.1f}% to {gelbach_global['total_pct_ci_boot'][1]:.1f}%)")
    for v, d in comps.items():
        print(f"      {v:14s}: {d['pct_of_base_gap']:+.1f}% (95% boot CI: {d['pct_ci_boot'][0]:+.1f}% to {d['pct_ci_boot'][1]:+.1f}%)")

    return {
        "twfe_mortality_early_20_49": twfe_early,
        "twfe_mortality_late_50_79": twfe_late,
        "twfe_mortality_ratio_early_to_late": twfe_ratio,
        "twfe_mortality_early_lag20_sens": twfe_early_lag20,
        "twfe_incidence_early_20_49": twfe_inc_early,
        "twfe_incidence_late_50_79": twfe_inc_late,
        "gelbach_transitioning_vs_western_global": gelbach_global,
    }


if __name__ == "__main__":
    mort = pd.read_csv(RES / "who_mortality_panel_77countries.csv.gz")
    ci5 = pd.read_csv(RES / "ci5plus_incidence_panel_41countries.csv.gz")
    pol = pd.read_csv(RES / "screening_policy_table_77countries.csv")
    cov = pd.read_csv(RES / "macro_covariates_1960_2024.csv.gz")

    reg_mort, reg_inc, cm_df, ci_df, dec_df, covid_sum = run_all_apc(mort, ci5, pol)
    macro_res = run_macro_mediation_gelbach(mort, ci5, cov)

    out = {
        "regional_apc_mortality": reg_mort,
        "regional_apc_incidence": reg_inc,
        "post_covid_audit": covid_sum,
        "macro_determinant_mediation": macro_res,
    }
    (RES / "step2_apc_macro_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nDONE -> step2_apc_macro_results.json (v2 Country-FE-Adjusted) saved.")
