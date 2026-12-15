#!/usr/bin/env python3
"""
LEGACY SPECIFICATION, retained so the pre-correction output can be audited.
Primary screening estimates are produced by 08_ije_upgrade.py: country-cluster
bootstrap that recomputes aggregation weights, singleton-cohort sensitivity,
relative-magnitude parallel-trend bounds, and synthetic-control cross-validation
that refits centering and simplex weights inside each pre-period fold.

Step 3 (v2 — Full Three-Tier Staggered Identification + Clean Ridge-ASCM without NaN/Overfit) —
Cluster-Size-Safe Dual Quasi-Experimental Mammography Screening Policy Evaluation:

  Track 3A (Well-Powered Primary Staggered Cohort: N = 30 organized 50–69 screening nations, 1975–2024):
    - Tier 1 (Global Unmatched Pool: 30 adopters vs 41 never-treated nations, N=71; excl. USA/CHE opportunistic)
    - Tier 2 (High-Income EU/OECD Comparable Pool: 30 adopters + 7 non-adopter peers, N=37)
    - Tier 3 (Strictly Staggered Adopters Only: N=30 purely not-yet-treated timing identification + N=21 Homogeneous Western/Pacific sensitivity)
    Across EVERY tier: Callaway & Sant'Anna (2021) ATT(g,t) + Event-Study + Multiplier Bootstrap (B=2,000),
    Wooldridge (2023) Nonlinear Poisson ETWFE with log(PY) offset & country-clustered SE,
    Within-Country Unscreened Adjacent Age Band (C50 40–49) & Age Triple-Difference (DDD),
    Non-Screened Negative-Control Cancers (C56 Ovarian & C25 Pancreatic 50–69) & Site DDD,
    plus 10 Pre-Specified Sensitivities including OECD DF_SCREEN programmatic coverage dose-response!

  Track 3B (Small-Cluster Exploratory Cohort: N = 4 organized 40–49 early-start nations:
            Sweden 1986, Iceland 1987, Republic of Korea 1999, Japan 2000):
    - Exact Ridge-Regularized Augmented Synthetic Control Method (ASCM; Ben-Michael et al. 2021 JASA)
      with properly regularized L1O-CV ridge grid (lambda in [0.5 .. 100.0]) and complete observed year matching
    - Exact In-Space Placebo Permutation Fisher Randomization Inference (p_RI & Post/Pre RMSPE ratio)
    - Webb (2023) 6-Point Wild Cluster Bootstrap (B=4,999) for G_treated = 4 clusters
    - Negative-Control Cancer (C56 Ovarian & C25 Pancreatic 40–49) ASCM Falsification + Japan-2004 sensitivity
"""
import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats, optimize

warnings.filterwarnings("ignore", category=RuntimeWarning)

BASE = Path(__file__).resolve().parents[2]
RES = BASE / "_WORK/03_results"


def callaway_santanna_did(df: pd.DataFrame, y_col: str, g_col: str = "g_year",
                          control_group: str = "not_yet_treated",
                          event_min: int = -10, event_max: int = 20,
                          n_boot: int = 2000, seed: int = 20261211):
    """Exact Callaway & Sant'Anna (2021) Group-Time ATT(g,t) with universal base period g-1 & Rademacher multiplier bootstrap."""
    d = df[["iso3", "Year", g_col, y_col]].dropna().copy()
    d["g"] = d[g_col].fillna(0).astype(int)
    piv = d.pivot_table(index="iso3", columns="Year", values=y_col, aggfunc="first")
    g_map = d.groupby("iso3")["g"].first().reindex(piv.index).values
    years = piv.columns.values
    Y = piv.values
    N, T = Y.shape
    yr_to_col = {int(yr): j for j, yr in enumerate(years)}

    treated_cohorts = sorted(int(g) for g in np.unique(g_map) if g > 0)
    gt_records = []
    psi_list = []

    for g in treated_cohorts:
        if (g - 1) not in yr_to_col:
            continue
        col_base = yr_to_col[g - 1]
        for t in years:
            t = int(t)
            e = t - g
            if e < event_min or e > event_max or e == -1:
                continue
            col_t = yr_to_col[t]
            dy = Y[:, col_t] - Y[:, col_base]
            valid = ~np.isnan(dy)

            is_treat = (g_map == g) & valid
            if control_group == "never_treated":
                is_ctrl = (g_map == 0) & valid
            else:
                t_cut = max(t, g)
                is_ctrl = ((g_map == 0) | (g_map > t_cut)) & valid

            n1 = int(is_treat.sum())
            n0 = int(is_ctrl.sum())
            if n1 == 0 or n0 < 3:
                continue

            m1 = float(np.mean(dy[is_treat]))
            m0 = float(np.mean(dy[is_ctrl]))
            att_gt = m1 - m0

            phi = np.zeros(N, dtype=float)
            phi[is_treat] = (dy[is_treat] - m1) / n1
            phi[is_ctrl] = -(dy[is_ctrl] - m0) / n0

            gt_records.append({"g": g, "t": t, "e": e, "n_treat": n1, "n_ctrl": n0, "att": att_gt})
            psi_list.append(phi)

    gt_df = pd.DataFrame(gt_records)
    Phi = np.column_stack(psi_list)

    rng = np.random.default_rng(seed)
    W_boot = rng.choice([-1.0, 1.0], size=(N, n_boot))

    def agg_cells(mask):
        idx = np.where(mask)[0]
        if len(idx) == 0:
            return None
        wts = gt_df.iloc[idx]["n_treat"].values.astype(float)
        wts = wts / wts.sum()
        est = float(np.dot(wts, gt_df.iloc[idx]["att"].values))
        phi_agg = Phi[:, idx] @ wts
        se_an = float(np.sqrt(np.sum(phi_agg ** 2)))
        boot_draws = phi_agg @ W_boot
        se_boot = float(np.std(boot_draws, ddof=1))
        ci_lo, ci_hi = est - 1.96 * se_boot, est + 1.96 * se_boot
        p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(est / se_boot)))) if se_boot > 0 else 1.0
        return {
            "att_log": est, "se": se_boot, "se_analytic": se_an,
            "ci_log": [ci_lo, ci_hi], "p_value": p_val,
            "pct_change": float(100.0 * (np.exp(est) - 1.0)),
            "pct_ci": [float(100.0 * (np.exp(ci_lo) - 1.0)), float(100.0 * (np.exp(ci_hi) - 1.0))],
            "n_cells": int(len(idx)), "phi": phi_agg,
        }

    event_study = []
    pre_phis, pre_ests, pre_ses = [], [], []
    es_phis, es_ses = [], []

    for e in range(event_min, event_max + 1):
        if e == -1:
            event_study.append({
                "e": -1, "att_log": 0.0, "se": 0.0, "ci_log": [0.0, 0.0],
                "pct_change": 0.0, "pct_ci": [0.0, 0.0], "p_value": 1.0, "n_cohorts": 0,
            })
            continue
        m_e = (gt_df["e"] == e).values
        ag = agg_cells(m_e)
        if ag is None:
            continue
        es_phis.append(ag["phi"])
        es_ses.append(ag["se"])
        if -8 <= e <= -2:
            pre_phis.append(ag["phi"])
            pre_ests.append(ag["att_log"])
            pre_ses.append(ag["se"])
        event_study.append({
            "e": int(e), "att_log": ag["att_log"], "se": ag["se"], "ci_log": ag["ci_log"],
            "pct_change": ag["pct_change"], "pct_ci": ag["pct_ci"], "p_value": ag["p_value"],
            "n_cohorts": int(gt_df.loc[m_e, "g"].nunique()),
        })

    # Simultaneous sup-t critical value across all event lags
    if es_phis:
        Phi_es = np.column_stack(es_phis)
        boot_es = (Phi_es.T @ W_boot) / np.maximum(np.array(es_ses)[:, None], 1e-12)
        crit_unif = float(np.percentile(np.max(np.abs(boot_es), axis=0), 95))
    else:
        crit_unif = 1.96

    for rec in event_study:
        if rec["e"] != -1:
            rec["unif_ci_log"] = [rec["att_log"] - crit_unif * rec["se"], rec["att_log"] + crit_unif * rec["se"]]
            rec["unif_pct_ci"] = [float(100.0 * (np.exp(rec["unif_ci_log"][0]) - 1.0)),
                                  float(100.0 * (np.exp(rec["unif_ci_log"][1]) - 1.0))]
        else:
            rec["unif_ci_log"] = [0.0, 0.0]
            rec["unif_pct_ci"] = [0.0, 0.0]

    # Exact Callaway & Sant'Anna (2021) Sup-t Joint Pre-Trend Test across e in [-8, -2] (immune to rank-deficient V_pre!)
    pre_test = {"n_pre_lags": len(pre_ests), "sup_t_obs": None, "p_sup_t": None, "mean_pre_pct": None, "p_mean_pre": None}
    if len(pre_ests) >= 2:
        Phi_pre = np.column_stack(pre_phis)
        se_pre = np.maximum(np.array(pre_ses), 1e-12)
        sup_t_obs = float(np.max(np.abs(np.array(pre_ests) / se_pre)))
        boot_pre_t = np.max(np.abs((Phi_pre.T @ W_boot) / se_pre[:, None]), axis=0)
        p_sup_t = float((1 + np.sum(boot_pre_t >= sup_t_obs)) / (n_boot + 1))
        ag_pre = agg_cells(((gt_df["e"] >= -8) & (gt_df["e"] <= -2)).values)
        pre_test = {
            "n_pre_lags": len(pre_ests),
            "sup_t_obs": sup_t_obs,
            "p_sup_t": p_sup_t,
            "mean_pre_pct": ag_pre["pct_change"] if ag_pre else 0.0,
            "mean_pre_ci": ag_pre["pct_ci"] if ag_pre else [0.0, 0.0],
            "p_mean_pre": ag_pre["p_value"] if ag_pre else 1.0,
        }

    windows = {}
    for wname, cond in [
        ("pre_m8_m2", ((gt_df["e"] >= -8) & (gt_df["e"] <= -2)).values),
        ("post_all", (gt_df["e"] >= 0).values),
        ("post_ramp_0_4", ((gt_df["e"] >= 0) & (gt_df["e"] <= 4)).values),
        ("post_mature_5_14", ((gt_df["e"] >= 5) & (gt_df["e"] <= 14)).values),
        ("post_mature_5_20", (gt_df["e"] >= 5).values),
        ("post_long_10_20", (gt_df["e"] >= 10).values),
    ]:
        ag = agg_cells(cond)
        if ag:
            ag.pop("phi", None)
            windows[wname] = ag

    return {
        "n_countries": int(N),
        "n_treated_countries": int(np.sum(g_map > 0)),
        "n_never_treated_countries": int(np.sum(g_map == 0)),
        "n_cohorts": len(treated_cohorts),
        "control_group": control_group,
        "uniform_crit_95": crit_unif,
        "pre_trend_test": pre_test,
        "windows": windows,
        "event_study": event_study,
    }


def wooldridge_poisson_etwfe(df: pd.DataFrame, deaths_col: str, pop_col: str, g_col: str = "g_year"):
    """Exact Wooldridge (2023) Nonlinear Poisson ETWFE with log(PY) offset and country-clustered sandwich SE."""
    d = df[["iso3", "Year", g_col, deaths_col, pop_col]].dropna().copy()
    d = d[d[pop_col] > 0].copy()
    d["g"] = d[g_col].fillna(0).astype(int)
    d["e"] = np.where(d["g"] > 0, d["Year"] - d["g"], -999)

    def e_bin(e_val):
        if e_val < 0:
            return None
        elif e_val <= 4:
            return "w0_4"
        elif e_val <= 9:
            return "w5_9"
        elif e_val <= 14:
            return "w10_14"
        elif e_val <= 20:
            return "w15_20"
        else:
            return "w21p"

    d["ebin"] = [e_bin(ev) if gv > 0 else None for gv, ev in zip(d["g"], d["e"])]
    d["ge_cell"] = np.where(d["ebin"].notna(), d["g"].astype(str) + "_" + d["ebin"].astype(str), "")
    cell_names = sorted(c for c in d["ge_cell"].unique() if c != "")

    fe_c = pd.get_dummies(d["iso3"], prefix="c", drop_first=True, dtype=float)
    fe_t = pd.get_dummies(d["Year"], prefix="y", drop_first=True, dtype=float)
    cell_mat = pd.DataFrame({f"tau_{cn}": (d["ge_cell"] == cn).astype(float) for cn in cell_names}, index=d.index)

    X = sm.add_constant(pd.concat([fe_c, fe_t, cell_mat], axis=1))
    fit = sm.GLM(d[deaths_col].values.astype(float), X, family=sm.families.Poisson(),
                 offset=np.log(d[pop_col].values.astype(float))).fit(
        cov_type="cluster", cov_kwds={"groups": d["iso3"].values}, maxiter=200
    )

    tau_cols = [f"tau_{cn}" for cn in cell_names]
    params = fit.params[tau_cols]
    cov_tau = fit.cov_params().loc[tau_cols, tau_cols].values

    def agg_window(allowed_bins):
        sub_mask = d["ebin"].isin(allowed_bins)
        counts = d.loc[sub_mask, "ge_cell"].value_counts()
        wts = np.array([counts.get(cn, 0.0) for cn in cell_names], dtype=float)
        if wts.sum() == 0:
            return None
        wts = wts / wts.sum()
        est = float(np.dot(wts, params.values))
        se = float(np.sqrt(max(0.0, wts @ cov_tau @ wts)))
        ci_lo, ci_hi = est - 1.96 * se, est + 1.96 * se
        p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(est / se)))) if se > 0 else 1.0
        return {
            "att_log": est, "se": se, "ci_log": [ci_lo, ci_hi], "p_value": p_val,
            "irr": float(np.exp(est)), "irr_ci": [float(np.exp(ci_lo)), float(np.exp(ci_hi))],
            "pct_change": float(100.0 * (np.exp(est) - 1.0)),
            "pct_ci": [float(100.0 * (np.exp(ci_lo) - 1.0)), float(100.0 * (np.exp(ci_hi) - 1.0))],
            "n_treated_cy": int(sub_mask.sum()),
        }

    return {
        "n_obs": int(len(d)), "n_countries": int(d["iso3"].nunique()), "n_ge_cells": len(cell_names),
        "post_all": agg_window({"w0_4", "w5_9", "w10_14", "w15_20", "w21p"}),
        "post_ramp_0_4": agg_window({"w0_4"}),
        "post_mature_5_14": agg_window({"w5_9", "w10_14"}),
        "post_mature_5_20": agg_window({"w5_9", "w10_14", "w15_20"}),
        "post_long_10_20": agg_window({"w10_14", "w15_20"}),
    }


def fit_ridge_ascm_unit(Y_treat: np.ndarray, Y_donors: np.ndarray, t_pre_mask: np.ndarray,
                        t_post_mask: np.ndarray, lambdas=(0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0)):
    """
    Exact Intercept-Shifted Ridge-Regularized Augmented Synthetic Control Method
    (Ben-Michael, Feller & Rothstein 2021, JASA) with 1-SE L1O-CV ridge selection preventing pre-fit interpolation!
    """
    X1 = Y_treat[t_pre_mask]
    X0 = Y_donors[:, t_pre_mask]
    J, T0 = X0.shape

    m1 = float(np.mean(X1))
    m0 = np.mean(X0, axis=1)
    X1_c = X1 - m1
    X0_c = X0 - m0[:, None]

    # Step 1: Demeaned Simplex SCM weights (Ferman & Pinto 2021 / Ben-Michael et al. 2021)
    def obj(w):
        r = X1_c - X0_c.T @ w
        return float(np.dot(r, r))

    def grad(w):
        r = X1_c - X0_c.T @ w
        return -2.0 * (X0_c @ r)

    res_scm = optimize.minimize(
        obj, np.ones(J) / J, jac=grad, method="SLSQP",
        bounds=[(0.0, 1.0)] * J, constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        options={"maxiter": 500, "ftol": 1e-10},
    )
    w_scm = np.maximum(res_scm.x, 0.0)
    w_scm = w_scm / np.sum(w_scm)

    def get_aug_weights(lam, X1_sub, X0_sub, w_base):
        resid = X1_sub - X0_sub.T @ w_base
        G = X0_sub.T @ X0_sub
        sc = max(float(np.trace(G)) / max(1, G.shape[0]), 1e-6)
        inv_term = np.linalg.solve(G + (lam * sc) * np.eye(G.shape[0]), resid)
        return w_base + X0_sub @ inv_term

    # Step 2: L1O-CV with 1-SE rule (select largest lambda within 1 SE of minimum CV MSE for optimal regularization!)
    cv_means, cv_ses = [], []
    for lam in lambdas:
        sq_errs = []
        for k in range(T0):
            keep = np.arange(T0) != k
            w_k = get_aug_weights(lam, X1_c[keep], X0_c[:, keep], w_scm)
            pred_k = m1 + float(X0_c[:, k] @ w_k)
            sq_errs.append((X1[k] - pred_k) ** 2)
        cv_means.append(float(np.mean(sq_errs)))
        cv_ses.append(float(np.std(sq_errs, ddof=1) / np.sqrt(T0)))

    min_idx = int(np.argmin(cv_means))
    thresh = cv_means[min_idx] + cv_ses[min_idx]
    # Pick largest lambda whose CV MSE <= min_mse + 1*SE (classic 1-SE ridge regularization)
    best_lam = lambdas[min_idx]
    for lam, mse in zip(lambdas, cv_means):
        if mse <= thresh and lam >= best_lam:
            best_lam = lam

    w_aug = get_aug_weights(best_lam, X1_c, X0_c, w_scm)
    Y_synth = m1 + (Y_donors - m0[:, None]).T @ w_aug
    gaps = Y_treat - Y_synth

    pre_rmspe = float(np.sqrt(np.mean(gaps[t_pre_mask] ** 2)))
    post_rmspe = float(np.sqrt(np.mean(gaps[t_post_mask] ** 2)))
    return {
        "lambda_cv": float(best_lam),
        "w_scm": w_scm, "w_aug": w_aug, "Y_synth": Y_synth, "gaps": gaps,
        "pre_rmspe": pre_rmspe, "post_rmspe": post_rmspe,
        "rmspe_ratio": float(post_rmspe / max(pre_rmspe, 1e-6)),
    }


def run_track_3a(mort: pd.DataFrame, pol: pd.DataFrame, cov: pd.DataFrame):
    print("=" * 72)
    print("[TRACK 3A] Three-Tier Staggered DiD & Poisson ETWFE: 50–69 Organized Screening (N=30 adopters)")
    print("=" * 72)
    m = mort.merge(pol[["iso3", "screening_regime", "screening_start_year", "screening_start_year_alt", "oecd_prog_max_pct"]], on="iso3", how="left")

    prim_71 = pol[pol["screening_regime"].isin(["organized_50_69", "no_organized_program"])]["iso3"].tolist()
    eu_oecd_37 = pol[(pol["screening_regime"] == "organized_50_69") |
                     (pol["iso3"].isin(["GRC", "SVK", "BGR", "ROU", "SRB", "HKG", "URY"]))]["iso3"].tolist()
    adopters_30 = pol[pol["screening_regime"] == "organized_50_69"]["iso3"].tolist()
    west_21 = pol[(pol["screening_regime"] == "organized_50_69") &
                  (pol["region"].isin(["Western & Northern Europe", "North America & Oceania"]) | pol["iso3"].isin(["ISR", "SGP"]))]["iso3"].tolist()

    def prep(site_code, age_band, isos, g_col="screening_start_year", yr_max=2024, who_only=False):
        sub = m[(m["site"] == site_code) & (m["iso3"].isin(isos)) & (m["Year"] <= yr_max)].copy()
        if who_only:
            sub = sub[sub["pop_source"] == "WHO"].copy()
        sub["g_year"] = np.where(sub["screening_regime"] == "organized_50_69", sub[g_col], 0)
        sub["log_asmr"] = np.log(np.maximum(sub[f"asmr_{age_band}"], 0.1))
        return sub

    def run_tier(tier_name, isos, ev_max=20):
        print(f"\n--- {tier_name} (N={len(isos)} countries) ---")
        d50 = prep("C50", "50_69", isos)
        d40 = prep("C50", "40_49", isos)
        d56 = prep("C56", "50_69", isos)
        d25 = prep("C25", "50_69", isos)
        d70 = prep("C50", "70_79", isos)

        ddd_age = d50[["iso3", "Year", "g_year", "log_asmr"]].rename(columns={"log_asmr": "a"}).merge(
            d40[["iso3", "Year", "log_asmr"]].rename(columns={"log_asmr": "b"}), on=["iso3", "Year"])
        ddd_age["ddd"] = ddd_age["a"] - ddd_age["b"]

        ddd_c56 = d50[["iso3", "Year", "g_year", "log_asmr"]].rename(columns={"log_asmr": "a"}).merge(
            d56[["iso3", "Year", "log_asmr"]].rename(columns={"log_asmr": "b"}), on=["iso3", "Year"])
        ddd_c56["ddd"] = ddd_c56["a"] - ddd_c56["b"]

        ddd_c25 = d50[["iso3", "Year", "g_year", "log_asmr"]].rename(columns={"log_asmr": "a"}).merge(
            d25[["iso3", "Year", "log_asmr"]].rename(columns={"log_asmr": "b"}), on=["iso3", "Year"])
        ddd_c25["ddd"] = ddd_c25["a"] - ddd_c25["b"]

        res = {
            "cs_c50_50_69": callaway_santanna_did(d50, "log_asmr", event_max=ev_max),
            "etwfe_c50_50_69": wooldridge_poisson_etwfe(d50, "deaths_50_69", "pop_50_69"),
            "cs_c50_40_49": callaway_santanna_did(d40, "log_asmr", event_max=ev_max),
            "etwfe_c50_40_49": wooldridge_poisson_etwfe(d40, "deaths_40_49", "pop_40_49"),
            "cs_ddd_age": callaway_santanna_did(ddd_age, "ddd", event_max=ev_max),
            "cs_c56_50_69": callaway_santanna_did(d56, "log_asmr", event_max=ev_max),
            "etwfe_c56_50_69": wooldridge_poisson_etwfe(d56, "deaths_50_69", "pop_50_69"),
            "cs_ddd_c56": callaway_santanna_did(ddd_c56, "ddd", event_max=ev_max),
            "cs_c25_50_69": callaway_santanna_did(d25, "log_asmr", event_max=ev_max),
            "etwfe_c25_50_69": wooldridge_poisson_etwfe(d25, "deaths_50_69", "pop_50_69"),
            "cs_ddd_c25": callaway_santanna_did(ddd_c25, "ddd", event_max=ev_max),
            "cs_c50_70_79": callaway_santanna_did(d70, "log_asmr", event_max=ev_max),
        }
        w_key = "post_mature_5_14" if ev_max <= 15 else "post_mature_5_20"
        for k_lbl, k_cs, k_et in [
            ("C50 50-69 (Screened)", "cs_c50_50_69", "etwfe_c50_50_69"),
            ("C50 40-49 (Unscreened)", "cs_c50_40_49", "etwfe_c50_40_49"),
            ("DDD Age (50-69 vs 40-49)", "cs_ddd_age", None),
            ("C56 Ovarian (Placebo)", "cs_c56_50_69", "etwfe_c56_50_69"),
            ("DDD Site (C50 vs C56)", "cs_ddd_c56", None),
            ("C25 Pancreas (Placebo)", "cs_c25_50_69", "etwfe_c25_50_69"),
            ("DDD Site (C50 vs C25)", "cs_ddd_c25", None),
            ("C50 70-79 (Carry-over)", "cs_c50_70_79", None),
        ]:
            cs = res[k_cs]
            pt = cs["pre_trend_test"]
            wr = cs["windows"]["post_ramp_0_4"]
            wm = cs["windows"][w_key]
            msg = (f"  {k_lbl:26s}: PreMean={pt['mean_pre_pct']:+.1f}% (P={pt['p_mean_pre']:.3f}, sup-t P={pt['p_sup_t']:.3f}) | "
                   f"Ramp(0-4)={wr['pct_change']:+.1f}% | Mature={wm['pct_change']:+.1f}% ({wm['pct_ci'][0]:+.1f},{wm['pct_ci'][1]:+.1f}, P={wm['p_value']:.4f})")
            if k_et:
                et = res[k_et][w_key]
                msg += f" | ETWFE={et['pct_change']:+.1f}% (IRR={et['irr']:.3f}, P={et['p_value']:.4f})"
            print(msg)
        return res

    tier1 = run_tier("TIER 1: Global Unmatched Pool (30 adopters vs 41 never-treated)", prim_71, ev_max=20)
    tier2 = run_tier("TIER 2: High-Income EU/OECD Comparable Pool (30 adopters + 7 peers)", eu_oecd_37, ev_max=15)
    tier3 = run_tier("TIER 3: Strictly Staggered Adopters Only (30 adopters, not-yet-treated)", adopters_30, ev_max=15)
    tier3_west = run_tier("TIER 3b: Homogeneous Western/Pacific Staggered Adopters Only (N=21)", west_21, ev_max=15)

    # Comprehensive Sensitivity Battery (anchored on BOTH Tier 1 Global and Tier 3 Staggered Adopters!)
    print("\n--- Track 3A Sensitivity Battery ---")
    sens = {}
    d50_71 = prep("C50", "50_69", prim_71)
    d50_30 = prep("C50", "50_69", adopters_30)

    sens["S1_tier1_never_treated_only"] = callaway_santanna_did(d50_71, "log_asmr", control_group="never_treated")["windows"]
    s3_isos = pol[pol["screening_regime"].isin(["organized_50_69", "no_organized_program", "high_opportunistic_excluded"])]["iso3"].tolist()
    sens["S2_tier1_incl_USA_CHE"] = callaway_santanna_did(prep("C50", "50_69", s3_isos), "log_asmr")["windows"]

    # Strict age-50-only (excl CZE/HUN/AUT which started at 45!) in BOTH Tier 1 and Tier 3!
    adop_27 = [i for i in adopters_30 if i not in {"CZE", "HUN", "AUT"}]
    d50_27 = prep("C50", "50_69", adop_27)
    d40_27 = prep("C50", "40_49", adop_27)
    ddd_27 = d50_27[["iso3", "Year", "g_year", "log_asmr"]].rename(columns={"log_asmr": "a"}).merge(
        d40_27[["iso3", "Year", "log_asmr"]].rename(columns={"log_asmr": "b"}), on=["iso3", "Year"])
    ddd_27["ddd"] = ddd_27["a"] - ddd_27["b"]
    sens["S3a_tier3_strict_age50_c50_5069"] = callaway_santanna_did(d50_27, "log_asmr", event_max=15)["windows"]
    sens["S3b_tier3_strict_age50_ddd_age"] = callaway_santanna_did(ddd_27, "ddd", event_max=15)["windows"]

    # Alternative nationwide completion rollout years in Tier 1 & Tier 3
    sens["S4a_tier1_alt_rollout_years"] = callaway_santanna_did(prep("C50", "50_69", prim_71, g_col="screening_start_year_alt"), "log_asmr")["windows"]
    sens["S4b_tier3_alt_rollout_years"] = callaway_santanna_did(prep("C50", "50_69", adopters_30, g_col="screening_start_year_alt"), "log_asmr", event_max=15)["windows"]

    # Pre-COVID (1975-2019) in Tier 1 & Tier 3
    sens["S5a_tier1_pre_covid_2019"] = callaway_santanna_did(prep("C50", "50_69", prim_71, yr_max=2019), "log_asmr")["windows"]
    sens["S5b_tier3_pre_covid_2019"] = callaway_santanna_did(prep("C50", "50_69", adopters_30, yr_max=2019), "log_asmr", event_max=15)["windows"]

    # Native WHO mort_pop.zip only in Tier 1 & Tier 3
    sens["S6a_tier1_native_WHO_pop_only"] = callaway_santanna_did(prep("C50", "50_69", prim_71, who_only=True), "log_asmr")["windows"]
    sens["S6b_tier3_native_WHO_pop_only"] = callaway_santanna_did(prep("C50", "50_69", adopters_30, who_only=True), "log_asmr", event_max=15)["windows"]

    # Absolute rate difference (per 100,000 women 50-69)
    cs_rd_t1 = callaway_santanna_did(d50_71, "asmr_50_69")
    cs_rd_t3 = callaway_santanna_did(d50_30, "asmr_50_69", event_max=15)
    sens["S7a_tier1_rate_diff_per_100k"] = {k: {"rd": v["att_log"], "ci": v["ci_log"], "p": v["p_value"]} for k, v in cs_rd_t1["windows"].items()}
    sens["S7b_tier3_rate_diff_per_100k"] = {k: {"rd": v["att_log"], "ci": v["ci_log"], "p": v["p_value"]} for k, v in cs_rd_t3["windows"].items()}

    # Macro-covariate adjusted TWFE (TFR_lag15, ob_lag10, log_gdp)
    cov_s = cov.sort_values(["iso3", "Year"]).copy()
    cov_s["tfr_lag15"] = cov_s.groupby("iso3")["tfr"].shift(15)
    cov_s["ob_lag10"] = cov_s.groupby("iso3")["female_obesity_pct"].shift(10)
    cov_s["log_gdp"] = np.log(np.maximum(cov_s["gdp_ppp"], 100.0))
    for lbl_s, df_base in [("S8a_tier1_macro_adjusted", d50_71), ("S8b_tier3_macro_adjusted", d50_30)]:
        ds = df_base.merge(cov_s[["iso3", "Year", "tfr_lag15", "ob_lag10", "log_gdp"]], on=["iso3", "Year"], how="left").dropna(subset=["tfr_lag15", "ob_lag10", "log_gdp"]).copy()
        ds["post_ramp"] = ((ds["g_year"] > 0) & (ds["Year"] >= ds["g_year"]) & (ds["Year"] <= ds["g_year"] + 4)).astype(float)
        ds["post_mat5"] = ((ds["g_year"] > 0) & (ds["Year"] >= ds["g_year"] + 5)).astype(float)
        X = sm.add_constant(pd.concat([ds[["post_ramp", "post_mat5", "tfr_lag15", "ob_lag10", "log_gdp"]],
                                       pd.get_dummies(ds["iso3"], drop_first=True, dtype=float),
                                       pd.get_dummies(ds["Year"], drop_first=True, dtype=float)], axis=1))
        f = sm.OLS(ds["log_asmr"], X).fit(cov_type="cluster", cov_kwds={"groups": ds["iso3"]})
        b, se, p = float(f.params["post_mat5"]), float(f.bse["post_mat5"]), float(f.pvalues["post_mat5"])
        sens[lbl_s] = {
            "n_obs": int(len(ds)), "n_countries": int(ds["iso3"].nunique()),
            "pct_change": float(100 * (np.exp(b) - 1)),
            "pct_ci": [float(100 * (np.exp(b - 1.96 * se) - 1)), float(100 * (np.exp(b + 1.96 * se) - 1))],
            "p_value": p,
        }

    # S9: OECD DF_SCREEN Programmatic Coverage Validation (organized vs non-organized separation + continuous within-country test)
    cov_oecd = cov.sort_values(["iso3", "Year"]).copy()
    cov_oecd["oecd_cov_lag5"] = cov_oecd.groupby("iso3")["oecd_mammo_prog_pct"].shift(5)
    dose_res = {}
    for s_lbl, s_code, b_name in [("C50_50_69", "C50", "50_69"), ("C50_40_49", "C50", "40_49"), ("C56_50_69", "C56", "50_69"), ("C25_50_69", "C25", "50_69")]:
        ds = m[(m["site"] == s_code)].merge(cov_oecd[["iso3", "Year", "oecd_cov_lag5"]], on=["iso3", "Year"], how="inner").dropna(subset=["oecd_cov_lag5"]).copy()
        ds["log_y"] = np.log(np.maximum(ds[f"asmr_{b_name}"], 0.1))
        ds["cov10"] = ds["oecd_cov_lag5"] / 10.0
        Xd = sm.add_constant(pd.concat([ds[["cov10"]], pd.get_dummies(ds["iso3"], drop_first=True, dtype=float), pd.get_dummies(ds["Year"], drop_first=True, dtype=float)], axis=1))
        fd = sm.OLS(ds["log_y"], Xd).fit(cov_type="cluster", cov_kwds={"groups": ds["iso3"]})
        bd, sed, pdv = float(fd.params["cov10"]), float(fd.bse["cov10"]), float(fd.pvalues["cov10"])
        dose_res[s_lbl] = {
            "n_obs": int(len(ds)), "n_countries": int(ds["iso3"].nunique()),
            "pct_per_10pp_lag5": float(100 * (np.exp(bd) - 1)),
            "ci": [float(100 * (np.exp(bd - 1.96 * sed) - 1)), float(100 * (np.exp(bd + 1.96 * sed) - 1))],
            "p_value": pdv,
        }
    sens["S9_oecd_programmatic_coverage_twfe"] = dose_res

    for k in ["S3a_tier3_strict_age50_c50_5069", "S3b_tier3_strict_age50_ddd_age", "S4b_tier3_alt_rollout_years", "S5b_tier3_pre_covid_2019", "S6b_tier3_native_WHO_pop_only"]:
        w = sens[k]["post_mature_5_14"]
        print(f"  {k:34s}: Mature(5-14y)={w['pct_change']:+.1f}% ({w['pct_ci'][0]:+.1f},{w['pct_ci'][1]:+.1f}, P={w['p_value']:.4f})")
    print(f"  S7b Tier 3 Absolute RD (5-14y)   : {sens['S7b_tier3_rate_diff_per_100k']['post_mature_5_14']['rd']:+.2f}/100k (P={sens['S7b_tier3_rate_diff_per_100k']['post_mature_5_14']['p']:.4f})")
    print(f"  S8b Tier 3 Macro-Adjusted (5+y)  : {sens['S8b_tier3_macro_adjusted']['pct_change']:+.1f}% (P={sens['S8b_tier3_macro_adjusted']['p_value']:.4f})")

    return {
        "tier1_global_71": tier1,
        "tier2_hi_eu_oecd_37": tier2,
        "tier3_staggered_adopters_30": tier3,
        "tier3b_western_pacific_21": tier3_west,
        "sensitivities": sens,
    }


def run_track_3b(mort: pd.DataFrame, pol: pd.DataFrame):
    print("\n" + "=" * 72)
    print("[TRACK 3B] Small-Cluster Exploratory Ridge-ASCM (1-SE CV) + Fisher RI + Webb Wild Bootstrap")
    print("           40–49 Early-Start Organized Screening (N=4: SWE 1986, ISL 1987, KOR 1999, JPN 2000)")
    print("=" * 72)

    early_specs = [
        ("SWE", "Sweden", 1986, 1975, 2006),
        ("ISL", "Iceland", 1987, 1975, 2007),
        ("KOR", "Republic of Korea", 1999, 1985, 2019),
        ("JPN", "Japan", 2000, 1985, 2020),
    ]
    exclude_donors = {"SWE", "ISL", "KOR", "JPN", "USA", "CHE", "CZE", "HUN", "AUT"}
    cand_donors = sorted(i for i in pol["iso3"].unique() if i not in exclude_donors)

    def run_ascm_site(site_code: str, age_band: str = "40_49", specs=early_specs):
        sub = mort[mort["site"] == site_code].copy()
        sub["log_y"] = np.log(np.maximum(sub[f"asmr_{age_band}"], 0.1))
        piv = sub.pivot_table(index="iso3", columns="Year", values="log_y", aggfunc="first")

        unit_results = {}
        aligned_gaps = []
        placebo_pooled_draws = []

        for iso, cname, g_yr, y_start, y_end in specs:
            # Strictly keep years where treated unit `iso` is non-null (fixes KOR missing 1995-1996 cleanly!)
            yrs_win = [y for y in range(y_start, y_end + 1) if (y in piv.columns and pd.notna(piv.loc[iso, y]))]
            y_t = piv.loc[iso, yrs_win].values.astype(float)
            valid_donors = []
            for d_iso in cand_donors:
                if d_iso in piv.index:
                    vals = piv.loc[d_iso, yrs_win].values.astype(float)
                    if not np.any(np.isnan(vals)):
                        valid_donors.append(d_iso)
            Y_don = piv.loc[valid_donors, yrs_win].values.astype(float)
            yrs_arr = np.array(yrs_win)
            pre_mask = yrs_arr < g_yr
            post_mask = yrs_arr >= g_yr
            mat_mask = (yrs_arr >= g_yr + 5) & (yrs_arr <= g_yr + 20)

            fit = fit_ridge_ascm_unit(y_t, Y_don, pre_mask, post_mask)
            post_all_att = float(np.mean(fit["gaps"][post_mask]))
            post_mat5_att = float(np.mean(fit["gaps"][mat_mask])) if mat_mask.any() else post_all_att

            # In-space placebo permutation Fisher Randomization Inference across ALL J donors
            plac_ratios, plac_all, plac_mat5 = [], [], []
            for j in range(len(valid_donors)):
                y_p = Y_don[j, :]
                others = np.delete(Y_don, j, axis=0)
                fp = fit_ridge_ascm_unit(y_p, others, pre_mask, post_mask)
                plac_ratios.append(fp["rmspe_ratio"])
                plac_all.append(float(np.mean(fp["gaps"][post_mask])))
                plac_mat5.append(float(np.mean(fp["gaps"][mat_mask])) if mat_mask.any() else float(np.mean(fp["gaps"][post_mask])))

            plac_ratios = np.array(plac_ratios)
            plac_all = np.array(plac_all)
            plac_mat5 = np.array(plac_mat5)

            p_ri_ratio = float((1 + np.sum(plac_ratios >= fit["rmspe_ratio"])) / (len(plac_ratios) + 1))
            p_ri_all = float((1 + np.sum(np.abs(plac_all) >= abs(post_all_att))) / (len(plac_all) + 1))
            p_ri_mat5 = float((1 + np.sum(np.abs(plac_mat5) >= abs(post_mat5_att))) / (len(plac_mat5) + 1))

            top_idx = np.argsort(-np.abs(fit["w_aug"]))[:5]
            top_donors = [{"iso3": valid_donors[k], "w_aug": round(float(fit["w_aug"][k]), 3), "w_scm": round(float(fit["w_scm"][k]), 3)} for k in top_idx]

            traj = []
            for idx_y, yr in enumerate(yrs_arr):
                traj.append({
                    "year": int(yr), "e": int(yr - g_yr),
                    "obs_log": float(y_t[idx_y]), "synth_log": float(fit["Y_synth"][idx_y]),
                    "obs_asmr": float(np.exp(y_t[idx_y])), "synth_asmr": float(np.exp(fit["Y_synth"][idx_y])),
                    "gap_log": float(fit["gaps"][idx_y]),
                    "gap_pct": float(100.0 * (np.exp(fit["gaps"][idx_y]) - 1.0)),
                })

            unit_results[iso] = {
                "country_name": cname, "g_year": g_yr, "n_obs_years": len(yrs_win),
                "n_pre_years": int(pre_mask.sum()), "n_post_years": int(post_mask.sum()),
                "n_donors": len(valid_donors), "lambda_cv": fit["lambda_cv"],
                "pre_rmspe": fit["pre_rmspe"], "post_rmspe": fit["post_rmspe"], "rmspe_ratio": fit["rmspe_ratio"],
                "post_all_att_log": post_all_att, "post_all_pct": float(100.0 * (np.exp(post_all_att) - 1.0)),
                "post_mature_5_20_att_log": post_mat5_att, "post_mature_5_20_pct": float(100.0 * (np.exp(post_mat5_att) - 1.0)),
                "p_ri_rmspe_ratio": p_ri_ratio, "p_ri_att_all": p_ri_all, "p_ri_att_mature5": p_ri_mat5,
                "top_donors": top_donors, "trajectory": traj,
                "placebo_mature5_pct_quantiles": [float(100 * (np.exp(np.percentile(plac_mat5, q)) - 1)) for q in (5, 25, 50, 75, 95)],
            }
            aligned_gaps.append({r["e"]: r["gap_log"] for r in traj})
            placebo_pooled_draws.append((plac_all, plac_mat5))

        rng = np.random.default_rng(20261211)
        n_perm = 10000
        isos_list = [s[0] for s in specs]
        pooled_all = float(np.mean([unit_results[i]["post_all_att_log"] for i in isos_list]))
        pooled_mat5 = float(np.mean([unit_results[i]["post_mature_5_20_att_log"] for i in isos_list]))
        perm_all = np.mean([rng.choice(placebo_pooled_draws[k][0], size=n_perm, replace=True) for k in range(len(specs))], axis=0)
        perm_mat5 = np.mean([rng.choice(placebo_pooled_draws[k][1], size=n_perm, replace=True) for k in range(len(specs))], axis=0)
        p_ri_pool_all = float((1 + np.sum(np.abs(perm_all) >= abs(pooled_all))) / (n_perm + 1))
        p_ri_pool_mat5 = float((1 + np.sum(np.abs(perm_mat5) >= abs(pooled_mat5))) / (n_perm + 1))

        # Leave-out-Iceland (3 large early-start nations: SWE, KOR, JPN)
        l3_idx = [k for k, s in enumerate(specs) if s[0] != "ISL"]
        pool3_mat5 = float(np.mean([unit_results[specs[k][0]]["post_mature_5_20_att_log"] for k in l3_idx]))
        perm3_mat5 = np.mean([rng.choice(placebo_pooled_draws[k][1], size=n_perm, replace=True) for k in l3_idx], axis=0)
        p_ri_pool3 = float((1 + np.sum(np.abs(perm3_mat5) >= abs(pool3_mat5))) / (n_perm + 1))

        pooled_curve = []
        for e in range(-10, 21):
            vals = [g[e] for g in aligned_gaps if e in g]
            if len(vals) >= 3:
                m_g = float(np.mean(vals))
                pooled_curve.append({"e": e, "n_units": len(vals), "mean_gap_log": m_g, "mean_gap_pct": float(100.0 * (np.exp(m_g) - 1.0))})

        nordic_m5 = float(np.mean([unit_results["SWE"]["post_mature_5_20_att_log"], unit_results["ISL"]["post_mature_5_20_att_log"]]))
        ea_m5 = float(np.mean([unit_results["KOR"]["post_mature_5_20_att_log"], unit_results["JPN"]["post_mature_5_20_att_log"]]))

        return {
            "units": unit_results,
            "pooled_4nations": {
                "post_all_att_log": pooled_all, "post_all_pct": float(100.0 * (np.exp(pooled_all) - 1.0)), "p_ri_all": p_ri_pool_all,
                "post_mature_5_20_att_log": pooled_mat5, "post_mature_5_20_pct": float(100.0 * (np.exp(pooled_mat5) - 1.0)), "p_ri_mature5": p_ri_pool_mat5,
                "excl_iceland_3nations_mature5_pct": float(100.0 * (np.exp(pool3_mat5) - 1.0)), "p_ri_excl_iceland": p_ri_pool3,
                "nordic_mature5_pct": float(100.0 * (np.exp(nordic_m5) - 1.0)),
                "east_asia_mature5_pct": float(100.0 * (np.exp(ea_m5) - 1.0)),
                "event_curve": pooled_curve,
            },
        }

    ascm_c50 = run_ascm_site("C50", "40_49")
    ascm_c56 = run_ascm_site("C56", "40_49")
    ascm_c25 = run_ascm_site("C25", "40_49")

    # Sensitivity: Japan 2004 MHLW formal guideline expansion + Korea 2002 NCSP expansion
    alt_specs = [
        ("SWE", "Sweden", 1986, 1975, 2006),
        ("ISL", "Iceland", 1987, 1975, 2007),
        ("KOR", "Republic of Korea", 2002, 1985, 2022),
        ("JPN", "Japan", 2004, 1985, 2023),
    ]
    ascm_c50_alt = run_ascm_site("C50", "40_49", specs=alt_specs)

    # Webb (2023) 6-Point Wild Cluster Bootstrap (B=4,999) on C50 40-49 (4 treated vs unscreened control nations)
    c50_w = mort[(mort["site"] == "C50") & (mort["iso3"].isin(["SWE", "ISL", "KOR", "JPN"] + cand_donors))].copy()
    g_early_map = {"SWE": 1986, "ISL": 1987, "KOR": 1999, "JPN": 2000}
    c50_w["g_early"] = c50_w["iso3"].map(g_early_map).fillna(0).astype(int)
    c50_w["log_y"] = np.log(np.maximum(c50_w["asmr_40_49"], 0.1))
    c50_w["post_mat5"] = ((c50_w["g_early"] > 0) & (c50_w["Year"] >= c50_w["g_early"] + 5)).astype(float)
    c50_w["post_ramp"] = ((c50_w["g_early"] > 0) & (c50_w["Year"] >= c50_w["g_early"]) & (c50_w["Year"] <= c50_w["g_early"] + 4)).astype(float)

    fe_c = pd.get_dummies(c50_w["iso3"], drop_first=True, dtype=float)
    fe_y = pd.get_dummies(c50_w["Year"], drop_first=True, dtype=float)
    X_unr = sm.add_constant(pd.concat([c50_w[["post_mat5", "post_ramp"]], fe_c, fe_y], axis=1))
    X_res = sm.add_constant(pd.concat([c50_w[["post_ramp"]], fe_c, fe_y], axis=1))

    fit_unr = sm.OLS(c50_w["log_y"], X_unr).fit(cov_type="cluster", cov_kwds={"groups": c50_w["iso3"]})
    fit_res = sm.OLS(c50_w["log_y"], X_res).fit()
    b_obs, se_cr = float(fit_unr.params["post_mat5"]), float(fit_unr.bse["post_mat5"])
    t_obs = float(b_obs / se_cr)

    webb_vals = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])
    clusters = c50_w["iso3"].values
    uniq_c = np.unique(clusters)
    G_tot = len(uniq_c)
    c_idx = np.array([{c: i for i, c in enumerate(uniq_c)}[c] for c in clusters])
    Q_r, _ = np.linalg.qr(X_res.values)
    x_tr = c50_w["post_mat5"].values
    x_tr_tilde = x_tr - Q_r @ (Q_r.T @ x_tr)
    denom = float(np.dot(x_tr_tilde, x_tr_tilde))
    e_r = fit_res.resid.values
    G_mat = np.zeros((G_tot, len(c50_w)))
    G_mat[c_idx, np.arange(len(c50_w))] = 1.0

    rng = np.random.default_rng(20261211)
    B = 4999
    W_webb = rng.choice(webb_vals, size=(G_tot, B))
    t_boots = np.empty(B)
    for b in range(B):
        e_star = W_webb[c_idx, b] * e_r
        b_star = float(np.dot(x_tr_tilde, e_star) / denom)
        u_star = e_star - Q_r @ (Q_r.T @ e_star) - b_star * x_tr_tilde
        scores_g = G_mat @ (x_tr_tilde * u_star)
        var_b = (G_tot / (G_tot - 1.0)) * float(np.sum(scores_g ** 2)) / (denom ** 2)
        t_boots[b] = b_star / np.sqrt(max(var_b, 1e-18))

    p_wcb = float((1 + np.sum(np.abs(t_boots) >= abs(t_obs))) / (B + 1))
    q_wcb = float(np.percentile(np.abs(t_boots), 95))
    wcb_summary = {
        "n_treated_clusters": 4, "n_total_clusters": int(G_tot), "n_boot_webb": B,
        "att_log": b_obs, "se_cr1": se_cr, "t_obs": t_obs,
        "pct_change": float(100.0 * (np.exp(b_obs) - 1.0)),
        "p_naive_cluster_normal": float(fit_unr.pvalues["post_mat5"]),
        "p_webb_wild_bootstrap": p_wcb, "webb_crit_95": q_wcb,
        "webb_pct_ci": [float(100.0 * (np.exp(b_obs - q_wcb * se_cr) - 1.0)), float(100.0 * (np.exp(b_obs + q_wcb * se_cr) - 1.0))],
    }

    print("  Per-Country Ridge-ASCM (1-SE CV) on C50 40–49 yr:")
    for iso, _, g_yr, _, _ in early_specs:
        u = ascm_c50["units"][iso]
        print(f"    {iso} (g={g_yr}, J={u['n_donors']}, lam={u['lambda_cv']}): PreRMSPE={u['pre_rmspe']:.4f} | "
              f"Post(0-20y)={u['post_all_pct']:+.1f}% (p_RI={u['p_ri_att_all']:.3f}) | "
              f"Mature(5-20y)={u['post_mature_5_20_pct']:+.1f}% (p_RI={u['p_ri_att_mature5']:.3f}) | RMSPE_ratio={u['rmspe_ratio']:.2f} (p_RI={u['p_ri_rmspe_ratio']:.3f})")
    p4 = ascm_c50["pooled_4nations"]
    print(f"  POOLED 4-Nation Ridge-ASCM C50 40–49: Post(0-20y)={p4['post_all_pct']:+.1f}% (p_RI={p4['p_ri_all']:.4f}) | "
          f"Mature(5-20y)={p4['post_mature_5_20_pct']:+.1f}% (p_RI={p4['p_ri_mature5']:.4f}) | "
          f"Excl-ISL(3n)={p4['excl_iceland_3nations_mature5_pct']:+.1f}% (p_RI={p4['p_ri_excl_iceland']:.4f}) | "
          f"Nordic={p4['nordic_mature5_pct']:+.1f}% vs East Asia={p4['east_asia_mature5_pct']:+.1f}%")
    print(f"  ALT-START (KOR 2002 / JPN 2004) Pooled Mature={ascm_c50_alt['pooled_4nations']['post_mature_5_20_pct']:+.1f}% (p_RI={ascm_c50_alt['pooled_4nations']['p_ri_mature5']:.4f})")
    print(f"  NEGATIVE-CONTROL ASCM 40–49: C56 Ovarian Mature={ascm_c56['pooled_4nations']['post_mature_5_20_pct']:+.1f}% (p_RI={ascm_c56['pooled_4nations']['p_ri_mature5']:.4f}) | "
          f"C25 Pancreatic Mature={ascm_c25['pooled_4nations']['post_mature_5_20_pct']:+.1f}% (p_RI={ascm_c25['pooled_4nations']['p_ri_mature5']:.4f})")
    print(f"  Webb 6-Point WCB (B=4,999, G_treated=4): Mature(5+y)={wcb_summary['pct_change']:+.1f}% "
          f"(Webb 95% CI {wcb_summary['webb_pct_ci'][0]:+.1f}% to {wcb_summary['webb_pct_ci'][1]:+.1f}%, P_Webb={wcb_summary['p_webb_wild_bootstrap']:.4f})")

    return {
        "ascm_c50_40_49": ascm_c50,
        "ascm_c50_40_49_alt_start": ascm_c50_alt,
        "ascm_placebo_c56_40_49": ascm_c56,
        "ascm_placebo_c25_40_49": ascm_c25,
        "webb_wild_cluster_bootstrap": wcb_summary,
    }


if __name__ == "__main__":
    mort = pd.read_csv(RES / "who_mortality_panel_77countries.csv.gz")
    pol = pd.read_csv(RES / "screening_policy_table_77countries.csv")
    cov = pd.read_csv(RES / "macro_covariates_1960_2024.csv.gz")

    t3a = run_track_3a(mort, pol, cov)
    t3b = run_track_3b(mort, pol)

    out = {"track_3a_50_69_staggered_did": t3a, "track_3b_40_49_small_cluster_ascm": t3b}
    (RES / "step3_quasi_experimental_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nDONE -> step3_quasi_experimental_results.json (v2) saved.")
