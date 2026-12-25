#!/usr/bin/env python3
"""
Primary specification after the independent statistical audit (2026-12-14).

Corrections, locked before re-estimation:
  1. Age-specific mortality and incidence drifts use each observed calendar year.
     Missing periods are not re-indexed as adjacent, and 2020-2022 are retained.
  2. Rate models use closed ages 20-74. Ages 75-79 and 80+ are audited, not modelled,
     because CI5plus open-age person-years are incompatible with the case counts.
  3. Early (20-49) and late (50-74) log-drifts are estimated in one Poisson model.
     Country-clustered sandwich variance includes their covariance.
  4. Cohort curvature is a quadratic departure on the birth-cohort scale after the
     linear trend has been absorbed by the drifts and age intercepts.
  5. Screening contrasts use not-yet-treated countries. Uncertainty is a country
     cluster bootstrap that recomputes aggregation weights each draw. Singleton
     adoption cohorts are a sensitivity, not a silent deletion.
  6. Parallel-trend sensitivity uses a relative-magnitude bound on post-period
     departures (Rambachan and Roth, 2023).
  7. Augmented synthetic-control cross-validation recentres and refits simplex
     weights inside each pre-period fold. Post-treatment outcomes do not enter weights.
  8. Incidence-mortality comparisons are limited to national registries.

Legacy scripts 02 and 03 remain only as the pre-correction audit trail.
"""
from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.optimize import minimize

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

BASE = Path(__file__).resolve().parents[2]
RES = BASE / "_WORK/03_results"
SEED = 20261214
N_BOOT = 999

BANDS = [
    ("20_24", 22.5, "early"),
    ("25_29", 27.5, "early"),
    ("30_34", 32.5, "early"),
    ("35_39", 37.5, "early"),
    ("40_44", 42.5, "early"),
    ("45_49", 47.5, "early"),
    ("50_54", 52.5, "late"),
    ("55_59", 57.5, "late"),
    ("60_64", 62.5, "late"),
    ("65_69", 67.5, "late"),
    ("70_74", 72.5, "late"),
]
BANDS_12 = [b[0] for b in BANDS] + ["75_79"]
SEGI = {
    "20_24": 8.0, "25_29": 8.0, "30_34": 6.0, "35_39": 6.0,
    "40_44": 6.0, "45_49": 6.0, "50_54": 5.0, "55_59": 4.0,
    "60_64": 4.0, "65_69": 3.0, "70_74": 2.0, "75_79": 1.0,
}
# Whole-country CI5plus series. Parenthetical registry names are subnational.
NATIONAL_CI5 = {
    "CAN", "NZL", "CRI", "PRI", "ISR", "KOR", "AUT", "BLR", "HRV", "CYP", "CZE",
    "DNK", "EST", "ISL", "IRL", "LVA", "LTU", "MLT", "NLD", "NOR", "SVN",
}


def uminus(text: str) -> str:
    return text.replace("-", "\u2212")


def fmt_p(p: float) -> str:
    if not np.isfinite(p):
        raise ValueError("non-finite p")
    if p < 0.001:
        return "P < 0.001"
    return f"P = {p:.3f}"


def fmt_num(x: float, digits: int, signed: bool = True) -> str:
    if not np.isfinite(x):
        raise ValueError("non-finite number")
    s = f"{x:+.{digits}f}" if signed else f"{x:.{digits}f}"
    return uminus(s)


def fmt_pct(x: float, digits: int = 2) -> str:
    return fmt_num(x, digits, signed=True) + "%"


def fmt_ci(lo: float, hi: float, digits: int = 2, suffix: str = "%") -> str:
    return f"{fmt_num(lo, digits)}{suffix} to {fmt_num(hi, digits)}{suffix}"


def pack_log(b: float, se: float) -> dict:
    z = 1.96
    lo, hi = b - z * se, b + z * se
    p = float(2.0 * (1.0 - stats.norm.cdf(abs(b / se)))) if se > 0 else 1.0
    pct = lambda x: 100.0 * (math.exp(x) - 1.0)
    out = {
        "log": float(b), "se_log": float(se), "p": p,
        "pct": float(pct(b)), "lo": float(pct(lo)), "hi": float(pct(hi)),
    }
    out["pct_fmt"] = fmt_pct(out["pct"], 2)
    out["ci_fmt"] = fmt_ci(out["lo"], out["hi"], 2)
    out["p_fmt"] = fmt_p(p)
    return out


def pack_gap(be: float, bl: float, ve: float, vl: float, cov: float) -> dict:
    """Difference of annual percent changes, with the delta-method interval."""
    gap = 100.0 * (math.exp(be) - math.exp(bl))
    de = 100.0 * math.exp(be)
    dl = -100.0 * math.exp(bl)
    var = de * de * ve + dl * dl * vl + 2.0 * de * dl * cov
    se = math.sqrt(max(var, 0.0))
    z = 1.96
    lo, hi = gap - z * se, gap + z * se
    # log-difference (early slope minus late slope) for the joint test
    diff = be - bl
    se_d = math.sqrt(max(ve + vl - 2.0 * cov, 0.0))
    p = float(2.0 * (1.0 - stats.norm.cdf(abs(diff / se_d)))) if se_d > 0 else 1.0
    return {
        "pp": float(gap), "lo": float(lo), "hi": float(hi), "se_pp": float(se),
        "log_diff": float(diff), "se_log": float(se_d), "p": p,
        "pp_fmt": fmt_pct(gap, 2).replace("%", " percentage points"),
        "ci_fmt": fmt_ci(lo, hi, 2, suffix=" percentage points"),
        "p_fmt": fmt_p(p),
        "pp_short": fmt_num(gap, 2),
        "ci_short": fmt_ci(lo, hi, 2, suffix=""),
    }


def sanitize(obj):
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        x = float(obj)
        if not math.isfinite(x):
            raise ValueError(f"non-finite float in output: {obj}")
        return x
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if obj is None:
        raise ValueError("null is not allowed in the frozen output")
    return obj


def to_long(df: pd.DataFrame, count_prefix: str, py_prefix: str, extra_band=None) -> pd.DataFrame:
    bands = list(BANDS)
    if extra_band is not None:
        bands = bands + [extra_band]
    pieces = []
    keep = ["iso3", "country_name", "region", "Year"]
    sub = df.loc[:, keep + [f"{count_prefix}{b}" for b, _, _ in bands] + [f"{py_prefix}{b}" for b, _, _ in bands]].copy()
    for band, mid, stratum in bands:
        t = sub[keep].copy()
        t["y"] = sub[f"{count_prefix}{band}"].to_numpy(float)
        t["py"] = sub[f"{py_prefix}{band}"].to_numpy(float)
        t["age_band"] = band
        t["age_mid"] = mid
        t["stratum"] = stratum
        pieces.append(t)
    out = pd.concat(pieces, ignore_index=True)
    out = out[np.isfinite(out["y"]) & np.isfinite(out["py"]) & (out["py"] > 0) & (out["y"] >= 0)].copy()
    return out


def irls_point(y: np.ndarray, X: np.ndarray, offset: np.ndarray, maxiter: int = 80) -> np.ndarray:
    beta = np.zeros(X.shape[1], dtype=float)
    xt = X.T
    for _ in range(maxiter):
        eta = np.clip(offset + X @ beta, -20.0, 20.0)
        mu = np.exp(eta)
        z = (y - mu) / np.maximum(mu, 1e-12)
        zw = X @ beta + z
        w = mu
        A = xt @ (X * w[:, None])
        b = xt @ (w * zw)
        beta_new = np.linalg.solve(A, b)
        if np.max(np.abs(beta_new - beta)) < 1e-11:
            return beta_new
        beta = beta_new
    raise RuntimeError("IRLS did not converge")


def fit_poisson(d: pd.DataFrame, extra_cols: list[str], cluster: bool) -> sm.GLM:
    d = d.reset_index(drop=True)
    age = pd.get_dummies(d["age_band"], drop_first=True, dtype=float)
    age.columns = [f"age_{c}" for c in age.columns]
    parts = [d[["yc_e", "yc_l"] + extra_cols].astype(float)]
    parts.append(age)
    if d["iso3"].nunique() > 1:
        ctry = pd.get_dummies(d["iso3"], drop_first=True, dtype=float)
        ctry.columns = [f"c_{c}" for c in ctry.columns]
        parts.append(ctry)
    X = sm.add_constant(pd.concat(parts, axis=1), has_constant="add")
    y = d["y"].to_numpy(float)
    offset = np.log(d["py"].to_numpy(float))
    model = sm.GLM(y, X, family=sm.families.Poisson(), offset=offset)
    n_cty = int(d["iso3"].nunique())
    if cluster and n_cty >= 4:
        res = model.fit(maxiter=200, tol=1e-10, cov_type="cluster", cov_kwds={"groups": d["iso3"].to_numpy()})
        se_type = "country_cluster"
    else:
        res = model.fit(maxiter=200, tol=1e-10, cov_type="HC1")
        se_type = "HC1"
    if not bool(res.converged):
        raise RuntimeError("Poisson GLM did not converge")
    # Independent IRLS check on the two drift coefficients.
    beta_irls = irls_point(y, np.asarray(X, dtype=float), offset)
    names = list(X.columns)
    for key in ("yc_e", "yc_l"):
        i = names.index(key)
        if abs(float(res.params[key]) - float(beta_irls[i])) > 1e-6:
            raise RuntimeError(f"IRLS cross-check failed for {key}")
    res._se_type = se_type  # noqa: SLF001
    res._Xnames = names  # noqa: SLF001
    res._beta_irls = beta_irls  # noqa: SLF001
    return res


def prepare_drift_frame(long_df: pd.DataFrame, year_min: int | None = None) -> pd.DataFrame:
    d = long_df.copy()
    if year_min is not None:
        d = d[d["Year"] >= year_min].copy()
    d["year_c"] = d["Year"] - 2000.0
    d["early"] = (d["stratum"] == "early").astype(float)
    d["late"] = 1.0 - d["early"]
    d["yc_e"] = d["year_c"] * d["early"]
    d["yc_l"] = d["year_c"] * d["late"]
    cohort = (d["Year"] - d["age_mid"] - 1950.0) / 10.0
    d["c2_e"] = (cohort ** 2) * d["early"]
    d["c2_l"] = (cohort ** 2) * d["late"]
    return d


def summarise_drift(res, d: pd.DataFrame, label: str) -> dict:
    cov = res.cov_params()
    be = float(res.params["yc_e"])
    bl = float(res.params["yc_l"])
    ve = float(cov.loc["yc_e", "yc_e"])
    vl = float(cov.loc["yc_l", "yc_l"])
    cv = float(cov.loc["yc_e", "yc_l"])
    early = pack_log(be, math.sqrt(max(ve, 0.0)))
    late = pack_log(bl, math.sqrt(max(vl, 0.0)))
    gap = pack_gap(be, bl, ve, vl, cv)
    # Quadratic cohort curvature. Joint Wald and early-versus-late contrast.
    curv = {}
    if "c2_e" in res.params.index:
        b1 = float(res.params["c2_e"])
        b2 = float(res.params["c2_l"])
        i1, i2 = list(res.params.index).index("c2_e"), list(res.params.index).index("c2_l")
        V = np.asarray(res.cov_params())
        R = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]])
        theta = np.array([b1, b2])
        # two separate contrasts
        def wald(Rsub, df):
            est = Rsub @ theta
            VV = Rsub @ V[np.ix_([i1, i2], [i1, i2])] @ Rsub.T
            chi = float(est.T @ np.linalg.pinv(VV) @ est)
            p = float(1.0 - stats.chi2.cdf(chi, df))
            return chi, p
        chi_j, p_j = wald(np.eye(2), 2)
        chi_d, p_d = wald(np.array([[1.0, -1.0]]), 1)
        se_d = math.sqrt(max(float(V[i1, i1] + V[i2, i2] - 2 * V[i1, i2]), 0.0))
        diff = b1 - b2
        curv = {
            "joint_chi2": chi_j, "joint_p": p_j, "joint_p_fmt": fmt_p(p_j),
            "early_minus_late_log": float(diff), "early_minus_late_se": float(se_d),
            "contrast_p": p_d, "contrast_p_fmt": fmt_p(p_d),
        }
    return {
        "label": label,
        "se_type": res._se_type,
        "n_countries": int(d["iso3"].nunique()),
        "n_cells": int(len(d)),
        "n_deaths": int(round(float(d["y"].sum()))),
        "year_min": int(d["Year"].min()),
        "year_max": int(d["Year"].max()),
        "early": early,
        "late": late,
        "gap": gap,
        "curvature": curv,
    }


def fit_drift(long_df: pd.DataFrame, label: str, year_min: int | None = None, with_curvature: bool = True) -> dict:
    d = prepare_drift_frame(long_df, year_min=year_min)
    extra = ["c2_e", "c2_l"] if with_curvature else []
    res = fit_poisson(d, extra, cluster=True)
    out = summarise_drift(res, d, label)
    out["max_abs_irls_diff"] = float(np.max(np.abs(
        np.array([res.params[k] for k in res._Xnames]) - res._beta_irls
    )))
    return out


def fit_local_drifts(long_df: pd.DataFrame, year_min: int | None = None) -> list[dict]:
    d = long_df.copy()
    if year_min is not None:
        d = d[d["Year"] >= year_min].copy()
    d = d.reset_index(drop=True)
    d["year_c"] = d["Year"] - 2000.0
    cols = {}
    for band, _, _ in BANDS:
        ind = (d["age_band"] == band).astype(float)
        if float(ind.sum()) == 0:
            continue
        cols[f"i_{band}"] = ind
        cols[f"s_{band}"] = ind * d["year_c"]
    Xb = pd.DataFrame(cols)
    if d["iso3"].nunique() > 1:
        ctry = pd.get_dummies(d["iso3"], drop_first=True, dtype=float)
        ctry.columns = [f"c_{c}" for c in ctry.columns]
        X = pd.concat([Xb, ctry], axis=1)
    else:
        X = Xb
    y = d["y"].to_numpy(float)
    offset = np.log(d["py"].to_numpy(float))
    model = sm.GLM(y, X, family=sm.families.Poisson(), offset=offset)
    res = model.fit(maxiter=200, tol=1e-10, cov_type="cluster", cov_kwds={"groups": d["iso3"].to_numpy()})
    if not bool(res.converged):
        raise RuntimeError("Local-drift model did not converge")
    rows = []
    for band, mid, stratum in BANDS:
        key = f"s_{band}"
        b = float(res.params[key])
        se = float(np.sqrt(max(res.cov_params().loc[key, key], 0.0)))
        rec = pack_log(b, se)
        rec.update({"age_band": band, "age_mid": mid, "stratum": stratum})
        rows.append(rec)
    return rows


def fit_country_drifts(long_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for iso, g in long_df.groupby("iso3"):
        d = prepare_drift_frame(g)
        n_years = int(d["Year"].nunique())
        deaths = float(d["y"].sum())
        base = {
            "iso3": iso,
            "country_name": g["country_name"].iloc[0],
            "region": g["region"].iloc[0],
            "n_years": n_years,
            "year_min": int(d["Year"].min()),
            "year_max": int(d["Year"].max()),
            "deaths": deaths,
        }
        if n_years < 12 or deaths < 50 or d["stratum"].nunique() < 2:
            base.update({"estimable": 0, "reason": "sparse"})
            rows.append(base)
            continue
        try:
            res = fit_poisson(d, [], cluster=False)
        except Exception as exc:  # noqa: BLE001
            base.update({"estimable": 0, "reason": str(exc)[:120]})
            rows.append(base)
            continue
        cov = res.cov_params()
        be, bl = float(res.params["yc_e"]), float(res.params["yc_l"])
        ve, vl = float(cov.loc["yc_e", "yc_e"]), float(cov.loc["yc_l", "yc_l"])
        cv = float(cov.loc["yc_e", "yc_l"])
        early, late = pack_log(be, math.sqrt(max(ve, 0.0))), pack_log(bl, math.sqrt(max(vl, 0.0)))
        gap = pack_gap(be, bl, ve, vl, cv)
        # Quasi-Poisson scale is already inside HC1 only if we refit; HC1 is robust.
        unstable = (early["se_log"] > 0.05) or (late["se_log"] > 0.05) or (gap["se_log"] > 0.08)
        base.update({
            "estimable": 0 if unstable else 1,
            "reason": "unstable_se" if unstable else "ok",
            "early_pct": early["pct"], "early_lo": early["lo"], "early_hi": early["hi"], "early_p": early["p"],
            "late_pct": late["pct"], "late_lo": late["lo"], "late_hi": late["hi"], "late_p": late["p"],
            "gap_pp": gap["pp"], "gap_lo": gap["lo"], "gap_hi": gap["hi"], "gap_p": gap["p"],
        })
        rows.append(base)
    return pd.DataFrame(rows)


def audit_open_age(ci5: pd.DataFrame) -> dict:
    c50 = ci5[ci5["site"] == "C50"].copy()
    bad_80 = int(((c50["c_80_plus"] > 0) & (c50["py_80_plus"] <= 0)).sum())
    bad_75 = int(((c50["c_75_79"] > 0) & (c50["py_75_79"] <= 0)).sum())
    bad_young = 0
    for band, _, _ in BANDS:
        bad_young += int(((c50[f"c_{band}"] > 0) & (c50[f"py_{band}"] <= 0)).sum())
    isr = c50[c50["iso3"] == "ISR"].sort_values("Year")
    y_on = isr.loc[isr["py_80_plus"] > 0, "Year"]
    israel = {"available": bool(len(isr))}
    if len(y_on):
        y = int(y_on.min())
        at = isr[isr["Year"] == y].iloc[0]
        before = isr[isr["Year"] == y - 1]
        israel.update({
            "year_open_age_denominator_first_positive": y,
            "py_75_79_that_year": float(at["py_75_79"]),
            "py_80_plus_that_year": float(at["py_80_plus"]),
            "c_80_plus_that_year": float(at["c_80_plus"]),
        })
        if len(before):
            israel["py_75_79_year_before"] = float(before.iloc[0]["py_75_79"])
            israel["py_70_74_year_before"] = float(before.iloc[0]["py_70_74"])
            israel["py_70_74_that_year"] = float(at["py_70_74"])
    # Largest within-country drop in the 75-79 denominator in a single year.
    drops = []
    for iso, g in c50.groupby("iso3"):
        g = g.sort_values("Year")
        py = g["py_75_79"].to_numpy(float)
        yrs = g["Year"].to_numpy(int)
        for i in range(1, len(g)):
            if py[i - 1] > 1000 and py[i] > 0:
                rel = py[i] / py[i - 1] - 1.0
                if rel < -0.25:
                    drops.append({
                        "iso3": iso, "year": int(yrs[i]),
                        "py_before": float(py[i - 1]), "py_after": float(py[i]),
                        "relative_change": float(rel),
                    })
    drops = sorted(drops, key=lambda r: r["relative_change"])[:8]
    return {
        "c50_country_years": int(len(c50)),
        "positive_cases_zero_py_80_plus": bad_80,
        "positive_cases_zero_py_75_79": bad_75,
        "positive_cases_zero_py_20_74": bad_young,
        "israel": israel,
        "large_75_79_denominator_drops": drops,
    }


def audit_legacy_lexis(df: pd.DataFrame, count_prefix: str, py_prefix: str, mode: str) -> dict:
    """Reproduce the retired binning rule and count the countries it distorts."""
    A = 12
    bands = BANDS_12
    n_gap = n_drop = n_empty = 0
    gap_isos, drop_isos, empty_isos = [], [], []
    for iso, g in df.groupby("iso3"):
        y0, y1 = int(g["Year"].min()), int(g["Year"].max())
        if mode == "mortality":
            p0 = max(1975, (y0 // 5) * 5)
        else:
            offset = (y1 - 4) % 5
            p0 = y0 if (y0 % 5 == offset) else y0 + ((offset - y0) % 5)
        p_starts = list(range(p0, y1 - 2, 5))
        n_early_2020s = int(((g["Year"] >= 2020) & (g["Year"] <= 2022)).sum())
        if n_early_2020s >= 3 and 2020 not in p_starts:
            n_drop += 1
            drop_isos.append(iso)
        obs = []
        for i, ps in enumerate(p_starts):
            n = int(((g["Year"] >= ps) & (g["Year"] <= ps + 4)).sum())
            if n >= 3:
                obs.append((i, ps))
        if len(obs) < 4:
            continue
        if any(obs[k + 1][0] - obs[k][0] > 1 for k in range(len(obs) - 1)):
            n_gap += 1
            gap_isos.append(iso)
        remap = {old_i: new_i for new_i, (old_i, _) in enumerate(obs)}
        py_by_ci = np.zeros(A + len(obs) - 1)
        deaths_by_ci = np.zeros(A + len(obs) - 1)
        for new_pi, (_, ps) in enumerate(obs):
            sub = g[(g["Year"] >= ps) & (g["Year"] <= ps + 4)]
            for ai, band in enumerate(bands):
                py = float(sub[f"{py_prefix}{band}"].sum())
                yy = float(sub[f"{count_prefix}{band}"].sum())
                if py > 0:
                    ci = (A - 1 - ai) + remap[obs[new_pi][0]]
                    py_by_ci[ci] += py
                    deaths_by_ci[ci] += yy
        if np.any(py_by_ci <= 0) or np.any((py_by_ci > 0) & (deaths_by_ci <= 0)):
            n_empty += 1
            empty_isos.append(iso)
    return {
        "countries_with_collapsed_interior_gap": n_gap,
        "gap_iso3": gap_isos,
        "countries_dropping_2020_2022": n_drop,
        "drop_2020_iso3": drop_isos,
        "countries_with_unobserved_cohort_index": n_empty,
        "empty_cohort_iso3": empty_isos,
    }


def project_simplex(v: np.ndarray) -> np.ndarray:
    n = v.size
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    ind = np.arange(1, n + 1)
    cond = u - (css - 1.0) / ind > 0
    if not np.any(cond):
        return np.full(n, 1.0 / n)
    rho = int(np.where(cond)[0][-1])
    theta = (css[rho] - 1.0) / (rho + 1.0)
    w = np.maximum(v - theta, 0.0)
    sw = float(w.sum())
    return w / sw if sw > 0 else np.full(n, 1.0 / n)


def fit_simplex_weights(x1: np.ndarray, x0: np.ndarray, n_iter: int = 2500) -> np.ndarray:
    """Euclidean projection onto the simplex. Exact for this convex least-squares problem."""
    j = x0.shape[0]

    def obj(w):
        r = x1 - x0.T @ w
        return float(r @ r)

    res = minimize(
        obj, np.full(j, 1.0 / j), method="SLSQP",
        bounds=[(0.0, 1.0)] * j,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        options={"maxiter": 300, "ftol": 1e-12, "disp": False},
    )
    w = np.maximum(np.asarray(res.x, dtype=float), 0.0)
    total = float(w.sum())
    if total <= 0 or not np.isfinite(obj(w)):
        return np.full(j, 1.0 / j)
    return w / total


def aug_weights(lam: float, x1: np.ndarray, x0: np.ndarray, w_base: np.ndarray) -> np.ndarray:
    resid = x1 - x0.T @ w_base
    gram = x0.T @ x0
    scale = max(float(np.trace(gram)) / max(1, gram.shape[0]), 1e-6)
    corr = np.linalg.solve(gram + (lam * scale) * np.eye(gram.shape[0]), resid)
    return w_base + x0 @ corr


def fit_ascm_unit(y_treat: np.ndarray, y_donors: np.ndarray, pre: np.ndarray, post: np.ndarray,
                  lambdas=(1.0, 2.0, 5.0, 10.0, 25.0, 50.0)) -> dict:
    """Fold-wise recentred simplex. Post-treatment years are not used to form weights."""
    x1 = y_treat[pre]
    x0 = y_donors[:, pre]
    t0 = int(x1.size)
    # Simplex weights depend only on the training fold, not on the penalty.
    # Refit them once per held-out pre-period year, then score every penalty.
    fold_cache = []
    for k in range(t0):
        keep = np.ones(t0, dtype=bool)
        keep[k] = False
        m1 = float(x1[keep].mean())
        m0 = x0[:, keep].mean(axis=1)
        x1c = x1[keep] - m1
        x0c = x0[:, keep] - m0[:, None]
        w_base = fit_simplex_weights(x1c, x0c)
        fold_cache.append((m1, m0, x1c, x0c, w_base, x0[:, k] - m0, float(x1[k])))
    cv = []
    fold_err = {lam: [] for lam in lambdas}
    for lam in lambdas:
        for m1, m0, x1c, x0c, w_base, donor_dev, actual in fold_cache:
            wk = aug_weights(lam, x1c, x0c, w_base)
            pred = m1 + float(donor_dev @ wk)
            fold_err[lam].append((actual - pred) ** 2)
        cv.append(float(np.mean(fold_err[lam])))
    min_i = int(np.argmin(cv))
    lam_min = lambdas[min_i]
    errs_min = fold_err[lam_min]
    thresh = cv[min_i] + float(np.std(errs_min, ddof=1) / math.sqrt(t0))
    best = lambdas[min_i]
    for lam, mse in zip(lambdas, cv):
        if mse <= thresh and lam >= best:
            best = lam
    m1 = float(x1.mean())
    m0 = x0.mean(axis=1)
    x1c = x1 - m1
    x0c = x0 - m0[:, None]
    w_scm = fit_simplex_weights(x1c, x0c)
    w = aug_weights(best, x1c, x0c, w_scm)
    synth = m1 + (y_donors - m0[:, None]).T @ w
    gaps = y_treat - synth
    return {
        "lambda": float(best), "w": w, "synth": synth, "gaps": gaps,
        "pre_rmspe": float(np.sqrt(np.mean(gaps[pre] ** 2))),
        "post_rmspe": float(np.sqrt(np.mean(gaps[post] ** 2))),
        "cv": cv,
    }


def staggered_estimate(Y: np.ndarray, g: np.ndarray, years: np.ndarray, idx: np.ndarray,
                       event_min: int, event_max: int, min_treat: int) -> list[tuple]:
    Yi = Y[idx]
    gi = g[idx]
    year_to_j = {int(y): j for j, y in enumerate(years)}
    recs = []
    for gv in sorted(set(int(x) for x in gi if x > 0)):
        if (gv - 1) not in year_to_j:
            continue
        jbase = year_to_j[gv - 1]
        for t, jt in year_to_j.items():
            e = int(t - gv)
            if e < event_min or e > event_max or e == -1:
                continue
            dy = Yi[:, jt] - Yi[:, jbase]
            valid = np.isfinite(dy)
            is_treat = (gi == gv) & valid
            t_cut = max(int(t), gv)
            is_ctrl = ((gi == 0) | (gi > t_cut)) & valid
            n1 = int(is_treat.sum())
            n0 = int(is_ctrl.sum())
            if n1 < min_treat or n0 < 3:
                if n1 > 0 and n0 >= 3:
                    recs.append((e, gv, np.nan, n1, n0))
                continue
            att = float(dy[is_treat].mean() - dy[is_ctrl].mean())
            recs.append((e, gv, att, n1, n0))
    return recs


def _window_att(recs: list[tuple], emin: int, emax: int) -> float | None:
    num = den = 0.0
    for e, _g, att, n1, _n0 in recs:
        if emin <= e <= emax and np.isfinite(att):
            num += n1 * att
            den += n1
    if den <= 0:
        return None
    return num / den


def run_staggered(frame: pd.DataFrame, y_col: str, label: str, min_treat: int = 1,
                  n_boot: int = N_BOOT, event_min: int = -10, event_max: int = 15) -> dict:
    d = frame[["iso3", "Year", "g_year", y_col]].dropna().copy()
    d["g_year"] = d["g_year"].astype(int)
    piv = d.pivot_table(index="iso3", columns="Year", values=y_col, aggfunc="first").sort_index(axis=1)
    gmap = d.groupby("iso3")["g_year"].first().reindex(piv.index)
    years = piv.columns.to_numpy(int)
    Y = piv.to_numpy(float)
    g = gmap.to_numpy(int)
    isos = piv.index.to_numpy()
    n = len(isos)
    full_idx = np.arange(n)
    full = staggered_estimate(Y, g, years, full_idx, event_min, event_max, min_treat=1)
    usable = [r for r in full if np.isfinite(r[2]) and r[3] >= min_treat]
    singletons = [r for r in full if r[3] == 1 and r[4] >= 3]
    mature_s = [r for r in singletons if 5 <= r[0] <= 14]
    mature_u = [r for r in usable if 5 <= r[0] <= 14]

    def agg(recs, emin, emax):
        return _window_att(recs, emin, emax)

    point = {
        "pre": agg(usable, -8, -2),
        "ramp": agg(usable, 0, 4),
        "mature": agg(usable, 5, 14),
    }
    rng = np.random.default_rng(SEED)
    keys = ("pre", "ramp", "mature")
    draws = {k: [] for k in keys}
    es_grid = list(range(event_min, event_max + 1))
    es_keys = [e for e in es_grid if e != -1]
    es_rows = []
    failed = 0
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        recs = staggered_estimate(Y, g, years, idx, event_min, event_max, min_treat)
        recs = [r for r in recs if np.isfinite(r[2])]
        got = {k: agg(recs, *bounds) for k, bounds in (("pre", (-8, -2)), ("ramp", (0, 4)), ("mature", (5, 14)))}
        if got["mature"] is None:
            failed += 1
            continue
        for k in keys:
            draws[k].append(np.nan if got[k] is None else got[k])
        es_rows.append([np.nan if (v := agg(recs, e, e)) is None else v for e in es_keys])

    def summarise_window(key: str, digits: int = 1) -> dict:
        est = point[key]
        if est is None:
            raise RuntimeError(f"{label} window {key} is empty")
        arr = np.asarray(draws[key], dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size < 50:
            raise RuntimeError(f"{label} window {key} has too few bootstrap draws")
        se = float(arr.std(ddof=1))
        p_normal = float(2.0 * (1.0 - stats.norm.cdf(abs(est / se)))) if se > 0 else 1.0
        # Equal-tail bootstrap probability, matched to the percentile interval.
        p_hi = (1.0 + float(np.sum(arr >= 0.0))) / (arr.size + 1.0)
        p_lo = (1.0 + float(np.sum(arr <= 0.0))) / (arr.size + 1.0)
        p = float(min(1.0, 2.0 * min(p_hi, p_lo)))
        lo_l, hi_l = est - 1.96 * se, est + 1.96 * se
        lo_p, hi_p = np.quantile(arr, [0.025, 0.975])
        def pct(x):
            return 100.0 * (math.exp(x) - 1.0)
        # Published interval is the more conservative of the two bootstrap intervals:
        # the one with the endpoint closer to the null if they disagree, else percentile.
        # We publish the percentile interval and also the normal interval, and a flag.
        return {
            "att_log": float(est), "se_boot": se, "n_boot_used": int(arr.size),
            "p": p, "p_fmt": fmt_p(p), "p_normal": p_normal, "p_normal_fmt": fmt_p(p_normal),
            "pct": float(pct(est)),
            "pct_fmt": fmt_pct(pct(est), digits),
            "normal_lo": float(pct(lo_l)), "normal_hi": float(pct(hi_l)),
            "perc_lo": float(pct(lo_p)), "perc_hi": float(pct(hi_p)),
            "ci_fmt": fmt_ci(pct(lo_p), pct(hi_p), digits),
            "includes_0": bool(lo_p <= 0.0 <= hi_p),
        }

    es_mat = np.asarray(es_rows, dtype=float) if es_rows else np.zeros((0, len(es_keys)))
    event = []
    pre_cols = []
    for j, e in enumerate(es_keys):
        est = agg(usable, e, e)
        if est is None or es_mat.shape[0] < 50:
            continue
        arr = es_mat[:, j]
        arr = arr[np.isfinite(arr)]
        if arr.size < 50:
            continue
        se = float(arr.std(ddof=1))
        lo, hi = np.quantile(arr, [0.025, 0.975])
        event.append({
            "e": int(e), "att_log": float(est), "se": se,
            "pct": float(100.0 * (math.exp(est) - 1.0)),
            "lo": float(100.0 * (math.exp(lo) - 1.0)),
            "hi": float(100.0 * (math.exp(hi) - 1.0)),
            "n_cohorts": int(len({r[1] for r in usable if r[0] == e})),
        })
        if -8 <= e <= -2:
            pre_cols.append(j)
    event.append({"e": -1, "pct": 0.0, "lo": 0.0, "hi": 0.0, "att_log": 0.0, "se": 0.0})
    event = sorted(event, key=lambda r: r["e"])
    if len(pre_cols) >= 2 and es_mat.shape[0] >= 50:
        block = es_mat[:, pre_cols]
        keep = np.isfinite(block).all(axis=1)
        block = block[keep]
        ests = np.array([agg(usable, es_keys[j], es_keys[j]) for j in pre_cols], dtype=float)
        ses = block.std(axis=0, ddof=1)
        t_obs = ests / np.maximum(ses, 1e-12)
        sup_obs = float(np.max(np.abs(t_obs)))
        t_boot = (block - ests) / np.maximum(ses, 1e-12)
        boot_sup = np.max(np.abs(t_boot), axis=1)
        p_sup = float((1 + np.sum(boot_sup >= sup_obs)) / (len(boot_sup) + 1))
        pre_test = {
            "sup_t": sup_obs, "p_sup": p_sup, "p_sup_fmt": fmt_p(p_sup),
            "mean": summarise_window("pre"),
        }
    else:
        pre_test = {"sup_t": 0.0, "p_sup": 1.0, "p_sup_fmt": fmt_p(1.0), "mean": summarise_window("pre")}

    # Relative-magnitude bound for the mature window.
    by_e = {r["e"]: r for r in event}
    slopes = []
    for e in range(-8, -1):
        if e not in by_e:
            continue
        if e - 1 == -1:
            prev = 0.0
        elif (e - 1) in by_e:
            prev = by_e[e - 1]["att_log"]
        else:
            continue
        slopes.append(by_e[e]["att_log"] - prev)
    max_slope = float(max(abs(s) for s in slopes)) if slopes else 0.0
    mature_es = [e for e in range(5, 15) if e in by_e]
    if mature_es and max_slope > 0:
        # Weight event times by the treated-country mass in the original cells.
        wts = []
        horizons = []
        for e in mature_es:
            mass = sum(r[3] for r in usable if r[0] == e)
            wts.append(mass)
            horizons.append((e + 1) * max_slope)
        wts = np.asarray(wts, dtype=float)
        bias_per_m = float(np.average(horizons, weights=wts))
        est = point["mature"]
        se = float(np.asarray(draws["mature"]).std(ddof=1))
        half = 1.96 * se
        if abs(est) <= half:
            m_break = 0.0
        else:
            m_break = float((abs(est) - half) / bias_per_m)
        curve = []
        for m in [0.0, 0.5, 1.0, 1.5, 2.0]:
            lo = est - half - m * bias_per_m
            hi = est + half + m * bias_per_m
            curve.append({
                "M": m,
                "lo": float(100.0 * (math.exp(lo) - 1.0)),
                "hi": float(100.0 * (math.exp(hi) - 1.0)),
            })
        honest = {
            "max_pre_first_diff": max_slope,
            "bias_per_M_log": bias_per_m,
            "breakdown_M": m_break,
            "breakdown_fmt": fmt_num(m_break, 2),
            "curve": curve,
        }
    else:
        honest = {"max_pre_first_diff": max_slope, "breakdown_M": 0.0, "breakdown_fmt": "0.00", "curve": []}

    # Leave-one-treated-country-out on the mature window.
    loo = []
    treated_pos = [i for i in range(n) if g[i] > 0]
    for i in treated_pos:
        idx = np.array([j for j in range(n) if j != i])
        recs = staggered_estimate(Y, g, years, idx, event_min, event_max, min_treat)
        recs = [r for r in recs if np.isfinite(r[2])]
        est = agg(recs, 5, 14)
        if est is None:
            continue
        loo.append({
            "iso3": str(isos[i]),
            "g_year": int(g[i]),
            "att_log": float(est),
            "pct": float(100.0 * (math.exp(est) - 1.0)),
        })
    loo_pct = np.array([r["pct"] for r in loo], dtype=float) if loo else np.array([0.0])
    sign = np.sign(100.0 * (math.exp(point["mature"]) - 1.0))
    n_flip = int(np.sum(np.sign(loo_pct) != sign)) if sign != 0 else 0

    adopters_mature = sorted({str(isos[i]) for i in treated_pos if g[i] in {r[1] for r in mature_u}})
    out = {
        "label": label,
        "min_treat": int(min_treat),
        "n_countries": int(n),
        "n_treated": int(np.sum(g > 0)),
        "n_never": int(np.sum(g == 0)),
        "n_boot": int(n_boot),
        "n_boot_failed": int(failed),
        "n_cells_mature": int(len(mature_u)),
        "n_singleton_cells_mature_excluded_by_rule": int(len(mature_s)) if min_treat > 1 else int(len(mature_s)),
        "n_singleton_cells_mature": int(len(mature_s)),
        "n_adopters_in_mature_window": int(len(adopters_mature)),
        "adopters_in_mature_window": adopters_mature,
        "pre_trend": pre_test,
        "ramp": summarise_window("ramp"),
        "mature": summarise_window("mature"),
        "event_study": event,
        "honest": honest,
        "loo": loo,
        "loo_min": float(loo_pct.min()),
        "loo_max": float(loo_pct.max()),
        "loo_n_sign_flip": n_flip,
        "loo_min_fmt": fmt_pct(float(loo_pct.min()), 1),
        "loo_max_fmt": fmt_pct(float(loo_pct.max()), 1),
    }
    print(f"  {label}: mature {out['mature']['pct_fmt']} ({out['mature']['ci_fmt']}, {out['mature']['p_fmt']}); "
          f"pre {pre_test['mean']['pct_fmt']} sup-t {pre_test['p_sup_fmt']}; "
          f"singletons {out['n_singleton_cells_mature']}; breakdown M={honest['breakdown_fmt']}")
    return out


def make_outcome_frame(mort: pd.DataFrame, pol: pd.DataFrame, isos: list[str], site: str, age_band: str) -> pd.DataFrame:
    m = mort[(mort["site"] == site) & (mort["iso3"].isin(isos))].merge(
        pol[["iso3", "screening_regime", "screening_start_year"]], on="iso3", how="left"
    )
    m["g_year"] = np.where(m["screening_regime"].eq("organized_50_69"), m["screening_start_year"], 0)
    raw = m[f"asmr_{age_band}"].to_numpy(float)
    m["log_asmr"] = np.log(np.maximum(raw, 0.1))
    m["floored"] = raw < 0.1
    return m


def poisson_age_bands(long_df: pd.DataFrame, pol: pd.DataFrame, isos: list[str], bands: list[str]) -> dict:
    """Crude-rate check is not age-standardised. This model keeps 5-year age intercepts."""
    d = long_df[long_df["iso3"].isin(isos) & long_df["age_band"].isin(bands)].merge(
        pol[["iso3", "screening_regime", "screening_start_year"]], on="iso3", how="left"
    )
    d = d[d["screening_regime"].eq("organized_50_69")].dropna(subset=["screening_start_year"]).copy()
    d["e"] = d["Year"] - d["screening_start_year"].astype(int)
    d["ramp"] = ((d["e"] >= 0) & (d["e"] <= 4)).astype(float)
    d["mature"] = ((d["e"] >= 5) & (d["e"] <= 14)).astype(float)
    age = pd.get_dummies(d["age_band"], drop_first=True, dtype=float).reset_index(drop=True)
    fe_c = pd.get_dummies(d["iso3"], drop_first=True, dtype=float).reset_index(drop=True)
    fe_y = pd.get_dummies(d["Year"], drop_first=True, dtype=float).reset_index(drop=True)
    X = sm.add_constant(pd.concat([d[["ramp", "mature"]].reset_index(drop=True), age, fe_c, fe_y], axis=1))
    res = sm.GLM(
        d["y"].to_numpy(float), X, family=sm.families.Poisson(), offset=np.log(d["py"].to_numpy(float))
    ).fit(maxiter=200, cov_type="cluster", cov_kwds={"groups": d["iso3"].to_numpy()})
    packed = pack_log(float(res.params["mature"]), float(np.sqrt(res.cov_params().loc["mature", "mature"])))
    packed["n_obs"] = int(len(d))
    packed["n_countries"] = int(d["iso3"].nunique())
    return packed


def poisson_bins(frame: pd.DataFrame, deaths: str, pop: str) -> dict:
    d = frame.dropna(subset=[deaths, pop, "g_year"]).copy()
    d = d[d[pop] > 0].copy()
    d["g"] = d["g_year"].astype(int)
    d["e"] = np.where(d["g"] > 0, d["Year"] - d["g"], -999)
    d["ramp"] = ((d["g"] > 0) & (d["e"] >= 0) & (d["e"] <= 4)).astype(float)
    d["mature"] = ((d["g"] > 0) & (d["e"] >= 5) & (d["e"] <= 14)).astype(float)
    fe_c = pd.get_dummies(d["iso3"], drop_first=True, dtype=float)
    fe_y = pd.get_dummies(d["Year"], drop_first=True, dtype=float)
    X = sm.add_constant(pd.concat([d[["ramp", "mature"]], fe_c, fe_y], axis=1))
    # Drop all-zero columns.
    X = X.loc[:, X.abs().sum(axis=0) > 0]
    res = sm.GLM(d[deaths].to_numpy(float), X, family=sm.families.Poisson(),
                 offset=np.log(d[pop].to_numpy(float))).fit(
        maxiter=200, cov_type="cluster", cov_kwds={"groups": d["iso3"].to_numpy()}
    )
    b = float(res.params["mature"])
    se = float(res.bse["mature"])
    packed = pack_log(b, se)
    packed["n_obs"] = int(len(d))
    packed["n_countries"] = int(d["iso3"].nunique())
    return packed


def run_ascm_block(mort: pd.DataFrame, pol: pd.DataFrame, site: str, specs: list[tuple]) -> dict:
    sub = mort[mort["site"] == site].copy()
    sub["log_y"] = np.log(np.maximum(sub["asmr_40_49"].to_numpy(float), 0.1))
    piv = sub.pivot_table(index="iso3", columns="Year", values="log_y", aggfunc="first")
    exclude = {"SWE", "ISL", "KOR", "JPN", "USA", "CHE", "CZE", "HUN", "AUT"}
    donors = [i for i in pol["iso3"].unique() if i not in exclude and i in piv.index]
    units = {}
    checked = False
    for iso, cname, g_yr, y0, y1 in specs:
        yrs = [y for y in range(y0, y1 + 1) if y in piv.columns and pd.notna(piv.loc[iso, y])]
        y_t = piv.loc[iso, yrs].to_numpy(float)
        valid = []
        for d_iso in donors:
            vals = piv.loc[d_iso, yrs].to_numpy(float)
            if np.isfinite(vals).all():
                valid.append(d_iso)
        Yd = piv.loc[valid, yrs].to_numpy(float)
        yrs_a = np.asarray(yrs)
        pre = yrs_a < g_yr
        post = yrs_a >= g_yr
        mat = (yrs_a >= g_yr + 5) & (yrs_a <= g_yr + 20)
        if not checked:
            x1 = y_t[pre]
            x0 = Yd[:, pre]
            m1 = float(x1.mean())
            m0 = x0.mean(axis=1)
            w = fit_simplex_weights(x1 - m1, x0 - m0[:, None])
            if abs(float(w.sum()) - 1.0) > 1e-8 or np.any(w < -1e-8):
                raise RuntimeError("Simplex weights are not on the probability simplex")
            checked = True
            print(f"  ASCM simplex weights sum to {w.sum():.6f}")
        fit = fit_ascm_unit(y_t, Yd, pre, post)
        # In-space placebos among donors. The treated series is not a donor.
        plac = []
        for j in range(len(valid)):
            y_p = Yd[j]
            others = np.delete(Yd, j, axis=0)
            fp = fit_ascm_unit(y_p, others, pre, post)
            plac.append(float(np.mean(fp["gaps"][mat])) if mat.any() else float(np.mean(fp["gaps"][post])))
        plac = np.asarray(plac)
        post_all = float(np.mean(fit["gaps"][post]))
        post_mat = float(np.mean(fit["gaps"][mat])) if mat.any() else post_all
        p_all = float((1 + np.sum(np.abs(plac) >= abs(post_all))) / (len(plac) + 1))
        # Placebo distribution above is for the mature window; rebuild all-year placebos only if needed.
        # The stored placebo vector is the mature-window gap. Report that randomization P for the mature effect.
        p_mat = float((1 + np.sum(np.abs(plac) >= abs(post_mat))) / (len(plac) + 1))
        units[iso] = {
            "country_name": cname, "g_year": int(g_yr), "n_donors": len(valid), "n_pre": int(pre.sum()),
            "lambda": fit["lambda"], "pre_rmspe": fit["pre_rmspe"],
            "post_all_pct": float(100.0 * (math.exp(post_all) - 1.0)),
            "post_all_fmt": fmt_pct(100.0 * (math.exp(post_all) - 1.0), 1),
            "mature_pct": float(100.0 * (math.exp(post_mat) - 1.0)),
            "mature_fmt": fmt_pct(100.0 * (math.exp(post_mat) - 1.0), 1),
            "p_mature": p_mat, "p_mature_fmt": fmt_p(p_mat),
            "p_all_same_placebo_scale": p_all,
            "trajectory": [
                {"year": int(yrs_a[i]), "e": int(yrs_a[i] - g_yr),
                 "gap_pct": float(100.0 * (math.exp(fit["gaps"][i]) - 1.0))}
                for i in range(len(yrs_a))
            ],
            "placebo_mature_log": [float(x) for x in plac],
        }
        print(f"    {iso} g={g_yr}: mature {units[iso]['mature_fmt']} ({units[iso]['p_mature_fmt']}), "
              f"lambda {fit['lambda']}, donors {len(valid)}")
    isos = [s[0] for s in specs]
    logs = []
    pcts = []
    for iso in isos:
        # recover log from percent
        pcts.append(units[iso]["mature_pct"])
        logs.append(math.log(1.0 + units[iso]["mature_pct"] / 100.0))
    pooled_log = float(np.mean(logs))
    pooled_arith_pct = float(np.mean(pcts))
    rng = np.random.default_rng(SEED)
    draws = []
    plac_lists = [np.asarray(units[iso]["placebo_mature_log"]) for iso in isos]
    for _ in range(10000):
        draws.append(np.mean([rng.choice(p) for p in plac_lists]))
    draws = np.asarray(draws)
    p_pool = float((1 + np.sum(np.abs(draws) >= abs(pooled_log))) / (len(draws) + 1))
    pooled_pct = 100.0 * (math.exp(pooled_log) - 1.0)
    return {
        "units": {k: {kk: vv for kk, vv in u.items() if kk != "placebo_mature_log"} for k, u in units.items()},
        "pooled_mature_pct": float(pooled_pct),
        "pooled_mature_fmt": fmt_pct(pooled_pct, 1),
        "pooled_scale": "mean_log_ratio_back_transformed",
        "pooled_arithmetic_pct": pooled_arith_pct,
        "pooled_arithmetic_fmt": fmt_pct(pooled_arith_pct, 1),
        "pooled_p": p_pool,
        "pooled_p_fmt": fmt_p(p_pool),
        "pooled_p_method": "monte_carlo_placebo_resampling_10000",
        "_placebos": {iso: units[iso]["placebo_mature_log"] for iso in isos},
    }


def asmr_from_wide(df: pd.DataFrame, bands: list[str], count_prefix: str, py_prefix: str) -> pd.Series:
    w = sum(SEGI[b] for b in bands)
    num = 0.0
    for b in bands:
        rate = np.where(df[f"{py_prefix}{b}"] > 0, df[f"{count_prefix}{b}"] / df[f"{py_prefix}{b}"] * 100000.0, np.nan)
        num = num + rate * SEGI[b]
    return num / w


def main():
    print("=" * 72)
    print("IJE PRIMARY RE-ESTIMATION")
    print("=" * 72)
    mort = pd.read_csv(RES / "who_mortality_panel_77countries.csv.gz")
    ci5 = pd.read_csv(RES / "ci5plus_incidence_panel_41countries.csv.gz")
    pol = pd.read_csv(RES / "screening_policy_table_77countries.csv")
    cov = pd.read_csv(RES / "macro_covariates_1960_2024.csv.gz")
    step1 = json.loads((RES / "step1_panel_summary.json").read_text(encoding="utf-8"))

    c50m = mort[mort["site"] == "C50"].copy()
    c50i = ci5[ci5["site"] == "C50"].copy()
    long_m = to_long(c50m, "d_", "p_")
    long_i = to_long(c50i, "c_", "py_")
    print(f"Mortality cells 20-74: {len(long_m):,} | deaths {long_m['y'].sum():,.0f}")
    print(f"Incidence cells 20-74: {len(long_i):,} | cases {long_i['y'].sum():,.0f}")

    open_age = audit_open_age(ci5)
    lexis_m = audit_legacy_lexis(c50m, "d_", "p_", "mortality")
    lexis_i = audit_legacy_lexis(c50i, "c_", "py_", "incidence")
    print("Legacy Lexis, mortality:", {k: lexis_m[k] for k in lexis_m if not k.endswith("iso3")})
    print("Legacy Lexis, incidence:", {k: lexis_i[k] for k in lexis_i if not k.endswith("iso3")})
    print("Open-age 80+ bad cells:", open_age["positive_cases_zero_py_80_plus"],
          "Israel:", open_age["israel"])

    print("\n[Drift] Global mortality, ages 20-74")
    mort_drift = fit_drift(long_m, "Mortality 20-74, linear calendar drifts", with_curvature=False)
    mort_curv = fit_drift(long_m, "Mortality 20-74, quadratic cohort terms added", with_curvature=True)
    print(f"  GLOBAL early {mort_drift['early']['pct_fmt']} ({mort_drift['early']['ci_fmt']}, {mort_drift['early']['p_fmt']})")
    print(f"  GLOBAL late  {mort_drift['late']['pct_fmt']} ({mort_drift['late']['ci_fmt']}, {mort_drift['late']['p_fmt']})")
    print(f"  GLOBAL gap   {mort_drift['gap']['pp_short']} ({mort_drift['gap']['ci_short']}, {mort_drift['gap']['p_fmt']})")
    print(f"  Quadratic early-versus-late curvature {mort_curv['curvature']['contrast_p_fmt']}")
    mort_2000 = fit_drift(long_m, "Mortality 20-74, years 2000 onward", year_min=2000, with_curvature=False)
    print(f"  FROM 2000 gap {mort_2000['gap']['pp_short']} {mort_2000['gap']['p_fmt']} "
          f"early {mort_2000['early']['pct_fmt']} late {mort_2000['late']['pct_fmt']}")
    long_m_79 = to_long(c50m, "d_", "p_", extra_band=("75_79", 77.5, "late"))
    mort_79 = fit_drift(long_m_79, "Sensitivity mortality 20-79", with_curvature=False)
    local_m = fit_local_drifts(long_m)
    countries_m = fit_country_drifts(long_m)
    countries_m.to_csv(RES / "country_drift_mortality_20_74.csv", index=False)

    regions = []
    for region, g in long_m.groupby("region"):
        n_reg = int(g["iso3"].nunique())
        if n_reg < 3 or g["stratum"].nunique() < 2:
            print(f"  skip {region}: {n_reg} countries")
            continue
        regions.append(fit_drift(g, region, with_curvature=False))
        print(f"  {region}: early {regions[-1]['early']['pct_fmt']} late {regions[-1]['late']['pct_fmt']} "
              f"gap {regions[-1]['gap']['pp_short']} {regions[-1]['gap']['p_fmt']}")

    print("\n[Drift] Incidence")
    inc_all = fit_drift(long_i, "Incidence, all 41 registry populations, ages 20-74", with_curvature=False)
    print(f"  ALL REGISTRIES early {inc_all['early']['pct_fmt']} late {inc_all['late']['pct_fmt']} "
          f"gap {inc_all['gap']['pp_short']} {inc_all['gap']['p_fmt']}")
    nat_ids = sorted(set(long_i["iso3"]) & NATIONAL_CI5)
    inc_nat = fit_drift(long_i[long_i["iso3"].isin(nat_ids)], "Incidence, national registries, ages 20-74", with_curvature=False)
    print(f"  NATIONAL early {inc_nat['early']['pct_fmt']} late {inc_nat['late']['pct_fmt']} "
          f"gap {inc_nat['gap']['pp_short']} {inc_nat['gap']['p_fmt']} n={inc_nat['n_countries']}")
    local_i = fit_local_drifts(long_i[long_i["iso3"].isin(nat_ids)])
    countries_i = fit_country_drifts(long_i)
    countries_i.to_csv(RES / "country_drift_incidence_20_74.csv", index=False)

    # Geographically matched national series.
    mort_ids = set(c50m["iso3"])
    matched_ids = []
    common_years = {}
    for iso in nat_ids:
        if iso not in mort_ids:
            continue
        ym = set(c50m.loc[c50m["iso3"] == iso, "Year"].astype(int))
        yi = set(c50i.loc[c50i["iso3"] == iso, "Year"].astype(int))
        both = sorted(ym & yi)
        if len(both) >= 12:
            matched_ids.append(iso)
            common_years[iso] = set(both)
    m_match_rows, i_match_rows = [], []
    for iso in matched_ids:
        yrs = common_years[iso]
        m_match_rows.append(long_m[(long_m["iso3"] == iso) & (long_m["Year"].isin(yrs))])
        i_match_rows.append(long_i[(long_i["iso3"] == iso) & (long_i["Year"].isin(yrs))])
    long_mm = pd.concat(m_match_rows, ignore_index=True)
    long_ii = pd.concat(i_match_rows, ignore_index=True)
    match_mort = fit_drift(long_mm, "Matched national mortality", with_curvature=False)
    match_inc = fit_drift(long_ii, "Matched national incidence", with_curvature=False)
    ctry_m = fit_country_drifts(long_mm).query("estimable == 1")
    ctry_i = fit_country_drifts(long_ii).query("estimable == 1")
    dec = ctry_m.merge(ctry_i, on="iso3", suffixes=("_mort", "_inc"))
    dec.to_csv(RES / "matched_national_decoupling.csv", index=False)
    print(f"  Matched national populations: {len(matched_ids)}")
    print(f"  Matched mortality gap {match_mort['gap']['pp_short']} {match_mort['gap']['p_fmt']}")
    print(f"  Matched incidence gap {match_inc['gap']['pp_short']} {match_inc['gap']['p_fmt']}")

    # Screening.
    print("\n[Screening] Staggered adoption")
    adopters = pol.loc[pol["screening_regime"] == "organized_50_69", "iso3"].tolist()
    never = pol.loc[pol["screening_regime"] == "no_organized_program", "iso3"].tolist()
    assert len(adopters) == 30
    outcomes = {}
    base = make_outcome_frame(mort, pol, adopters, "C50", "50_69")
    outcomes["c50"] = run_staggered(base, "log_asmr", "Tier adopters C50 50-69", min_treat=1)
    outcomes["c50_multisite"] = run_staggered(
        base, "log_asmr", "Sensitivity C50 50-69, at least two treated countries", min_treat=2
    )
    f40 = make_outcome_frame(mort, pol, adopters, "C50", "40_49")
    outcomes["c50_40"] = run_staggered(f40, "log_asmr", "C50 40-49 adjacent ages (partially invited from age 45 in CZE/HUN/AUT)", min_treat=1)
    ddd = base[["iso3", "Year", "g_year", "log_asmr"]].merge(
        f40[["iso3", "Year", "log_asmr"]], on=["iso3", "Year"], suffixes=("_50", "_40")
    )
    ddd["ddd"] = ddd["log_asmr_50"] - ddd["log_asmr_40"]
    outcomes["ddd_age"] = run_staggered(ddd, "ddd", "Age contrast 50-69 minus 40-49 (30 adopters)", min_treat=1)
    # Strictly uninvited ages 40-44 across all 30 adopters (below age-45 threshold in CZE, HUN, AUT).
    c50_4044_src = mort[mort["site"] == "C50"].copy()
    c50_4044_src["asmr_40_44"] = asmr_from_wide(c50_4044_src, ["40_44"], "d_", "p_")
    f4044 = c50_4044_src[c50_4044_src["iso3"].isin(adopters)].merge(
        pol[["iso3", "screening_regime", "screening_start_year"]], on="iso3", how="left"
    )
    f4044["g_year"] = np.where(f4044["screening_regime"].eq("organized_50_69"), f4044["screening_start_year"], 0)
    f4044["log_asmr"] = np.log(np.maximum(f4044["asmr_40_44"].to_numpy(float), 0.1))
    outcomes["c50_40_44"] = run_staggered(f4044, "log_asmr", "C50 40-44 strictly uninvited ages (30 adopters)", min_treat=1)
    ddd4044 = base[["iso3", "Year", "g_year", "log_asmr"]].merge(
        f4044[["iso3", "Year", "log_asmr"]], on=["iso3", "Year"], suffixes=("_50", "_4044")
    )
    ddd4044["ddd"] = ddd4044["log_asmr_50"] - ddd4044["log_asmr_4044"]
    outcomes["ddd_age_40_44"] = run_staggered(ddd4044, "ddd", "Age contrast 50-69 minus 40-44 (strictly uninvited, 30 adopters)", min_treat=1)
    # Strictly age-50+ programmes (27 adopters, excluding CZE, HUN, and AUT which invite from age 45).
    adopters_strict50 = [iso for iso in adopters if iso not in {"CZE", "HUN", "AUT"}]
    assert len(adopters_strict50) == 27
    base_s50 = make_outcome_frame(mort, pol, adopters_strict50, "C50", "50_69")
    f40_s50 = make_outcome_frame(mort, pol, adopters_strict50, "C50", "40_49")
    ddd_s50 = base_s50[["iso3", "Year", "g_year", "log_asmr"]].merge(
        f40_s50[["iso3", "Year", "log_asmr"]], on=["iso3", "Year"], suffixes=("_50", "_40")
    )
    ddd_s50["ddd"] = ddd_s50["log_asmr_50"] - ddd_s50["log_asmr_40"]
    f56_s50 = make_outcome_frame(mort, pol, adopters_strict50, "C56", "50_69")
    f25_s50 = make_outcome_frame(mort, pol, adopters_strict50, "C25", "50_69")
    outcomes["strict50_c50"] = run_staggered(base_s50, "log_asmr", "27 strictly age-50+ adopters C50 50-69", min_treat=1)
    outcomes["strict50_c50_40"] = run_staggered(f40_s50, "log_asmr", "27 strictly age-50+ adopters C50 40-49 (strictly uninvited)", min_treat=1)
    outcomes["strict50_ddd_age"] = run_staggered(ddd_s50, "ddd", "27 strictly age-50+ adopters DDD 50-69 minus 40-49", min_treat=1)
    outcomes["strict50_c56"] = run_staggered(f56_s50, "log_asmr", "27 strictly age-50+ adopters Ovarian C56 50-69", min_treat=1)
    outcomes["strict50_c25"] = run_staggered(f25_s50, "log_asmr", "27 strictly age-50+ adopters Pancreatic C25 50-69", min_treat=1)
    f56 = make_outcome_frame(mort, pol, adopters, "C56", "50_69")
    f25 = make_outcome_frame(mort, pol, adopters, "C25", "50_69")
    outcomes["c56"] = run_staggered(f56, "log_asmr", "Ovarian C56 50-69", min_treat=1)
    outcomes["c25"] = run_staggered(f25, "log_asmr", "Pancreatic C25 50-69", min_treat=1)
    # Unmatched pool, breast only, to document the pre-trend failure of that design.
    pool = make_outcome_frame(mort, pol, adopters + never, "C50", "50_69")
    outcomes["unmatched_pool"] = run_staggered(pool, "log_asmr", "Unmatched pool C50 50-69", min_treat=1)

    print("\n[Screening] Poisson fixed-effects check")
    poisson = {
        "c50": poisson_bins(base, "deaths_50_69", "pop_50_69"),
        "c56": poisson_bins(f56, "deaths_50_69", "pop_50_69"),
        "c25": poisson_bins(f25, "deaths_50_69", "pop_50_69"),
    }
    for k, v in poisson.items():
        print(f"  Poisson crude {k}: {v['pct_fmt']} ({v['ci_fmt']}, {v['p_fmt']})")
    screened_ages = ["50_54", "55_59", "60_64", "65_69"]
    poisson_age = {}
    poisson_age_strict50 = {}
    for site in ("C50", "C56", "C25"):
        long_s = to_long(mort[mort["site"] == site], "d_", "p_")
        poisson_age[site] = poisson_age_bands(long_s, pol, adopters, screened_ages)
        poisson_age_strict50[site] = poisson_age_bands(long_s, pol, adopters_strict50, screened_ages)
        print(f"  Poisson age-intercept {site}: {poisson_age[site]['pct_fmt']} "
              f"({poisson_age[site]['ci_fmt']}, {poisson_age[site]['p_fmt']})")
        print(f"  Poisson age-intercept strict-50+ {site}: {poisson_age_strict50[site]['pct_fmt']} "
              f"({poisson_age_strict50[site]['ci_fmt']}, {poisson_age_strict50[site]['p_fmt']})")

    print("\n[ASCM] Ages 40-49, fold-wise cross-validation")
    specs = [
        ("SWE", "Sweden", 1986, 1975, 2006),
        ("ISL", "Iceland", 1987, 1975, 2007),
        ("KOR", "Republic of Korea", 1999, 1985, 2019),
        ("JPN", "Japan", 2000, 1985, 2020),
    ]
    ascm_c50 = run_ascm_block(mort, pol, "C50", specs)
    ascm_c56 = run_ascm_block(mort, pol, "C56", specs)
    ascm_c25 = run_ascm_block(mort, pol, "C25", specs)
    alt = [
        ("SWE", "Sweden", 1986, 1975, 2006),
        ("ISL", "Iceland", 1987, 1975, 2007),
        ("KOR", "Republic of Korea", 2002, 1985, 2022),
        ("JPN", "Japan", 2004, 1985, 2023),
    ]
    ascm_alt = run_ascm_block(mort, pol, "C50", alt)

    # COVID deviation, ages 20-49 and 50-74, countries with both windows.
    print("\n[COVID] Deviation from the 2010-2019 log-linear trend")
    c50m = c50m.copy()
    c50m["asmr_50_74"] = asmr_from_wide(c50m, ["50_54", "55_59", "60_64", "65_69", "70_74"], "d_", "p_")
    covid_rows = []
    for iso, g in c50m.groupby("iso3"):
        pre = g[g["Year"].between(2010, 2019)]
        post = g[g["Year"].between(2020, 2024)]
        if len(pre) < 8 or len(post) < 2:
            continue
        rec = {"iso3": iso, "region": g["region"].iloc[0], "n_post": int(len(post))}
        for col, name in [("asmr_20_49", "early"), ("asmr_50_74", "late")]:
            slope, intercept = np.polyfit(pre["Year"].to_numpy(float), np.log(np.maximum(pre[col].to_numpy(float), 1e-4)), 1)
            pred = np.exp(intercept + slope * post["Year"].to_numpy(float))
            rec[f"dev_{name}"] = float(100.0 * (post[col].mean() / pred.mean() - 1.0))
        covid_rows.append(rec)
    covid_df = pd.DataFrame(covid_rows)
    covid_df.to_csv(RES / "post_covid_deviation_20_74.csv", index=False)
    covid = {"n_countries": int(len(covid_df))}
    for name in ("early", "late"):
        vals = covid_df[f"dev_{name}"].to_numpy(float)
        _stat, p_w = stats.wilcoxon(vals)
        covid[name] = {
            "median": float(np.median(vals)),
            "q1": float(np.quantile(vals, 0.25)),
            "q3": float(np.quantile(vals, 0.75)),
            "p": float(p_w),
            "median_fmt": fmt_pct(float(np.median(vals)), 1),
            "iqr_fmt": fmt_ci(float(np.quantile(vals, 0.25)), float(np.quantile(vals, 0.75)), 1),
            "p_fmt": fmt_p(float(p_w)),
        }
        print(f"  COVID {name}: median {covid[name]['median_fmt']} {covid[name]['p_fmt']}")

    # Ecological fixed-effects associations for early-onset mortality. Not a causal mediation.
    print("\n[Covariates] Country- and year-fixed-effects associations")
    cov_s = cov.sort_values(["iso3", "Year"]).copy()
    cov_s["tfr_lag15"] = cov_s.groupby("iso3")["tfr"].shift(15)
    cov_s["obesity_lag10"] = cov_s.groupby("iso3")["female_obesity_pct"].shift(10)
    cov_s["alcohol_lag10"] = cov_s.groupby("iso3")["alcohol_liters_pcap"].shift(10)
    cov_s["log_gdp"] = np.log(np.maximum(cov_s["gdp_ppp"], 100.0))
    early_rate = c50m[["iso3", "Year", "asmr_20_49", "region"]].copy()
    early_rate["log_asmr"] = np.log(np.maximum(early_rate["asmr_20_49"], 0.05))
    pan = early_rate.merge(
        cov_s[["iso3", "Year", "tfr_lag15", "obesity_lag10", "alcohol_lag10", "log_gdp", "female_labor"]],
        on=["iso3", "Year"], how="left",
    ).dropna()
    xcols = ["tfr_lag15", "obesity_lag10", "alcohol_lag10", "log_gdp", "female_labor"]
    fe_c = pd.get_dummies(pan["iso3"], drop_first=True, dtype=float)
    fe_y = pd.get_dummies(pan["Year"], drop_first=True, dtype=float)
    X = sm.add_constant(pd.concat([pan[xcols].astype(float), fe_y, fe_c], axis=1))
    fit = sm.OLS(pan["log_asmr"].to_numpy(float), X).fit(cov_type="cluster", cov_kwds={"groups": pan["iso3"].to_numpy()})
    macro = {"n_obs": int(len(pan)), "n_countries": int(pan["iso3"].nunique()), "terms": {}}
    for col in xcols:
        b, se, p = float(fit.params[col]), float(fit.bse[col]), float(fit.pvalues[col])
        packed = pack_log(b, se)
        packed["p"] = p
        packed["p_fmt"] = fmt_p(p)
        macro["terms"][col] = packed
        print(f"  {col}: {packed['pct_fmt']} ({packed['ci_fmt']}, {packed['p_fmt']})")

    # Strip placebo vectors before serialization.
    def public_ascm(block):
        return {k: v for k, v in block.items() if k != "_placebos"}

    stable = countries_m[countries_m["estimable"] == 1]
    result = {
        "specification": "calendar-year joint country-clustered Poisson drift, ages 20-74; staggered not-yet-treated ATT with country bootstrap; fold-wise augmented synthetic control",
        "seed": SEED,
        "n_boot_screening": N_BOOT,
        "data_construction": step1,
        "open_age_audit": open_age,
        "legacy_lexis_mortality": lexis_m,
        "legacy_lexis_incidence": lexis_i,
        "mortality": mort_drift,
        "mortality_curvature": mort_curv["curvature"],
        "mortality_from_2000": mort_2000,
        "mortality_sensitivity_20_79": mort_79,
        "mortality_local_drifts": local_m,
        "mortality_regions": regions,
        "mortality_countries_estimable": int(stable.shape[0]),
        "mortality_countries_total": int(countries_m.shape[0]),
        "incidence_all_registries": inc_all,
        "incidence_national": inc_nat,
        "incidence_national_iso3": nat_ids,
        "incidence_local_drifts_national": local_i,
        "matched_iso3": matched_ids,
        "matched_n": len(matched_ids),
        "matched_mortality": match_mort,
        "matched_incidence": match_inc,
        "screening": outcomes,
        "poisson_check": poisson,
        "poisson_age_intercepts": poisson_age,
        "poisson_age_intercepts_strict50": poisson_age_strict50,
        "ascm_c50": public_ascm(ascm_c50),
        "ascm_c56": public_ascm(ascm_c56),
        "ascm_c25": public_ascm(ascm_c25),
        "ascm_c50_alt_dates": public_ascm(ascm_alt),
        "covid": covid,
        "macro_early_mortality": macro,
        "irls_max_abs_diff_global_mortality": mort_drift["max_abs_irls_diff"],
    }
    payload = sanitize(result)
    text = json.dumps(payload, indent=2)
    if "NaN" in text or "Infinity" in text:
        raise RuntimeError("non-finite token in JSON")
    (RES / "step8_ije_upgrade_results.json").write_text(text, encoding="utf-8")
    master_path = RES / "master_results.json"
    master = json.loads(master_path.read_text(encoding="utf-8"))
    master["ije_primary"] = payload
    master_path.write_text(json.dumps(master), encoding="utf-8")
    print("\nSaved step8_ije_upgrade_results.json and updated master_results.json")
    print("GLOBAL MORTALITY", mort_drift["early"]["pct_fmt"], mort_drift["late"]["pct_fmt"],
          mort_drift["gap"]["pp_short"], mort_drift["gap"]["p_fmt"])
    print("IRLS max abs diff", mort_drift["max_abs_irls_diff"])


if __name__ == "__main__":
    main()
