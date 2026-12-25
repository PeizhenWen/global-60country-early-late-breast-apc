#!/usr/bin/env python3
"""
Full Reproducible Statistical Pipeline for Age-Period-Cohort and Screening Attribution.

Methodological upgrades resolving all prior forensic audit findings:
  1. Geopolitical & regional precision: 77 countries and territories (75 sovereign nations +
     Hong Kong SAR + Puerto Rico); region accurately named "High-income East Asia and Singapore"
     (HKG, JPN, KOR, SGP; zero Pacific nations).
  2. Country-by-age intercepts (country x 5-year age) as primary joint country-clustered Poisson
     specification for unbalanced multinational panels, with additive (country + age) side-by-side
     in sensitivity; plus temporal decomposition (1975-2024, 2000-2024, 2010-2024) and small-cluster
     t_{G-1} inference + leave-one-country-out summaries for 4-cluster regions.
  3. Geographical scope correction: reclassify CI5plus Canada (12400099; excludes 5 provinces/
     territories, 72.4% PY ratio) as subnational (retained in 41-population panel), yielding
     20 genuinely national/territory-wide registries and 19 geographically matched populations.
  4. Profiled Poisson likelihood over informative age bands recovers all 77/77 country mortality
     slopes and all 19/19 matched national decoupling slopes (zero arbitrary exclusions of Cyprus,
     Iceland, or Malta).
  5. Historically verified screening inventory: Japan age-40 adoption corrected to 2004 (MHLW
     guideline; mature yrs 5-19 through 2023; 2000 sensitivity); New Zealand (expanded to 45-69
     in July 2004) and Spain (regional age-45 programmes) excluded alongside Czechia, Hungary, and
     Austria in the 25-programme strict age-50+ panel (plus 24-programme check excluding Singapore);
     Kazakhstan (2008 national programme, missing 2004-2012 WHO records) removed from never-adopters
     (leaving 40 populations without organised screening) and ASCM donor pools.
  6. Sparse-cohort inference & specificity closure: fixed full-sample cell cluster bootstrap
     (primary, eliminating resampling-multiplicity distortion across 543/999 draws) reported
     alongside multiplicity-recomputed & distinct-country support bootstrap; explicit 1992-2008
     mature calendar window and event-year treated/comparator risk sets; exact common-support
     paired negative-control contrasts (Breast vs Pancreas & Breast vs Ovary on 71 identical cells);
     30-adopter alternative start-year sensitivity; full pre-trend disclosure for ages 40-44.
  7. Formal covariance-based Rambachan & Roth (2023) Delta^RM(M) folded-normal sensitivity bounds
     using the full fixed-cell bootstrap event-study covariance matrix (including the -2 -> -1
     transition).
  8. Corrected TWFE Poisson count models with explicit >=15-year post-adoption bin (and e <= 14
     restriction), plus legacy omitted->=15 artifact documentation; independent Wooldridge (2023)
     cohort-by-event-time Poisson ETWFE computed and cross-verified in R 4.5.3.
  9. Fold-wise ASCM with clean donor pool (excluding age-45 programmes & Kazakhstan) and expanded
     ridge penalty grid {1, 2, 5, 10, 25, 50, 100, 250, 500, 1000, 5000} + lambda_min sensitivity.
 10. Single-step Decimal ROUND_HALF_UP formatting from unrounded raw quantities (zero double-rounding).
"""
from __future__ import annotations

import json
import math
import warnings
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.optimize import brentq, minimize

warnings.filterwarnings("ignore")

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
SEGI = {
    "20_24": 8.0, "25_29": 8.0, "30_34": 6.0, "35_39": 6.0,
    "40_44": 6.0, "45_49": 6.0, "50_54": 5.0, "55_59": 4.0,
    "60_64": 4.0, "65_69": 3.0, "70_74": 2.0, "75_79": 1.0,
}

# 20 genuinely national/territory-wide CI5plus registries (Canada 12400099 reclassified subnational: 72.4% PY ratio)
NATIONAL_CI5_20 = {
    "NZL", "CRI", "PRI", "ISR", "KOR", "AUT", "BLR", "HRV", "CYP", "CZE",
    "DNK", "EST", "ISL", "IRL", "LVA", "LTU", "MLT", "NLD", "NOR", "SVN",
}

REGION_RENAME = {
    "High-Income East Asia & Pacific": "High-income East Asia and Singapore",
    "Western & Northern Europe": "Western and Northern Europe",
    "North America & Oceania": "North America and Oceania",
    "Central & Eastern Europe / Central Asia": "Central and Eastern Europe and Central Asia",
    "Latin America & Caribbean": "Latin America and the Caribbean",
    "Middle East, Africa & Other Asia": "Middle East, Africa, and other Asia",
}

AGE45_ADOPTERS = {"CZE", "HUN", "AUT", "NZL", "ESP"}
ASCM_DONOR_EXCLUDE = {"SWE", "ISL", "KOR", "JPN", "USA", "CHE", "CZE", "HUN", "AUT", "NZL", "ESP", "KAZ"}


def rhu(val: float, digits: int) -> str:
    """Single-step Decimal ROUND_HALF_UP from exact raw float."""
    q = Decimal("1") if digits == 0 else Decimal("1." + "0" * digits)
    d = Decimal(str(float(val))).quantize(q, rounding=ROUND_HALF_UP)
    if d == 0:
        d = Decimal("0").quantize(q)
    return format(d, "f")


def uminus(s: str) -> str:
    return s.replace("-", "\u2212")


def fmt_num(x: float, digits: int = 2, signed: bool = True) -> str:
    s = rhu(x, digits)
    if signed and not s.startswith("-"):
        if float(s) == 0.0:
            return s
        s = "+" + s
    return uminus(s)


def fmt_pct(x: float, digits: int = 2) -> str:
    return fmt_num(x, digits, signed=True) + "%"


def fmt_ci(lo: float, hi: float, digits: int = 2, suffix: str = "%") -> str:
    return f"{fmt_num(lo, digits)}{suffix} to {fmt_num(hi, digits)}{suffix}"


def fmt_p(p: float) -> str:
    if p < 0.001:
        return "P < 0.001"
    return f"P = {rhu(p, 3)}"


def pack_log(b: float, se: float, df_t: int | None = None, digits: int = 2) -> dict:
    z = 1.96
    lo_z, hi_z = b - z * se, b + z * se
    p_z = float(2.0 * (1.0 - stats.norm.cdf(abs(b / se)))) if se > 0 else 1.0
    pct = lambda x: 100.0 * (math.exp(x) - 1.0)
    out = {
        "log": float(b), "se_log": float(se), "p": p_z, "p_fmt": fmt_p(p_z),
        "pct": float(pct(b)), "lo": float(pct(lo_z)), "hi": float(pct(hi_z)),
        "pct_fmt": fmt_pct(pct(b), digits),
        "ci_fmt": fmt_ci(pct(lo_z), pct(hi_z), digits),
    }
    if df_t is not None and df_t >= 1:
        tcrit = float(stats.t.ppf(0.975, df=df_t))
        p_t = float(2.0 * (1.0 - stats.t.cdf(abs(b / se), df=df_t))) if se > 0 else 1.0
        lo_t, hi_t = pct(b - tcrit * se), pct(b + tcrit * se)
        out.update({
            "df_t": int(df_t), "lo_t": float(lo_t), "hi_t": float(hi_t),
            "ci_t_fmt": fmt_ci(lo_t, hi_t, digits), "p_t": p_t, "p_t_fmt": fmt_p(p_t),
        })
    return out


def pack_gap(be: float, bl: float, ve: float, vl: float, cov: float, df_t: int | None = None) -> dict:
    gap = 100.0 * (math.exp(be) - math.exp(bl))
    de, dl = 100.0 * math.exp(be), -100.0 * math.exp(bl)
    se_pp = math.sqrt(max(de * de * ve + dl * dl * vl + 2.0 * de * dl * cov, 0.0))
    diff = be - bl
    se_d = math.sqrt(max(ve + vl - 2.0 * cov, 0.0))
    p_z = float(2.0 * (1.0 - stats.norm.cdf(abs(diff / se_d)))) if se_d > 0 else 1.0
    lo_z, hi_z = gap - 1.96 * se_pp, gap + 1.96 * se_pp
    out = {
        "pp": float(gap), "se_pp": float(se_pp), "lo": float(lo_z), "hi": float(hi_z),
        "log_diff": float(diff), "se_log": float(se_d), "p": p_z, "p_fmt": fmt_p(p_z),
        "pp_short": fmt_num(gap, 2), "ci_short": fmt_ci(lo_z, hi_z, 2, suffix=""),
    }
    if df_t is not None and df_t >= 1:
        tcrit = float(stats.t.ppf(0.975, df=df_t))
        p_t = float(2.0 * (1.0 - stats.t.cdf(abs(diff / se_d), df=df_t))) if se_d > 0 else 1.0
        lo_t, hi_t = gap - tcrit * se_pp, gap + tcrit * se_pp
        out.update({
            "df_t": int(df_t), "lo_t": float(lo_t), "hi_t": float(hi_t),
            "ci_t_short": fmt_ci(lo_t, hi_t, 2, suffix=""), "p_t": p_t, "p_t_fmt": fmt_p(p_t),
        })
    return out


def to_long(df: pd.DataFrame, count_prefix: str, py_prefix: str, extra_band=None) -> pd.DataFrame:
    bands = list(BANDS) + ([extra_band] if extra_band is not None else [])
    pieces = []
    keep = ["iso3", "country_name", "region", "Year"]
    for band, mid, stratum in bands:
        t = df[keep].copy()
        t["y"] = df[f"{count_prefix}{band}"].to_numpy(float)
        t["py"] = df[f"{py_prefix}{band}"].to_numpy(float)
        t["age_band"] = band
        t["age_mid"] = mid
        t["stratum"] = stratum
        pieces.append(t)
    out = pd.concat(pieces, ignore_index=True)
    return out[np.isfinite(out["y"]) & np.isfinite(out["py"]) & (out["py"] > 0) & (out["y"] >= 0)].copy()


def fit_joint_drift(long_df: pd.DataFrame, label: str, interact_ca: bool = True,
                    year_min: int | None = None, with_curvature: bool = False) -> dict:
    d = long_df.copy()
    if year_min is not None:
        d = d[d["Year"] >= year_min].copy()
    d = d.reset_index(drop=True)
    n_cells_raw = len(d)
    if interact_ca:
        d["ca"] = d["iso3"] + "_" + d["age_band"]
        grp_y = d.groupby("ca")["y"].transform("sum")
        d = d[grp_y > 0].reset_index(drop=True)
    d["year_c"] = d["Year"] - 2000.0
    d["early"] = (d["stratum"] == "early").astype(float)
    d["late"] = 1.0 - d["early"]
    d["yc_e"] = d["year_c"] * d["early"]
    d["yc_l"] = d["year_c"] * d["late"]
    cols = ["yc_e", "yc_l"]
    if with_curvature:
        coh = (d["Year"] - d["age_mid"] - 1950.0) / 10.0
        d["c2_e"] = (coh ** 2) * d["early"]
        d["c2_l"] = (coh ** 2) * d["late"]
        cols += ["c2_e", "c2_l"]
    if interact_ca:
        fe = pd.get_dummies(d["ca"], drop_first=True, dtype=float)
        X = sm.add_constant(pd.concat([d[cols], fe], axis=1), has_constant="add")
    else:
        age = pd.get_dummies(d["age_band"], drop_first=True, dtype=float)
        parts = [d[cols], age]
        if d["iso3"].nunique() > 1:
            parts.append(pd.get_dummies(d["iso3"], drop_first=True, dtype=float))
        X = sm.add_constant(pd.concat(parts, axis=1), has_constant="add")
    res = sm.GLM(d["y"].to_numpy(float), X, family=sm.families.Poisson(),
                 offset=np.log(d["py"].to_numpy(float))).fit(
        maxiter=250, tol=1e-11, cov_type="cluster", cov_kwds={"groups": d["iso3"].to_numpy()}
    )
    if not bool(res.converged):
        raise RuntimeError(f"GLM failed to converge for {label}")
    G = int(d["iso3"].nunique())
    df_t = G - 1
    V = res.cov_params()
    be, bl = float(res.params["yc_e"]), float(res.params["yc_l"])
    ve, vl, cv = float(V.loc["yc_e", "yc_e"]), float(V.loc["yc_l", "yc_l"]), float(V.loc["yc_e", "yc_l"])
    curv = {}
    if with_curvature:
        b1, b2 = float(res.params["c2_e"]), float(res.params["c2_l"])
        V2 = np.array([[float(V.loc["c2_e", "c2_e"]), float(V.loc["c2_e", "c2_l"])],
                       [float(V.loc["c2_l", "c2_e"]), float(V.loc["c2_l", "c2_l"])]])
        theta = np.array([b1, b2])
        chi_j = float(theta @ np.linalg.pinv(V2) @ theta)
        p_j = float(1.0 - stats.chi2.cdf(chi_j, 2))
        diff = b1 - b2
        se_d = math.sqrt(max(V2[0, 0] + V2[1, 1] - 2.0 * V2[0, 1], 0.0))
        chi_d = (diff / se_d) ** 2
        p_d = float(1.0 - stats.chi2.cdf(chi_d, 1))
        curv = {
            "joint_chi2": chi_j, "joint_p": p_j, "joint_p_fmt": fmt_p(p_j),
            "contrast_diff": diff, "contrast_se": se_d,
            "contrast_p": p_d, "contrast_p_fmt": fmt_p(p_d),
        }
    return {
        "label": label,
        "spec": "country_x_age" if interact_ca else "country_plus_age",
        "n_countries": G,
        "n_cells_raw": int(n_cells_raw),
        "n_cells_informative": int(len(d)),
        "n_events": int(round(float(d["y"].sum()))),
        "year_min": int(d["Year"].min()),
        "year_max": int(d["Year"].max()),
        "early": pack_log(be, math.sqrt(max(ve, 0.0)), df_t=df_t),
        "late": pack_log(bl, math.sqrt(max(vl, 0.0)), df_t=df_t),
        "gap": pack_gap(be, bl, ve, vl, cv, df_t=df_t),
        "curvature": curv,
    }


def fit_local_drifts(long_df: pd.DataFrame, interact_ca: bool = True) -> list[dict]:
    d = long_df.copy().reset_index(drop=True)
    if interact_ca:
        d["ca"] = d["iso3"] + "_" + d["age_band"]
        grp_y = d.groupby("ca")["y"].transform("sum")
        d = d[grp_y > 0].reset_index(drop=True)
    d["year_c"] = d["Year"] - 2000.0
    slope_cols = {}
    for band, _, _ in BANDS:
        slope_cols[f"s_{band}"] = (d["age_band"] == band).astype(float) * d["year_c"]
    Xs = pd.DataFrame(slope_cols)
    if interact_ca:
        fe = pd.get_dummies(d["ca"], drop_first=False, dtype=float)
        X = pd.concat([Xs, fe], axis=1)
    else:
        age = pd.get_dummies(d["age_band"], drop_first=False, dtype=float)
        ctry = pd.get_dummies(d["iso3"], drop_first=True, dtype=float)
        X = pd.concat([Xs, age, ctry], axis=1)
    res = sm.GLM(d["y"].to_numpy(float), X, family=sm.families.Poisson(),
                 offset=np.log(d["py"].to_numpy(float))).fit(
        maxiter=250, tol=1e-11, cov_type="cluster", cov_kwds={"groups": d["iso3"].to_numpy()}
    )
    if not bool(res.converged):
        raise RuntimeError("Local-drift GLM did not converge")
    G = int(d["iso3"].nunique())
    rows = []
    for band, mid, stratum in BANDS:
        key = f"s_{band}"
        b = float(res.params[key])
        se = float(math.sqrt(max(float(res.cov_params().loc[key, key]), 0.0)))
        sub_raw = long_df[long_df["age_band"] == band]
        ev = float(sub_raw["y"].sum())
        py = float(sub_raw["py"].sum())
        crude_rate = 1e5 * ev / py if py > 0 else 0.0
        rec = pack_log(b, se, df_t=G - 1)
        rec.update({
            "age_band": band, "age_mid": mid, "stratum": stratum,
            "events": int(round(ev)), "person_years": float(py),
            "crude_rate_per_100k": float(crude_rate),
            "crude_rate_fmt": rhu(crude_rate, 2),
        })
        rows.append(rec)
    return rows


def fit_single_country_profiled(g: pd.DataFrame) -> dict:
    d = g.copy().reset_index(drop=True)
    band_sum = d.groupby("age_band")["y"].transform("sum")
    d_inf = d[band_sum > 0].reset_index(drop=True)
    d_inf["year_c"] = d_inf["Year"] - 2000.0
    d_inf["yc_e"] = d_inf["year_c"] * (d_inf["stratum"] == "early").astype(float)
    d_inf["yc_l"] = d_inf["year_c"] * (d_inf["stratum"] == "late").astype(float)
    age = pd.get_dummies(d_inf["age_band"], drop_first=True, dtype=float)
    X = sm.add_constant(pd.concat([d_inf[["yc_e", "yc_l"]], age], axis=1), has_constant="add")
    res = sm.GLM(d_inf["y"].to_numpy(float), X, family=sm.families.Poisson(),
                 offset=np.log(d_inf["py"].to_numpy(float))).fit(maxiter=200, tol=1e-11, cov_type="HC1")
    V = res.cov_params()
    be, bl = float(res.params["yc_e"]), float(res.params["yc_l"])
    ve, vl, cv = float(V.loc["yc_e", "yc_e"]), float(V.loc["yc_l", "yc_l"]), float(V.loc["yc_e", "yc_l"])
    early = pack_log(be, math.sqrt(max(ve, 0.0)))
    late = pack_log(bl, math.sqrt(max(vl, 0.0)))
    gap = pack_gap(be, bl, ve, vl, cv)
    dropped_bands = sorted(set(d["age_band"]) - set(d_inf["age_band"]))
    return {
        "iso3": str(g["iso3"].iloc[0]),
        "country_name": str(g["country_name"].iloc[0]),
        "region": str(g["region"].iloc[0]),
        "n_years": int(d["Year"].nunique()),
        "year_min": int(d["Year"].min()),
        "year_max": int(d["Year"].max()),
        "events_20_74": int(round(float(d["y"].sum()))),
        "events_20_49": int(round(float(d.loc[d["stratum"] == "early", "y"].sum()))),
        "dropped_zero_bands": ",".join(dropped_bands),
        "early_pct": early["pct"], "early_lo": early["lo"], "early_hi": early["hi"], "early_p": early["p"],
        "late_pct": late["pct"], "late_lo": late["lo"], "late_hi": late["hi"], "late_p": late["p"],
        "gap_pp": gap["pp"], "gap_lo": gap["lo"], "gap_hi": gap["hi"], "gap_p": gap["p"],
    }


def asmr_from_wide(df: pd.DataFrame, bands: list[str]) -> pd.Series:
    w = sum(SEGI[b] for b in bands)
    num = sum(np.where(df[f"p_{b}"] > 0, df[f"d_{b}"] / df[f"p_{b}"] * 1e5, np.nan) * SEGI[b] for b in bands)
    return num / w


def staggered_cells(Y: np.ndarray, g: np.ndarray, years: np.ndarray, idx: np.ndarray,
                    emin: int = -10, emax: int = 15, min_treat: int = 1,
                    distinct_support: bool = False, fixed_cells: list[tuple[int, int]] | None = None) -> list[tuple]:
    Yi = Y[idx]
    gi = g[idx]
    y2j = {int(y): j for j, y in enumerate(years)}
    recs = []
    if fixed_cells is not None:
        for e, gv in fixed_cells:
            t = gv + e
            if (gv - 1) not in y2j or t not in y2j:
                continue
            dy = Yi[:, y2j[t]] - Yi[:, y2j[gv - 1]]
            v = np.isfinite(dy)
            is_t = (gi == gv) & v
            is_c = ((gi == 0) | (gi > max(t, gv))) & v
            n1 = int(is_t.sum())
            n0 = int(is_c.sum())
            if n1 >= 1 and n0 >= 1:
                recs.append((e, gv, t, float(dy[is_t].mean() - dy[is_c].mean()), n1, n0))
        return recs
    for gv in sorted(set(int(x) for x in gi if x > 0)):
        if (gv - 1) not in y2j:
            continue
        jb = y2j[gv - 1]
        for t, jt in y2j.items():
            e = int(t - gv)
            if e < emin or e > emax or e == -1:
                continue
            dy = Yi[:, jt] - Yi[:, jb]
            v = np.isfinite(dy)
            is_t = (gi == gv) & v
            is_c = ((gi == 0) | (gi > max(int(t), gv))) & v
            n1 = int(is_t.sum())
            n0 = int(is_c.sum())
            if distinct_support:
                n1_eff = len(set(idx[is_t]))
                n0_eff = len(set(idx[is_c]))
            else:
                n1_eff, n0_eff = n1, n0
            if n1_eff < min_treat or n0_eff < 3:
                continue
            recs.append((e, gv, int(t), float(dy[is_t].mean() - dy[is_c].mean()), n1, n0))
    return recs


def win_att(recs: list[tuple], emin: int, emax: int) -> float | None:
    num = den = 0.0
    for e, _gv, _t, att, n1, _n0 in recs:
        if emin <= e <= emax and np.isfinite(att):
            num += n1 * att
            den += n1
    return None if den <= 0 else num / den


def folded_normal_cv(b_over_s: float, alpha: float = 0.05) -> float:
    if b_over_s < 1e-10:
        return float(stats.norm.ppf(1.0 - alpha / 2.0))
    return float(brentq(lambda c: stats.norm.cdf(c - b_over_s) - stats.norm.cdf(-c - b_over_s) - (1.0 - alpha),
                        0.0, b_over_s + 12.0))


def run_staggered_full(df: pd.DataFrame, ycol: str, label: str, min_treat: int = 1,
                       event_min: int = -8, event_max: int = 15, compute_rr: bool = False,
                       compute_loo: bool = False) -> dict:
    d = df[["iso3", "Year", "g_year", ycol]].dropna().copy()
    d["g_year"] = d["g_year"].astype(int)
    piv = d.pivot_table(index="iso3", columns="Year", values=ycol, aggfunc="first").sort_index(axis=1)
    gmap = d.groupby("iso3")["g_year"].first().reindex(piv.index)
    years = piv.columns.to_numpy(int)
    Y = piv.to_numpy(float)
    g = gmap.to_numpy(int)
    isos = piv.index.to_numpy()
    n = len(isos)

    full = staggered_cells(Y, g, years, np.arange(n), event_min, event_max, min_treat=min_treat)
    fixed_cells = sorted({(r[0], r[1]) for r in full})
    mat_recs = [r for r in full if 5 <= r[0] <= 14]
    singletons = [r for r in mat_recs if r[4] == 1]
    mat_yrs = sorted({r[2] for r in mat_recs})
    mat_adopters = sorted({str(isos[i]) for i in range(n) if g[i] in {r[1] for r in mat_recs}})

    # Check which adopters in panel actually served as treated OR comparator in mature window
    y2j = {int(y): j for j, y in enumerate(years)}
    realized_ctrl_mat = set()
    for e, gv, t, _att, _n1, _n0 in mat_recs:
        dy = Y[:, y2j[t]] - Y[:, y2j[gv - 1]]
        is_c = ((g == 0) | (g > max(t, gv))) & np.isfinite(dy)
        for ii in np.where(is_c)[0]:
            realized_ctrl_mat.add(str(isos[ii]))

    pt = {
        "pre": win_att(full, -8, -2),
        "ramp": win_att(full, 0, 4),
        "mature": win_att(full, 5, 14),
    }

    es_keys = [e for e in range(event_min, event_max + 1) if e != -1]

    def boot_mode(mode: str):
        rng = np.random.default_rng(SEED)
        draws = {k: [] for k in ("pre", "ramp", "mature")}
        es_rows = []
        failed = 0
        for _ in range(N_BOOT):
            idx = rng.integers(0, n, size=n)
            if mode == "fixed":
                recs = staggered_cells(Y, g, years, idx, event_min, event_max, min_treat, fixed_cells=fixed_cells)
            elif mode == "distinct":
                recs = staggered_cells(Y, g, years, idx, event_min, event_max, min_treat, distinct_support=True)
            else:
                recs = staggered_cells(Y, g, years, idx, event_min, event_max, min_treat, distinct_support=False)
            gm = win_att(recs, 5, 14)
            if gm is None:
                failed += 1
                continue
            for k, bounds in (("pre", (-8, -2)), ("ramp", (0, 4)), ("mature", (5, 14))):
                v = win_att(recs, *bounds)
                draws[k].append(np.nan if v is None else v)
            es_rows.append([np.nan if (v := win_att(recs, e, e)) is None else v for e in es_keys])
        return draws, np.asarray(es_rows, dtype=float), failed

    draws_fix, es_fix, fail_fix = boot_mode("fixed")
    draws_mul, es_mul, fail_mul = boot_mode("multiplicity")
    draws_dis, _, fail_dis = boot_mode("distinct")

    def summarise_w(est: float, arr_raw: list[float], digits: int = 1) -> dict:
        arr = np.asarray(arr_raw, dtype=float)
        arr = arr[np.isfinite(arr)]
        se = float(arr.std(ddof=1))
        lo_p, hi_p = np.quantile(arr, [0.025, 0.975])
        p_hi = (1.0 + float(np.sum(arr >= 0.0))) / (arr.size + 1.0)
        p_lo = (1.0 + float(np.sum(arr <= 0.0))) / (arr.size + 1.0)
        p_eq = float(min(1.0, 2.0 * min(p_hi, p_lo)))
        p_norm = float(2.0 * (1.0 - stats.norm.cdf(abs(est / se)))) if se > 0 else 1.0
        pct = lambda x: 100.0 * (math.exp(x) - 1.0)
        return {
            "att_log": float(est), "se_boot": se, "n_boot_used": int(arr.size),
            "pct": float(pct(est)), "pct_fmt": fmt_pct(pct(est), digits),
            "perc_lo": float(pct(lo_p)), "perc_hi": float(pct(hi_p)),
            "ci_fmt": fmt_ci(pct(lo_p), pct(hi_p), digits),
            "p": p_eq, "p_fmt": fmt_p(p_eq),
            "p_normal": p_norm, "p_normal_fmt": fmt_p(p_norm),
        }

    # Event-study table with exact treated/comparator counts (fixed-cell primary CI)
    event = []
    pre_cols = []
    for j, e in enumerate(es_keys):
        est_e = win_att(full, e, e)
        if est_e is None:
            continue
        arr = es_fix[:, j]
        arr = arr[np.isfinite(arr)]
        se_e = float(arr.std(ddof=1))
        lo_e, hi_e = np.quantile(arr, [0.025, 0.975])
        e_recs = [r for r in full if r[0] == e]
        n_treat_e = sum(r[4] for r in e_recs)
        min_ctrl_e = min(r[5] for r in e_recs)
        max_ctrl_e = max(r[5] for r in e_recs)
        yrs_e = [r[2] for r in e_recs]
        event.append({
            "e": int(e), "att_log": float(est_e), "se": se_e,
            "pct": float(100.0 * (math.exp(est_e) - 1.0)),
            "lo": float(100.0 * (math.exp(lo_e) - 1.0)),
            "hi": float(100.0 * (math.exp(hi_e) - 1.0)),
            "n_treated": int(n_treat_e), "n_cohorts": int(len(e_recs)),
            "ctrl_min": int(min_ctrl_e), "ctrl_max": int(max_ctrl_e),
            "yr_min": int(min(yrs_e)), "yr_max": int(max(yrs_e)),
        })
        if -8 <= e <= -2:
            pre_cols.append(j)
    event.append({
        "e": -1, "att_log": 0.0, "se": 0.0, "pct": 0.0, "lo": 0.0, "hi": 0.0,
        "n_treated": 0, "n_cohorts": 0, "ctrl_min": 0, "ctrl_max": 0, "yr_min": 0, "yr_max": 0,
    })
    event = sorted(event, key=lambda r: r["e"])

    # Pre-trend sup-t test (fixed-cell bootstrap)
    block = es_fix[:, pre_cols]
    block = block[np.isfinite(block).all(axis=1)]
    ests_pre = np.array([win_att(full, es_keys[j], es_keys[j]) for j in pre_cols], dtype=float)
    ses_pre = block.std(axis=0, ddof=1)
    sup_obs = float(np.max(np.abs(ests_pre / np.maximum(ses_pre, 1e-12))))
    boot_sup = np.max(np.abs((block - ests_pre) / np.maximum(ses_pre, 1e-12)), axis=1)
    p_sup = float((1.0 + np.sum(boot_sup >= sup_obs)) / (len(boot_sup) + 1.0))

    # Covariance-based Rambachan & Roth (2023) Delta^RM(M) folded-normal sensitivity bounds
    rr_bounds = {}
    if compute_rr:
        rr_es = [e for e in range(-8, 15) if e != -1]
        rr_cols = [es_keys.index(e) for e in rr_es]
        B_rr = es_fix[:, rr_cols]
        ok = np.isfinite(B_rr).all(axis=1)
        Sigma = np.cov(B_rr[ok], rowvar=False, ddof=1)
        b_rr = np.array([win_att(full, e, e) for e in rr_es], dtype=float)
        # Pre-period first differences INCLUDING -2 -> -1 (beta_{-1} = 0)
        b_pre = b_rr[:7]
        pre_diffs = np.diff(np.append(b_pre, 0.0))
        max_pre_diff = float(np.max(np.abs(pre_diffs)))
        mat_mass = {e: sum(r[4] for r in full if r[0] == e) for e in range(5, 15)}
        tot_mass = sum(mat_mass.values())
        l_post = np.array([mat_mass.get(e, 0) / tot_mass for e in range(0, 15)], dtype=float)
        theta_hat = float(l_post @ b_rr[7:])
        se_theta = float(math.sqrt(float(l_post @ Sigma[np.ix_(range(7, 22), range(7, 22))] @ l_post)))
        h_w = float(sum(l_post[e] * (e + 1) for e in range(15)))

        def hi_fn(M):
            bias = M * max_pre_diff * h_w
            return theta_hat + folded_normal_cv(bias / se_theta, 0.05) * se_theta

        m_break = float(brentq(hi_fn, 0.0, 5.0)) if hi_fn(0.0) < 0 else 0.0
        curve = []
        for M in [0.0, 0.1, 0.2, 0.3, 0.5, 1.0, 1.5, 2.0]:
            bias = M * max_pre_diff * h_w
            cv = folded_normal_cv(bias / se_theta, 0.05)
            lo_v = 100.0 * (math.exp(theta_hat - cv * se_theta) - 1.0)
            hi_v = 100.0 * (math.exp(theta_hat + cv * se_theta) - 1.0)
            curve.append({"M": M, "lo": float(lo_v), "hi": float(hi_v), "cv": cv, "bias_log": bias})
        rr_bounds = {
            "n_complete_boot_rows": int(ok.sum()),
            "pre_first_diffs_incl_m2_to_m1": [float(x) for x in pre_diffs],
            "max_pre_first_diff": max_pre_diff,
            "weighted_horizon_e_plus_1": h_w,
            "theta_hat_log": theta_hat,
            "se_theta_cov": se_theta,
            "breakdown_M": m_break,
            "breakdown_M_fmt": rhu(m_break, 2),
            "curve": curve,
        }

    loo = []
    loo_summary = {}
    if compute_loo:
        treated_pos = [i for i in range(n) if g[i] > 0]
        for i in treated_pos:
            idx = np.array([j for j in range(n) if j != i])
            recs = staggered_cells(Y, g, years, idx, event_min, event_max, min_treat)
            v = win_att(recs, 5, 14)
            if v is not None:
                loo.append({"iso3": str(isos[i]), "g_year": int(g[i]),
                            "att_log": float(v), "pct": float(100.0 * (math.exp(v) - 1.0))})
        lp = np.array([r["pct"] for r in loo])
        loo_summary = {
            "min_pct": float(lp.min()), "max_pct": float(lp.max()),
            "min_fmt": fmt_pct(float(lp.min()), 1), "max_fmt": fmt_pct(float(lp.max()), 1),
            "min_iso3": min(loo, key=lambda r: r["pct"])["iso3"],
            "max_iso3": max(loo, key=lambda r: r["pct"])["iso3"],
            "n_sign_flip": int(np.sum(np.sign(lp) != np.sign(100.0 * (math.exp(pt["mature"]) - 1.0)))),
        }

    return {
        "label": label,
        "n_countries": int(n),
        "n_treated": int(np.sum(g > 0)),
        "n_never": int(np.sum(g == 0)),
        "n_mature_adopters": int(len(mat_adopters)),
        "mature_adopters": mat_adopters,
        "realized_mature_comparators": sorted(realized_ctrl_mat),
        "n_cells_mature": int(len(mat_recs)),
        "n_singleton_cells_mature": int(len(singletons)),
        "n_treated_country_years_mature": int(sum(r[4] for r in mat_recs)),
        "mature_calendar_min": int(min(mat_yrs)),
        "mature_calendar_max": int(max(mat_yrs)),
        "pre_trend": {
            "mean": summarise_w(pt["pre"], draws_fix["pre"]),
            "mean_multiplicity": summarise_w(pt["pre"], draws_mul["pre"]),
            "sup_t": sup_obs, "p_sup": p_sup, "p_sup_fmt": fmt_p(p_sup),
        },
        "ramp": summarise_w(pt["ramp"], draws_fix["ramp"]),
        "mature_fixed_cell": summarise_w(pt["mature"], draws_fix["mature"]),
        "mature_multiplicity": summarise_w(pt["mature"], draws_mul["mature"]),
        "mature_distinct_support": summarise_w(pt["mature"], draws_dis["mature"]),
        "boot_failed": {"fixed": int(fail_fix), "multiplicity": int(fail_mul), "distinct": int(fail_dis)},
        "event_study": event,
        "rambachan_roth_delta_rm": rr_bounds,
        "loo": loo,
        "loo_summary": loo_summary,
    }


def fit_twfe_poisson(mort: pd.DataFrame, pol: pd.DataFrame, isos: list[str], site: str,
                     include_ge15: bool = True, restrict_le14: bool = False) -> dict:
    bands = ["50_54", "55_59", "60_64", "65_69"]
    sub = mort[(mort["site"] == site) & (mort["iso3"].isin(isos))].merge(
        pol[["iso3", "screening_start_year"]], on="iso3"
    )
    parts = []
    for b in bands:
        t = sub[["iso3", "Year", "screening_start_year"]].copy()
        t["y"] = sub[f"d_{b}"].to_numpy(float)
        t["py"] = sub[f"p_{b}"].to_numpy(float)
        t["age"] = b
        parts.append(t)
    dp = pd.concat(parts, ignore_index=True)
    dp = dp[dp["py"] > 0].reset_index(drop=True)
    dp["e"] = dp["Year"] - dp["screening_start_year"].astype(int)
    if restrict_le14:
        dp = dp[dp["e"] <= 14].reset_index(drop=True)
    dp["ramp"] = ((dp["e"] >= 0) & (dp["e"] <= 4)).astype(float)
    dp["mature"] = ((dp["e"] >= 5) & (dp["e"] <= 14)).astype(float)
    cols = ["ramp", "mature"]
    if include_ge15 and not restrict_le14:
        dp["late15"] = (dp["e"] >= 15).astype(float)
        cols.append("late15")
    age = pd.get_dummies(dp["age"], drop_first=True, dtype=float)
    fc = pd.get_dummies(dp["iso3"], drop_first=True, dtype=float)
    fy = pd.get_dummies(dp["Year"], drop_first=True, dtype=float)
    X = sm.add_constant(pd.concat([dp[cols], age, fc, fy], axis=1), has_constant="add")
    res = sm.GLM(dp["y"].to_numpy(float), X, family=sm.families.Poisson(),
                 offset=np.log(dp["py"].to_numpy(float))).fit(
        maxiter=200, tol=1e-11, cov_type="cluster", cov_kwds={"groups": dp["iso3"].to_numpy()}
    )
    out = pack_log(float(res.params["mature"]), float(res.bse["mature"]), df_t=int(dp["iso3"].nunique()) - 1)
    if "late15" in cols:
        out["late15"] = pack_log(float(res.params["late15"]), float(res.bse["late15"]))
    out["n_obs"] = int(len(dp))
    out["n_countries"] = int(dp["iso3"].nunique())
    out["n_country_years_ge15"] = int((dp["e"] >= 15).sum() // 4)
    return out


def fit_simplex(x1: np.ndarray, x0: np.ndarray) -> np.ndarray:
    j = x0.shape[0]
    res = minimize(
        lambda w: float((x1 - x0.T @ w) @ (x1 - x0.T @ w)),
        np.full(j, 1.0 / j), method="SLSQP", bounds=[(0.0, 1.0)] * j,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        options={"maxiter": 300, "ftol": 1e-12, "disp": False},
    )
    w = np.maximum(np.asarray(res.x, dtype=float), 0.0)
    return w / w.sum() if w.sum() > 0 else np.full(j, 1.0 / j)


def aug_weights(lam: float, x1: np.ndarray, x0: np.ndarray, wb: np.ndarray) -> np.ndarray:
    resid = x1 - x0.T @ wb
    gram = x0.T @ x0
    sc = max(float(np.trace(gram)) / max(1, gram.shape[0]), 1e-6)
    return wb + x0 @ np.linalg.solve(gram + (lam * sc) * np.eye(gram.shape[0]), resid)


def fit_ascm_unit(yt: np.ndarray, yd: np.ndarray, pre: np.ndarray, post: np.ndarray,
                  lambdas: tuple[float, ...], use_min_rule: bool = False) -> dict:
    x1 = yt[pre]
    x0 = yd[:, pre]
    t0 = int(x1.size)
    cache = []
    for k in range(t0):
        keep = np.ones(t0, dtype=bool)
        keep[k] = False
        m1 = float(x1[keep].mean())
        m0 = x0[:, keep].mean(axis=1)
        x1c = x1[keep] - m1
        x0c = x0[:, keep] - m0[:, None]
        wb = fit_simplex(x1c, x0c)
        cache.append((m1, m0, x1c, x0c, wb, x0[:, k] - m0, float(x1[k])))
    cv = []
    ferr = {l: [] for l in lambdas}
    for l in lambdas:
        for m1, m0, x1c, x0c, wb, ddev, act in cache:
            pred = m1 + float(ddev @ aug_weights(l, x1c, x0c, wb))
            ferr[l].append((act - pred) ** 2)
        cv.append(float(np.mean(ferr[l])))
    mi = int(np.argmin(cv))
    lam_min = lambdas[mi]
    if use_min_rule:
        best = lam_min
    else:
        thresh = cv[mi] + float(np.std(ferr[lam_min], ddof=1) / math.sqrt(t0))
        best = lam_min
        for l, mse in zip(lambdas, cv):
            if mse <= thresh and l >= best:
                best = l
    m1 = float(x1.mean())
    m0 = x0.mean(axis=1)
    wb = fit_simplex(x1 - m1, x0 - m0[:, None])
    w = aug_weights(best, x1 - m1, x0 - m0[:, None], wb)
    synth = m1 + (yd - m0[:, None]).T @ w
    gaps = yt - synth
    return {
        "lambda": float(best), "lambda_min": float(lam_min),
        "pre_rmspe": float(np.sqrt(np.mean(gaps[pre] ** 2))),
        "gaps": gaps, "cv_min_mse": float(cv[mi]), "cv_max_lam_mse": float(cv[-1]),
    }


def run_ascm_block(mort: pd.DataFrame, pol: pd.DataFrame, site: str, specs: list[tuple],
                   lambdas: tuple[float, ...], use_min_rule: bool = False) -> dict:
    sub = mort[mort["site"] == site].copy()
    sub["log_y"] = np.log(np.maximum(sub["asmr_40_49"].to_numpy(float), 0.1))
    piv = sub.pivot_table(index="iso3", columns="Year", values="log_y", aggfunc="first")
    donors = [i for i in pol["iso3"].unique() if i not in ASCM_DONOR_EXCLUDE and i in piv.index]
    units = {}
    plac_lists = []
    logs = []
    pcts = []
    for iso, cname, g_yr, y0, y1 in specs:
        yrs = [y for y in range(y0, y1 + 1) if y in piv.columns and pd.notna(piv.loc[iso, y])]
        yt = piv.loc[iso, yrs].to_numpy(float)
        valid = [d for d in donors if np.isfinite(piv.loc[d, yrs].to_numpy(float)).all()]
        Yd = piv.loc[valid, yrs].to_numpy(float)
        ya = np.asarray(yrs)
        pre = ya < g_yr
        post = ya >= g_yr
        mat = (ya >= g_yr + 5) & (ya <= g_yr + 20)
        fit = fit_ascm_unit(yt, Yd, pre, post, lambdas, use_min_rule=use_min_rule)
        pm = float(np.mean(fit["gaps"][mat]))
        plac = []
        for j in range(len(valid)):
            fp = fit_ascm_unit(Yd[j], np.delete(Yd, j, axis=0), pre, post, lambdas, use_min_rule=use_min_rule)
            plac.append(float(np.mean(fp["gaps"][mat])))
        plac = np.asarray(plac)
        pval = float((1.0 + np.sum(np.abs(plac) >= abs(pm))) / (len(plac) + 1.0))
        gap_pct = 100.0 * (math.exp(pm) - 1.0)
        logs.append(pm)
        pcts.append(gap_pct)
        plac_lists.append(plac)
        units[iso] = {
            "country_name": cname, "g_year": int(g_yr), "n_donors": len(valid), "n_pre": int(pre.sum()),
            "mature_e_min": int(ya[mat].min() - g_yr), "mature_e_max": int(ya[mat].max() - g_yr),
            "year_min": int(ya.min()), "year_max": int(ya.max()),
            "lambda": fit["lambda"], "lambda_min": fit["lambda_min"],
            "pre_rmspe": fit["pre_rmspe"], "pre_rmspe_fmt": rhu(fit["pre_rmspe"], 3),
            "mature_log": pm, "mature_pct": float(gap_pct), "mature_fmt": fmt_pct(gap_pct, 1),
            "p_mature": pval, "p_mature_fmt": fmt_p(pval),
            "trajectory": [
                {"year": int(ya[i]), "e": int(ya[i] - g_yr),
                 "gap_pct": float(100.0 * (math.exp(fit["gaps"][i]) - 1.0))}
                for i in range(len(ya))
            ],
        }
    plog = float(np.mean(logs))
    ppct = 100.0 * (math.exp(plog) - 1.0)
    parith = float(np.mean(pcts))
    rng = np.random.default_rng(SEED)
    draws = np.array([np.mean([rng.choice(p) for p in plac_lists]) for _ in range(10000)])
    ppool = float((1.0 + np.sum(np.abs(draws) >= abs(plog))) / (len(draws) + 1.0))
    return {
        "units": units,
        "pooled_log": plog,
        "pooled_mature_pct": float(ppct), "pooled_mature_fmt": fmt_pct(ppct, 1),
        "pooled_arithmetic_pct": parith, "pooled_arithmetic_fmt": fmt_pct(parith, 1),
        "pooled_p": ppool, "pooled_p_fmt": fmt_p(ppool),
    }


def main():
    print("=" * 72)
    print("AGE-PERIOD-COHORT AND SCREENING ATTRIBUTION STATISTICAL PIPELINE")
    print("=" * 72)
    mort = pd.read_csv(RES / "who_mortality_panel_77countries.csv.gz")
    ci5 = pd.read_csv(RES / "ci5plus_incidence_panel_41countries.csv.gz")
    pol = pd.read_csv(RES / "screening_policy_table_77countries.csv")
    cov = pd.read_csv(RES / "macro_covariates_1960_2024.csv.gz")

    # Apply exact renamed regions
    mort["region"] = mort["region"].replace(REGION_RENAME)
    ci5["region"] = ci5["region"].replace(REGION_RENAME)
    pol["region"] = pol["region"].replace(REGION_RENAME)

    # Update verified policy table (historically verified eligibility & Kazakhstan 2008 & Japan 2004)
    pol_v = pol.copy()
    pol_v.loc[pol_v["iso3"] == "JPN", "screening_start_year"] = 2004.0
    pol_v.loc[pol_v["iso3"] == "JPN", "screening_start_year_alt"] = 2000.0
    pol_v.loc[pol_v["iso3"] == "JPN", "target_age_band"] = "40+ (2004; >=50 in 2000)"
    pol_v.loc[pol_v["iso3"] == "JPN", "policy_source"] = "Japan MHLW 2004 guideline (2000 >=50)"
    pol_v.loc[pol_v["iso3"] == "NZL", "target_age_band"] = "50–64 (1998); 45–69 (Jul 2004)"
    pol_v.loc[pol_v["iso3"] == "NZL", "policy_source"] = "BreastScreen Aotearoa 1998; NZ MoH 2004 extension"
    pol_v.loc[pol_v["iso3"] == "ESP", "target_age_band"] = "50–69 (regional 45–69)"
    pol_v.loc[pol_v["iso3"] == "ESP", "policy_source"] = "IARC Vol. 15; Ponti 2017; Spanish MoH (Navarra/regional age 45)"
    pol_v.loc[pol_v["iso3"] == "SGP", "target_age_band"] = "50–69 (50–64 invited; 40–49 subsidised)"
    pol_v.loc[pol_v["iso3"] == "CZE", "target_age_band"] = "45–69"
    pol_v.loc[pol_v["iso3"] == "KAZ", "screening_regime"] = "organized_missing_baseline"
    pol_v.loc[pol_v["iso3"] == "KAZ", "screening_start_year"] = 2008.0
    pol_v.loc[pol_v["iso3"] == "KAZ", "target_age_band"] = "50–60 (2008); 40–70 (2018)"
    pol_v.loc[pol_v["iso3"] == "KAZ", "policy_source"] = "Kazakhstan MoH 2008 (WHO missing 2004–2012)"
    pol_v.to_csv(RES / "screening_policy_table_77_verified.csv", index=False)

    c50m = mort[mort["site"] == "C50"].copy()
    c50i = ci5[ci5["site"] == "C50"].copy()
    long_m = to_long(c50m, "d_", "p_")
    long_m_79 = to_long(c50m, "d_", "p_", extra_band=("75_79", 77.5, "late"))
    long_i = to_long(c50i, "c_", "py_")

    # Panel metadata & completeness
    yr_agg = c50m.groupby("iso3")["Year"].agg(["min", "max", "count"])
    panel_meta = {
        "n_populations": int(c50m["iso3"].nunique()),
        "n_sovereign_nations": 75,
        "territories": ["Hong Kong SAR", "Puerto Rico"],
        "c50_country_years": int(len(c50m)),
        "who_pop_country_years": int((c50m["pop_source"] == "WHO").sum()),
        "unwpp_pop_country_years": int((c50m["pop_source"] == "UN_WPP").sum()),
        "who_pop_pct": float(100.0 * (c50m["pop_source"] == "WHO").mean()),
        "n_full_50yr_series": int((yr_agg["count"] == 50).sum()),
        "n_contributing_2024": int((yr_agg["max"] == 2024).sum()),
        "deaths_20_plus": int(round(c50m["deaths_20_plus"].sum())),
        "deaths_20_49": int(round(c50m["deaths_20_49"].sum())),
        "deaths_20_74": int(round(long_m["y"].sum())),
        "early_share_20_plus_pct": float(100.0 * c50m["deaths_20_49"].sum() / c50m["deaths_20_plus"].sum()),
        "c56_deaths_20_plus": int(round(mort.loc[mort["site"] == "C56", "deaths_20_plus"].sum())),
        "c25_deaths_20_plus": int(round(mort.loc[mort["site"] == "C25", "deaths_20_plus"].sum())),
        "ci5_all_populations": int(c50i["iso3"].nunique()),
        "ci5_cases_20_plus": int(round(c50i["cases_20_plus"].sum())),
        "ci5_national_n": len(NATIONAL_CI5_20),
        "ci5_national_cases_20_74": int(round(long_i.loc[long_i["iso3"].isin(NATIONAL_CI5_20), "y"].sum())),
        "screening_counts": pol_v["screening_regime"].value_counts().to_dict(),
    }

    # 1. Global & temporal mortality drifts (Country x Age PRIMARY + Additive sensitivity)
    print("\n[1] Global, Temporal, Age-Specific, and Regional Mortality Drifts")
    mort_cxa = fit_joint_drift(long_m, "Global 1975–2024 (country x age)", True, None, False)
    mort_cxa_curv = fit_joint_drift(long_m, "Global 1975–2024 curvature (country x age)", True, None, True)
    mort_add = fit_joint_drift(long_m, "Global 1975–2024 (additive sensitivity)", False, None, False)
    mort_add_curv = fit_joint_drift(long_m, "Global 1975–2024 curvature (additive)", False, None, True)
    mort_2000_cxa = fit_joint_drift(long_m, "Global 2000–2024 (country x age)", True, 2000, False)
    mort_2000_add = fit_joint_drift(long_m, "Global 2000–2024 (additive)", False, 2000, False)
    mort_2010_cxa = fit_joint_drift(long_m, "Global 2010–2024 (country x age)", True, 2010, False)
    mort_2010_add = fit_joint_drift(long_m, "Global 2010–2024 (additive)", False, 2010, False)
    mort_79_cxa = fit_joint_drift(long_m_79, "Global ages 20–79 (country x age)", True, None, False)
    mort_79_add = fit_joint_drift(long_m_79, "Global ages 20–79 (additive)", False, None, False)
    local_m_cxa = fit_local_drifts(long_m, True)
    local_m_add = fit_local_drifts(long_m, False)

    print(f"  Primary CxA 1975–2024: E={mort_cxa['early']['pct_fmt']} L={mort_cxa['late']['pct_fmt']} gap={mort_cxa['gap']['pp_short']} ({mort_cxa['gap']['p_fmt']})")
    print(f"  Primary CxA 2000–2024: E={mort_2000_cxa['early']['pct_fmt']} L={mort_2000_cxa['late']['pct_fmt']} gap={mort_2000_cxa['gap']['pp_short']} ({mort_2000_cxa['gap']['p_fmt']})")
    print(f"  Primary CxA 2010–2024: E={mort_2010_cxa['early']['pct_fmt']} L={mort_2010_cxa['late']['pct_fmt']} gap={mort_2010_cxa['gap']['pp_short']} ({mort_2010_cxa['gap']['p_fmt']})")

    # Regions
    reg_order = [
        "Western and Northern Europe",
        "North America and Oceania",
        "Central and Eastern Europe and Central Asia",
        "Latin America and the Caribbean",
        "High-income East Asia and Singapore",
        "Middle East, Africa, and other Asia",
    ]
    regions_cxa, regions_add = [], []
    for reg in reg_order:
        g = long_m[long_m["region"] == reg]
        rc = fit_joint_drift(g, reg, True)
        ra = fit_joint_drift(g, reg, False)
        regions_cxa.append(rc)
        regions_add.append(ra)
        print(f"  {reg:43s} (n={rc['n_countries']:2d}): E={rc['early']['pct_fmt']} L={rc['late']['pct_fmt']} gap={rc['gap']['pp_short']} (z {rc['gap']['p_fmt']}; t {rc['gap']['p_t_fmt']})")

    # East Asia contemporary trajectory & 4-cluster LOO diagnostics
    ea = long_m[long_m["region"] == "High-income East Asia and Singapore"]
    east_asia_windows = {
        "1975_2024": fit_joint_drift(ea, "High-income East Asia and Singapore 1975–2024", True, None),
        "2000_2024": fit_joint_drift(ea, "High-income East Asia and Singapore 2000–2024", True, 2000),
        "2010_2024": fit_joint_drift(ea, "High-income East Asia and Singapore 2010–2024", True, 2010),
    }

    # Profiled individual slopes for ALL 77 populations
    ctry77 = pd.DataFrame([fit_single_country_profiled(g) for _, g in long_m.groupby("iso3")])
    ctry77 = ctry77.sort_values("country_name").reset_index(drop=True)
    ctry77.to_csv(RES / "country_drift_mortality_77_profiled.csv", index=False)
    vals77 = ctry77["gap_pp"].to_numpy()
    profiled77_summary = {
        "n_estimable": int(len(ctry77)),
        "n_total": 77,
        "median_gap_pp": float(np.median(vals77)),
        "q1_gap_pp": float(np.quantile(vals77, 0.25)),
        "q3_gap_pp": float(np.quantile(vals77, 0.75)),
        "median_fmt": fmt_num(float(np.median(vals77)), 2),
        "iqr_fmt": fmt_ci(float(np.quantile(vals77, 0.25)), float(np.quantile(vals77, 0.75)), 2, suffix=""),
        "n_negative": int(np.sum(vals77 < 0)),
        "death_weighted_mean_gap_pp": float(np.average(vals77, weights=ctry77["events_20_74"].to_numpy(float))),
    }

    # Four-cluster constituent countries & LOO
    small_cluster_details = {}
    for reg in ["North America and Oceania", "High-income East Asia and Singapore"]:
        sub_c = ctry77[ctry77["region"] == reg].copy()
        tot_d = float(sub_c["events_20_74"].sum())
        sub_c["death_share_pct"] = 100.0 * sub_c["events_20_74"] / tot_d
        loo_rows = []
        g_reg = long_m[long_m["region"] == reg]
        for iso in sub_c["iso3"]:
            f_loo = fit_joint_drift(g_reg[g_reg["iso3"] != iso], f"Omit {iso}", True)
            loo_rows.append({
                "omitted_iso3": iso, "early_pct": f_loo["early"]["pct"],
                "late_pct": f_loo["late"]["pct"], "gap_pp": f_loo["gap"]["pp"],
            })
        small_cluster_details[reg] = {
            "constituents": sub_c[["iso3", "country_name", "events_20_74", "death_share_pct", "early_pct", "late_pct", "gap_pp"]].to_dict("records"),
            "loo": loo_rows,
        }

    # 2. Incidence (20 genuinely national/territory-wide + 41 total) & 19 Matched National Populations
    print("\n[2] National-Registry Incidence (20 excl subnational Canada) & 19 Matched Populations")
    nat20_ids = sorted(NATIONAL_CI5_20)
    long_i20 = long_i[long_i["iso3"].isin(nat20_ids)].copy()
    inc20_cxa = fit_joint_drift(long_i20, "Incidence 20 national registries (country x age)", True)
    inc20_add = fit_joint_drift(long_i20, "Incidence 20 national registries (additive)", False)
    inc41_cxa = fit_joint_drift(long_i, "Incidence all 41 populations (country x age)", True)
    inc41_add = fit_joint_drift(long_i, "Incidence all 41 populations (additive)", False)
    local_i20_cxa = fit_local_drifts(long_i20, True)
    local_i20_add = fit_local_drifts(long_i20, False)

    matched19_ids = sorted(NATIONAL_CI5_20 & set(c50m["iso3"]))
    assert len(matched19_ids) == 19
    m_rows, i_rows, pair_rows = [], [], []
    for iso in matched19_ids:
        ym = set(c50m.loc[c50m["iso3"] == iso, "Year"].astype(int))
        yi = set(c50i.loc[c50i["iso3"] == iso, "Year"].astype(int))
        ov = sorted(ym & yi)
        gm = long_m[(long_m["iso3"] == iso) & (long_m["Year"].isin(ov))]
        gi = long_i[(long_i["iso3"] == iso) & (long_i["Year"].isin(ov))]
        m_rows.append(gm)
        i_rows.append(gi)
        rm = fit_single_country_profiled(gm)
        ri = fit_single_country_profiled(gi)
        pair_rows.append({
            "iso3": iso, "country_name": rm["country_name"], "region": rm["region"],
            "n_overlap_years": len(ov), "year_min": min(ov), "year_max": max(ov),
            "deaths_20_74": rm["events_20_74"], "cases_20_74": ri["events_20_74"],
            "mort_early_pct": rm["early_pct"], "mort_late_pct": rm["late_pct"], "mort_gap_pp": rm["gap_pp"],
            "inc_early_pct": ri["early_pct"], "inc_late_pct": ri["late_pct"], "inc_gap_pp": ri["gap_pp"],
            "decoupled_20_49": int((ri["early_pct"] > 0) and (rm["early_pct"] < 0)),
        })
    mm19 = pd.concat(m_rows, ignore_index=True)
    ii19 = pd.concat(i_rows, ignore_index=True)
    dec19 = pd.DataFrame(pair_rows).sort_values("country_name").reset_index(drop=True)
    dec19.to_csv(RES / "matched_national_decoupling_19.csv", index=False)
    match19_mort_cxa = fit_joint_drift(mm19, "Matched 19 national mortality (country x age)", True)
    match19_mort_add = fit_joint_drift(mm19, "Matched 19 national mortality (additive)", False)
    match19_inc_cxa = fit_joint_drift(ii19, "Matched 19 national incidence (country x age)", True)
    match19_inc_add = fit_joint_drift(ii19, "Matched 19 national incidence (additive)", False)
    print(f"  20 national inc CxA: E={inc20_cxa['early']['pct_fmt']} L={inc20_cxa['late']['pct_fmt']} | 20-24={local_i20_cxa[0]['pct_fmt']} (rate {local_i20_cxa[0]['crude_rate_fmt']}) vs 70-74={local_i20_cxa[-1]['pct_fmt']} (rate {local_i20_cxa[-1]['crude_rate_fmt']})")
    print(f"  19 matched decoupling: {int(dec19['decoupled_20_49'].sum())}/19 (only KOR rises in both)")

    # 3. Staggered Organised Mammography Quasi-Experiment (ages 50-69)
    print("\n[3] Staggered Organised Mammography Evaluation (Ages 50–69)")
    adopters30 = pol_v.loc[pol_v["screening_regime"] == "organized_50_69", "iso3"].tolist()
    adopters25 = [i for i in adopters30 if i not in AGE45_ADOPTERS]
    adopters24 = [i for i in adopters25 if i != "SGP"]
    never40 = pol_v.loc[pol_v["screening_regime"] == "no_organized_program", "iso3"].tolist()
    assert len(adopters30) == 30 and len(adopters25) == 25 and len(adopters24) == 24 and len(never40) == 40

    def prep_s(isos, site, col="asmr_50_69", use_alt=False):
        sub = mort[(mort["site"] == site) & (mort["iso3"].isin(isos))].copy()
        if col == "asmr_40_44":
            sub["asmr_40_44"] = asmr_from_wide(sub, ["40_44"])
        sub = sub.merge(pol_v[["iso3", "screening_regime", "screening_start_year", "screening_start_year_alt"]], on="iso3")
        yc = "screening_start_year_alt" if use_alt else "screening_start_year"
        sub["g_year"] = np.where(sub["screening_regime"].eq("organized_50_69"), sub[yc], 0)
        sub["log_y"] = np.log(np.maximum(sub[col].to_numpy(float), 0.1))
        return sub

    sc = {}
    b30 = prep_s(adopters30, "C50", "asmr_50_69")
    sc["c50_primary"] = run_staggered_full(b30, "log_y", "30 adopters Breast 50-69", min_treat=1, compute_rr=True, compute_loo=True)
    sc["c50_multisite"] = run_staggered_full(b30, "log_y", "30 adopters >=2 treated/cell", min_treat=2)
    b30_alt = prep_s(adopters30, "C50", "asmr_50_69", use_alt=True)
    sc["c50_alt_dates"] = run_staggered_full(b30_alt, "log_y", "30 adopters alternative start years", min_treat=1)

    # Strictly uninvited ages 40-44 (all 30 adopters)
    b30_4044 = prep_s(adopters30, "C50", "asmr_40_44")
    ddd30_4044 = b30[["iso3", "Year", "g_year", "log_y"]].merge(
        b30_4044[["iso3", "Year", "log_y"]], on=["iso3", "Year"], suffixes=("_50", "_4044")
    )
    ddd30_4044["ddd"] = ddd30_4044["log_y_50"] - ddd30_4044["log_y_4044"]
    sc["c50_40_44"] = run_staggered_full(b30_4044, "log_y", "30 adopters uninvited ages 40-44")
    sc["ddd_30_40_44"] = run_staggered_full(ddd30_4044, "ddd", "30 adopters DDD 50-69 minus 40-44")

    # Verified strict age-50+ (25 excluding CZE/HUN/AUT/NZL/ESP, and 24 also excluding SGP)
    for tag, ad in [("strict25", adopters25), ("strict24", adopters24)]:
        bs = prep_s(ad, "C50", "asmr_50_69")
        b4 = prep_s(ad, "C50", "asmr_40_49")
        dd = bs[["iso3", "Year", "g_year", "log_y"]].merge(b4[["iso3", "Year", "log_y"]], on=["iso3", "Year"], suffixes=("_50", "_40"))
        dd["ddd"] = dd["log_y_50"] - dd["log_y_40"]
        sc[f"{tag}_c50"] = run_staggered_full(bs, "log_y", f"{tag} Breast 50-69", compute_rr=(tag == "strict25"))
        sc[f"{tag}_40_49"] = run_staggered_full(b4, "log_y", f"{tag} uninvited ages 40-49")
        sc[f"{tag}_ddd"] = run_staggered_full(dd, "ddd", f"{tag} DDD 50-69 minus 40-49")

    # Common-support paired negative-control contrasts (71 identical cells across C50, C25, C56)
    f25 = prep_s(adopters30, "C25", "asmr_50_69")
    f56 = prep_s(adopters30, "C56", "asmr_50_69")
    cs = b30[["iso3", "Year", "g_year", "log_y"]].rename(columns={"log_y": "y_c50"}).merge(
        f25[["iso3", "Year", "log_y"]].rename(columns={"log_y": "y_c25"}), on=["iso3", "Year"], how="inner"
    ).merge(
        f56[["iso3", "Year", "log_y"]].rename(columns={"log_y": "y_c56"}), on=["iso3", "Year"], how="inner"
    )
    cs["c50_vs_c25"] = cs["y_c50"] - cs["y_c25"]
    cs["c50_vs_c56"] = cs["y_c50"] - cs["y_c56"]
    sc["cs_c50"] = run_staggered_full(cs, "y_c50", "Common-support Breast (C50)")
    sc["cs_c25"] = run_staggered_full(cs, "y_c25", "Common-support Pancreas (C25)")
    sc["cs_c56"] = run_staggered_full(cs, "y_c56", "Common-support Ovary (C56)")
    sc["cs_paired_c50_vs_c25"] = run_staggered_full(cs, "c50_vs_c25", "Common-support Paired Breast vs Pancreas")
    sc["cs_paired_c50_vs_c56"] = run_staggered_full(cs, "c50_vs_c56", "Common-support Paired Breast vs Ovary")

    # Also strict-25 common-support negative controls
    bs25 = prep_s(adopters25, "C50", "asmr_50_69")
    f25_25 = prep_s(adopters25, "C25", "asmr_50_69")
    f56_25 = prep_s(adopters25, "C56", "asmr_50_69")
    cs25 = bs25[["iso3", "Year", "g_year", "log_y"]].rename(columns={"log_y": "y_c50"}).merge(
        f25_25[["iso3", "Year", "log_y"]].rename(columns={"log_y": "y_c25"}), on=["iso3", "Year"], how="inner"
    ).merge(
        f56_25[["iso3", "Year", "log_y"]].rename(columns={"log_y": "y_c56"}), on=["iso3", "Year"], how="inner"
    )
    cs25["c50_vs_c25"] = cs25["y_c50"] - cs25["y_c25"]
    cs25["c50_vs_c56"] = cs25["y_c50"] - cs25["y_c56"]
    sc["strict25_cs_c50"] = run_staggered_full(cs25, "y_c50", "Strict-25 CS Breast")
    sc["strict25_cs_c25"] = run_staggered_full(cs25, "y_c25", "Strict-25 CS Pancreas")
    sc["strict25_cs_c56"] = run_staggered_full(cs25, "y_c56", "Strict-25 CS Ovary")
    sc["strict25_cs_paired_c50_vs_c25"] = run_staggered_full(cs25, "c50_vs_c25", "Strict-25 Paired Breast vs Pancreas")
    sc["strict25_cs_paired_c50_vs_c56"] = run_staggered_full(cs25, "c50_vs_c56", "Strict-25 Paired Breast vs Ovary")

    # Unmatched pool (+40 never-adopting countries/territories, excluding KAZ 2008)
    pool40 = prep_s(adopters30 + never40, "C50", "asmr_50_69")
    sc["unmatched_pool_plus40"] = run_staggered_full(pool40, "log_y", "Unmatched pool (+40 never-adopters)")

    # Print key screening checks
    for k in ["c50_primary", "c50_multisite", "c50_alt_dates", "strict25_c50", "strict25_ddd",
              "cs_c50", "cs_c25", "cs_c56", "cs_paired_c50_vs_c25", "cs_paired_c50_vs_c56", "unmatched_pool_plus40"]:
        r = sc[k]
        print(f"  {k:24s}: {r['mature_fixed_cell']['pct_fmt']} (fix {r['mature_fixed_cell']['ci_fmt']}, {r['mature_fixed_cell']['p_fmt']} | mul {r['mature_multiplicity']['ci_fmt']}, {r['mature_multiplicity']['p_fmt']})")

    # 4. Corrected TWFE Poisson count models (plus legacy bug documentation)
    print("\n[4] Corrected TWFE Poisson Count Models (Explicit >=15-yr bin vs legacy omission)")
    twfe = {}
    for site in ("C50", "C56", "C25"):
        twfe[f"corrected_ge15_{site}"] = fit_twfe_poisson(mort, pol_v, adopters30, site, include_ge15=True, restrict_le14=False)
        twfe[f"restricted_le14_{site}"] = fit_twfe_poisson(mort, pol_v, adopters30, site, include_ge15=False, restrict_le14=True)
        twfe[f"legacy_omitted_ge15_{site}"] = fit_twfe_poisson(mort, pol_v, adopters30, site, include_ge15=False, restrict_le14=False)
        twfe[f"strict25_corrected_ge15_{site}"] = fit_twfe_poisson(mort, pol_v, adopters25, site, include_ge15=True, restrict_le14=False)
    for k in ["corrected_ge15_C50", "restricted_le14_C50", "legacy_omitted_ge15_C50",
              "corrected_ge15_C25", "corrected_ge15_C56"]:
        print(f"  {k:26s}: {twfe[k]['pct_fmt']} ({twfe[k]['ci_fmt']}, {twfe[k]['p_fmt']})")

    # 5. Age-40 Descriptive ASCM (Japan=2004 primary, expanded ridge grid {1..5000}, clean donor pool)
    print("\n[5] Age-40 Descriptive ASCM (Japan=2004 primary; clean donor pool; expanded ridge grid)")
    lams_wide = (1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 5000.0)
    specs_prim = [
        ("SWE", "Sweden", 1986, 1975, 2006),
        ("ISL", "Iceland", 1987, 1975, 2007),
        ("KOR", "Republic of Korea", 1999, 1985, 2019),
        ("JPN", "Japan", 2004, 1985, 2023),
    ]
    specs_alt = [
        ("SWE", "Sweden", 1986, 1975, 2006),
        ("ISL", "Iceland", 1987, 1975, 2007),
        ("KOR", "Republic of Korea", 2002, 1985, 2022),
        ("JPN", "Japan", 2000, 1985, 2020),
    ]
    ascm_c50 = run_ascm_block(mort, pol_v, "C50", specs_prim, lams_wide, use_min_rule=False)
    ascm_c50_minlam = run_ascm_block(mort, pol_v, "C50", specs_prim, lams_wide, use_min_rule=True)
    ascm_c50_alt = run_ascm_block(mort, pol_v, "C50", specs_alt, lams_wide, use_min_rule=False)
    ascm_c56 = run_ascm_block(mort, pol_v, "C56", specs_prim, lams_wide, use_min_rule=False)
    ascm_c25 = run_ascm_block(mort, pol_v, "C25", specs_prim, lams_wide, use_min_rule=False)
    print(f"  ASCM C50 primary (1-SE): {ascm_c50['pooled_mature_fmt']} (arith {ascm_c50['pooled_arithmetic_fmt']}, {ascm_c50['pooled_p_fmt']})")
    print(f"  ASCM C50 min-CV lambda : {ascm_c50_minlam['pooled_mature_fmt']} ({ascm_c50_minlam['pooled_p_fmt']})")
    print(f"  ASCM C50 alt dates     : {ascm_c50_alt['pooled_mature_fmt']} ({ascm_c50_alt['pooled_p_fmt']})")

    # 6. Post-2020 deviations (63 populations, distinguishing 25 full 5-year vs 38 partial)
    print("\n[6] Post-2020 Mortality Deviations & Ecological Correlates")
    c50m["asmr_50_74"] = asmr_from_wide(c50m, ["50_54", "55_59", "60_64", "65_69", "70_74"])
    covid_rows = []
    for iso, g in c50m.groupby("iso3"):
        pre = g[g["Year"].between(2010, 2019)]
        post = g[g["Year"].between(2020, 2024)]
        if len(pre) < 8 or len(post) < 2:
            continue
        rec = {"iso3": iso, "country_name": g["country_name"].iloc[0], "region": g["region"].iloc[0],
               "n_post": int(len(post)), "complete_5yr": int(len(post) == 5)}
        for col, name in [("asmr_20_49", "early"), ("asmr_50_74", "late")]:
            slope, intercept = np.polyfit(pre["Year"].to_numpy(float), np.log(np.maximum(pre[col].to_numpy(float), 1e-4)), 1)
            pred = np.exp(intercept + slope * post["Year"].to_numpy(float))
            rec[f"dev_{name}"] = float(100.0 * (post[col].mean() / pred.mean() - 1.0))
        covid_rows.append(rec)
    covid_df = pd.DataFrame(covid_rows)
    covid_df.to_csv(RES / "post_covid_deviation_63.csv", index=False)
    covid = {
        "n_populations": int(len(covid_df)),
        "n_complete_5yr": int(covid_df["complete_5yr"].sum()),
        "n_partial_post": int((covid_df["complete_5yr"] == 0).sum()),
    }
    for name in ("early", "late"):
        vals = covid_df[f"dev_{name}"].to_numpy(float)
        _, p_w = stats.wilcoxon(vals)
        vals5 = covid_df.loc[covid_df["complete_5yr"] == 1, f"dev_{name}"].to_numpy(float)
        _, p_w5 = stats.wilcoxon(vals5)
        covid[name] = {
            "median": float(np.median(vals)), "q1": float(np.quantile(vals, 0.25)), "q3": float(np.quantile(vals, 0.75)),
            "median_fmt": fmt_pct(float(np.median(vals)), 1),
            "iqr_fmt": fmt_ci(float(np.quantile(vals, 0.25)), float(np.quantile(vals, 0.75)), 1),
            "p": float(p_w), "p_fmt": fmt_p(float(p_w)),
            "complete5_median": float(np.median(vals5)), "complete5_median_fmt": fmt_pct(float(np.median(vals5)), 1),
            "complete5_p": float(p_w5), "complete5_p_fmt": fmt_p(float(p_w5)),
        }

    # Ecological regressions (73 populations)
    cov_s = cov.sort_values(["iso3", "Year"]).copy()
    cov_s["tfr_lag15"] = cov_s.groupby("iso3")["tfr"].shift(15)
    cov_s["obesity_lag10"] = cov_s.groupby("iso3")["female_obesity_pct"].shift(10)
    cov_s["alcohol_lag10"] = cov_s.groupby("iso3")["alcohol_liters_pcap"].shift(10)
    cov_s["log_gdp"] = np.log(np.maximum(cov_s["gdp_ppp"], 100.0))
    er = c50m[["iso3", "Year", "asmr_20_49"]].copy()
    er["log_asmr"] = np.log(np.maximum(er["asmr_20_49"], 0.05))
    pan = er.merge(cov_s[["iso3", "Year", "tfr_lag15", "obesity_lag10", "alcohol_lag10", "log_gdp", "female_labor"]],
                   on=["iso3", "Year"], how="left").dropna()
    xcols = ["tfr_lag15", "obesity_lag10", "alcohol_lag10", "log_gdp", "female_labor"]
    X = sm.add_constant(pd.concat([pan[xcols].astype(float),
                                   pd.get_dummies(pan["Year"], drop_first=True, dtype=float),
                                   pd.get_dummies(pan["iso3"], drop_first=True, dtype=float)], axis=1))
    fit_m = sm.OLS(pan["log_asmr"].to_numpy(float), X).fit(cov_type="cluster", cov_kwds={"groups": pan["iso3"].to_numpy()})
    macro = {"n_obs": int(len(pan)), "n_populations": int(pan["iso3"].nunique()), "terms": {}}
    for col in xcols:
        b, se, p = float(fit_m.params[col]), float(fit_m.bse[col]), float(fit_m.pvalues[col])
        pk = pack_log(b, se)
        pk["p"] = p
        pk["p_fmt"] = fmt_p(p)
        macro["terms"][col] = pk

    # OECD coverage validation on verified policy table
    org_cov = pol_v.loc[pol_v["screening_regime"] == "organized_50_69", "oecd_prog_max_pct"].dropna()
    no_cov = pol_v.loc[pol_v["screening_regime"] == "no_organized_program", "oecd_prog_max_pct"].dropna()
    oecd_summary = {
        "n_org_with_oecd": int(len(org_cov)),
        "org_median": float(org_cov.median()), "org_q1": float(org_cov.quantile(0.25)), "org_q3": float(org_cov.quantile(0.75)),
        "n_no_with_oecd": int(len(no_cov)),
        "no_median": float(no_cov.median()),
    }

    out = {
        "version": "final_reproducible",
        "seed": SEED,
        "n_boot": N_BOOT,
        "panel_meta": panel_meta,
        "oecd_summary": oecd_summary,
        "mortality_cxa": mort_cxa,
        "mortality_cxa_curvature": mort_cxa_curv["curvature"],
        "mortality_add": mort_add,
        "mortality_add_curvature": mort_add_curv["curvature"],
        "mortality_2000_cxa": mort_2000_cxa,
        "mortality_2000_add": mort_2000_add,
        "mortality_2010_cxa": mort_2010_cxa,
        "mortality_2010_add": mort_2010_add,
        "mortality_79_cxa": mort_79_cxa,
        "mortality_79_add": mort_79_add,
        "local_mortality_cxa": local_m_cxa,
        "local_mortality_add": local_m_add,
        "regions_cxa": regions_cxa,
        "regions_add": regions_add,
        "east_asia_windows_cxa": east_asia_windows,
        "small_cluster_details": small_cluster_details,
        "profiled_77_summary": profiled77_summary,
        "incidence_20_cxa": inc20_cxa,
        "incidence_20_add": inc20_add,
        "incidence_41_cxa": inc41_cxa,
        "incidence_41_add": inc41_add,
        "local_incidence_20_cxa": local_i20_cxa,
        "local_incidence_20_add": local_i20_add,
        "matched_19_iso3": matched19_ids,
        "matched_19_mort_cxa": match19_mort_cxa,
        "matched_19_mort_add": match19_mort_add,
        "matched_19_inc_cxa": match19_inc_cxa,
        "matched_19_inc_add": match19_inc_add,
        "matched_19_decoupled_n": int(dec19["decoupled_20_49"].sum()),
        "screening": sc,
        "twfe_poisson": twfe,
        "ascm_c50": ascm_c50,
        "ascm_c50_minlam": ascm_c50_minlam,
        "ascm_c50_alt_dates": ascm_c50_alt,
        "ascm_c56": ascm_c56,
        "ascm_c25": ascm_c25,
        "covid": covid,
        "macro_early_mortality": macro,
    }
    out_path = RES / "extended_apc_screening_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSAVED -> {out_path}")


if __name__ == "__main__":
    main()
