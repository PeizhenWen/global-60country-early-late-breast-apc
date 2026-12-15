#!/usr/bin/env python3
"""Publication-grade figures for Study (IJE revision).

Reads step8_ije_upgrade_results.json and derived CSVs in _WORK/03_results/.
Writes single-page 170 mm vector PDFs (100% TrueType Times New Roman, zero
Type 3 fonts, zero background gridlines) to _WORK/04_figures/ and both
SUBMISSION/*/Figure/ folders (S1 and S2 only in the universal folder), plus 300-DPI PNG previews to
_WORK/04_figures/previews/.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(
    0,
    ". ///article/"
    ".",
)
import tnr_nogrid_mpl

tnr_nogrid_mpl.apply()

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BASE = Path(__file__).resolve().parents[2]
RES = BASE / "_WORK/03_results"
FIG = BASE / "_WORK/04_figures"
PREV = FIG / "previews"
DESTS = [
    FIG,
    BASE / "figures/pdf",
    BASE / "figures/reach_pdf",
]
for d in DESTS + [PREV]:
    d.mkdir(parents=True, exist_ok=True)

MM = 170.0 / 25.4
# Colorblind-safe Okabe-Ito palette
BLUE = "#0072B2"
VERM = "#D55E00"
GREEN = "#009E73"
ORANGE = "#E69F00"
SKY = "#56B4E9"
PURPLE = "#CC79A7"
BLACK = "#000000"
GREY = "#555555"

REGION_COLOR = {
    "Western & Northern Europe": BLUE,
    "North America & Oceania": SKY,
    "Central & Eastern Europe / Central Asia": VERM,
    "High-Income East Asia & Pacific": ORANGE,
    "Latin America & Caribbean": GREEN,
    "Middle East, Africa & Other Asia": PURPLE,
}
REGION_SHORT = {
    "Western & Northern Europe": "Western & Northern Europe",
    "North America & Oceania": "North America & Oceania",
    "Central & Eastern Europe / Central Asia": "Central & Eastern Europe /\nCentral Asia",
    "High-Income East Asia & Pacific": "High-income East Asia & Pacific",
    "Latin America & Caribbean": "Latin America & Caribbean",
    "Middle East, Africa & Other Asia": "Middle East, Africa & other Asia",
}
REGION_LEGEND = {
    "Western & Northern Europe": "Western & Northern Europe",
    "North America & Oceania": "North America & Oceania",
    "Central & Eastern Europe / Central Asia": "Central & Eastern Europe / Central Asia",
    "High-Income East Asia & Pacific": "High-income East Asia & Pacific",
    "Latin America & Caribbean": "Latin America & Caribbean",
    "Middle East, Africa & Other Asia": "Middle East, Africa & other Asia",
}


def load():
    with open(RES / "step8_ije_upgrade_results.json", encoding="utf-8") as f:
        return json.load(f)


def age_label(band: str) -> str:
    a, b = band.split("_")
    return f"{a}\u2013{b}"


def uminus(s: str) -> str:
    return s.replace("-", "\u2212")


def style_ax(ax):
    ax.grid(False)
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BLACK)
    ax.spines["bottom"].set_color(BLACK)
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_linewidth(0.75)
    ax.tick_params(colors=BLACK, width=0.65, length=3.0, labelsize=8)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontname("Times New Roman")
        lab.set_color(BLACK)


def zero_line(ax, axis="h", lw=0.65, ls="-", color=BLACK):
    if axis == "h":
        ax.axhline(0.0, color=color, lw=lw, ls=ls, zorder=1)
    else:
        ax.axvline(0.0, color=color, lw=lw, ls=ls, zorder=1)


def pad_limits(lo, hi, frac=0.14):
    span = max(hi - lo, 1.0)
    return lo - frac * span, hi + frac * span


def save(fig, name: str):
    primary = FIG / f"{name}.pdf"
    fig.savefig(primary)
    for dest in DESTS:
        if dest != FIG and not (name.startswith("Figure_S") and dest.parent.name.startswith("IJE_")):
            shutil.copy2(primary, dest / f"{name}.pdf")
    fig.savefig(PREV / f"{name}.png", dpi=300)
    plt.close(fig)


def figure_1(d):
    fig, axes = plt.subplots(
        1, 2, figsize=(MM, 4.75), constrained_layout=True,
        gridspec_kw={"width_ratios": [1.06, 1.14]},
    )

    # Panel (a): 11 five-year age-specific mortality drifts
    ax = axes[0]
    rows = d["mortality_local_drifts"]
    x = np.arange(len(rows))
    y = [r["pct"] for r in rows]
    lo = [r["lo"] for r in rows]
    hi = [r["hi"] for r in rows]
    colors = [BLUE if r["stratum"] == "early" else VERM for r in rows]

    ax.plot(x[:6], y[:6], color=BLUE, lw=0.8, alpha=0.45, zorder=2)
    ax.plot(x[6:], y[6:], color=VERM, lw=0.8, alpha=0.45, zorder=2)

    for i in range(len(rows)):
        ax.errorbar(
            x[i], y[i], yerr=[[y[i] - lo[i]], [hi[i] - y[i]]],
            fmt="o", color=colors[i], ecolor=colors[i], elinewidth=0.9,
            capsize=2.1, capthick=0.85, markersize=4.3, zorder=3, clip_on=False,
        )
    zero_line(ax)
    ax.axvline(5.5, color=GREY, lw=0.6, ls=(0, (2.5, 2)), zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([age_label(r["age_band"]) for r in rows], rotation=45, ha="right", fontsize=7.5)
    ax.set_ylabel("Annual change in mortality (%)", fontsize=9)
    ax.set_xlabel("Age group (years)", fontsize=9)
    ax.set_title("(a) Age-specific mortality drifts (77 countries)", loc="left", fontsize=9.2, fontweight="bold", pad=7)

    y_min, y_max = min(lo), max(hi)
    ax.set_ylim(y_min - 0.36, y_max + 0.34)
    ax.set_xlim(-0.6, len(rows) - 0.4)

    # Stratum headers clearly separated from the dashed divider at x = 5.5
    ax.text(2.3, y_max + 0.25, "Ages 20\u201349 years", color=BLUE, fontsize=7.1, ha="center", va="top", fontweight="bold")
    ax.text(8.2, y_max + 0.25, "Ages 50\u201374 years", color=VERM, fontsize=7.1, ha="center", va="top", fontweight="bold")

    # Summary callout placed cleanly in open bottom-right space (strictly right of x = 5.5)
    mort = d["mortality"]
    ax.text(
        10.45, y_min - 0.30,
        f"20\u201349 y: {mort['early']['pct_fmt']}/y\n"
        f"50\u201374 y: {mort['late']['pct_fmt']}/y\n"
        f"Diff: {mort['gap']['pp_short']} pp/y\n"
        f"({mort['gap']['p_fmt']})",
        fontsize=6.4, color=BLACK, ha="right", va="bottom",
        linespacing=1.20,
    )
    style_ax(ax)

    # Panel (b): Global & regional early vs later mortality drifts
    ax = axes[1]
    order = [
        "Western & Northern Europe",
        "North America & Oceania",
        "Central & Eastern Europe / Central Asia",
        "Latin America & Caribbean",
        "High-Income East Asia & Pacific",
        "Middle East, Africa & Other Asia",
    ]
    by = {r["label"]: r for r in d["mortality_regions"]}
    series = [d["mortality"]] + [by[k] for k in order]
    labels = [f"All countries (n = {d['mortality']['n_countries']})"] + [
        f"{REGION_SHORT[k]} (n = {by[k]['n_countries']})" for k in order
    ]
    ypos = np.arange(len(series))[::-1].astype(float)

    for i, rec in enumerate(series):
        ax.errorbar(
            rec["early"]["pct"], ypos[i] + 0.16,
            xerr=[[rec["early"]["pct"] - rec["early"]["lo"]], [rec["early"]["hi"] - rec["early"]["pct"]]],
            fmt="o", color=BLUE, ecolor=BLUE, elinewidth=0.9, capsize=2.0, capthick=0.85,
            markersize=4.1, zorder=3, clip_on=False,
        )
        ax.errorbar(
            rec["late"]["pct"], ypos[i] - 0.16,
            xerr=[[rec["late"]["pct"] - rec["late"]["lo"]], [rec["late"]["hi"] - rec["late"]["pct"]]],
            fmt="s", color=VERM, ecolor=VERM, elinewidth=0.9, capsize=2.0, capthick=0.85,
            markersize=3.8, zorder=3, clip_on=False,
        )
        if i == 0:
            ax.axhline(ypos[i] - 0.5, color=GREY, lw=0.5, ls=(0, (2, 2)), zorder=1)

    zero_line(ax, "v")
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=7.4)
    ax.set_xlabel("Annual change in mortality (%)", fontsize=9)
    ax.set_title("(b) Global and regional drifts", loc="left", fontsize=9.2, fontweight="bold", pad=7)
    xs = []
    for rec in series:
        xs.extend([rec["early"]["lo"], rec["early"]["hi"], rec["late"]["lo"], rec["late"]["hi"]])
    ax.set_xlim(min(xs) - 0.45, max(xs) + 0.65)
    ax.set_ylim(-0.6, len(series) - 0.35)

    handles = [
        Line2D([0], [0], marker="o", color=BLUE, lw=0.9, markersize=4.3, label="Ages 20\u201349 years"),
        Line2D([0], [0], marker="s", color=VERM, lw=0.9, markersize=4.0, label="Ages 50\u201374 years"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=7.5, loc="upper right", borderpad=0.2)
    style_ax(ax)
    save(fig, "Figure_1")


def figure_2(d):
    fig, axes = plt.subplots(
        1, 2, figsize=(MM, 4.55), constrained_layout=True,
        gridspec_kw={"width_ratios": [1.0, 1.12]},
    )

    # Panel (a): 21 national cancer registries local drifts
    ax = axes[0]
    rows = d["incidence_local_drifts_national"]
    x = np.arange(len(rows))
    y = np.array([r["pct"] for r in rows])
    lo = np.array([r["lo"] for r in rows])
    hi = np.array([r["hi"] for r in rows])
    colors = [BLUE if r["stratum"] == "early" else VERM for r in rows]

    ax.plot(x[:6], y[:6], color=BLUE, lw=0.8, alpha=0.45, zorder=2)
    ax.plot(x[6:], y[6:], color=VERM, lw=0.8, alpha=0.45, zorder=2)

    for i in range(len(rows)):
        ax.errorbar(
            x[i], y[i], yerr=[[y[i] - lo[i]], [hi[i] - y[i]]],
            fmt="o", color=colors[i], ecolor=colors[i], elinewidth=0.9,
            capsize=2.1, capthick=0.85, markersize=4.3, zorder=3, clip_on=False,
        )
    zero_line(ax)
    ax.axvline(5.5, color=GREY, lw=0.6, ls=(0, (2.5, 2)), zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([age_label(r["age_band"]) for r in rows], rotation=45, ha="right", fontsize=7.5)
    ax.set_ylabel("Annual change in incidence (%)", fontsize=9)
    ax.set_xlabel("Age group (years)", fontsize=9)
    ax.set_title("(a) National cancer registries (n = 21)", loc="left", fontsize=9.2, fontweight="bold", pad=7)
    ax.set_ylim(-0.62, float(hi.max()) + 0.65)
    ax.set_xlim(-0.6, len(rows) - 0.4)

    handles = [
        Line2D([0], [0], marker="o", color=BLUE, lw=0.9, markersize=4.3, label="Ages 20\u201349 years"),
        Line2D([0], [0], marker="o", color=VERM, lw=0.9, markersize=4.3, label="Ages 50\u201374 years"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=7.5, loc="upper right", borderpad=0.2)

    # Placed cleanly in bottom-right strictly right of the x=5.5 dashed line
    ax.text(
        10.35, -0.54,
        f"20\u201324 y: {rows[0]['pct_fmt']}/y\n70\u201374 y: {rows[-1]['pct_fmt']}/y",
        fontsize=6.7, color=BLACK, ha="right", va="bottom", linespacing=1.2,
    )
    style_ax(ax)

    # Panel (b): 17 estimable matched national populations
    ax = axes[1]
    m = pd.read_csv(RES / "matched_national_decoupling.csv")
    reg_order = [
        "Western & Northern Europe",
        "North America & Oceania",
        "Central & Eastern Europe / Central Asia",
        "Latin America & Caribbean",
        "High-Income East Asia & Pacific",
        "Middle East, Africa & Other Asia",
    ]
    for region in reg_order:
        sub = m[m["region_mort"] == region]
        if sub.empty:
            continue
        ax.scatter(
            sub["early_pct_mort"], sub["early_pct_inc"],
            s=34, color=REGION_COLOR.get(region, BLACK), zorder=3,
            label=REGION_LEGEND.get(region, region),
            edgecolors=BLACK, linewidths=0.35,
        )
    zero_line(ax)
    zero_line(ax, "v")

    # Carefully verified non-overlapping offsets (zero axis-line crossing)
    offsets = {
        "KOR": (0.00, -0.34, "center", "Rep. of Korea"),
        "PRI": (-0.11, 0.14, "right", "Puerto Rico"),
        "CRI": (0.10, 0.04, "left", "Costa Rica"),
        "CZE": (0.08, 0.14, "left", "Czechia"),
        "SVN": (-0.10, -0.02, "right", "Slovenia"),
        "HRV": (0.10, 0.10, "left", "Croatia"),
        "DNK": (-0.10, 0.02, "right", "Denmark"),
        "CAN": (0.10, 0.02, "left", "Canada"),
        "LVA": (0.10, -0.04, "left", "Latvia"),
        "ISR": (0.10, -0.14, "left", "Israel"),
    }
    for _, row in m.iterrows():
        iso = row["iso3"]
        if iso in offsets:
            dx, dy, ha, lbl = offsets[iso]
            ax.text(
                row["early_pct_mort"] + dx, row["early_pct_inc"] + dy,
                lbl, fontsize=6.5, color=BLACK, ha=ha, va="center", zorder=4,
            )

    ax.set_xlabel("Mortality drift, ages 20\u201349 (% per year)", fontsize=9)
    ax.set_ylabel("Incidence drift, ages 20\u201349 (% per year)", fontsize=9)
    ax.set_title("(b) Matched populations (n = 17 estimable)", loc="left", fontsize=9.2, fontweight="bold", pad=7)
    xs = m["early_pct_mort"].to_numpy()
    ys = m["early_pct_inc"].to_numpy()
    ax.set_xlim(float(xs.min()) - 0.72, float(xs.max()) + 0.62)
    ax.set_ylim(-0.55, float(ys.max()) + 0.65)

    ax.text(-3.62, 2.55, "Rising incidence,\nfalling mortality\n(16 of 17 countries)", fontsize=6.7, color=GREY, ha="left", va="center", style="italic")
    ax.text(0.12, 3.45, "Rising both", fontsize=6.7, color=GREY, ha="left", va="center", style="italic")

    ax.legend(
        frameon=False, fontsize=6.4, loc="upper left",
        borderpad=0.15, handletextpad=0.35, labelspacing=0.22,
    )
    style_ax(ax)
    save(fig, "Figure_2")


def figure_3(d):
    fig, axes = plt.subplots(
        1, 2, figsize=(MM, 5.05), constrained_layout=True,
        gridspec_kw={"width_ratios": [1.10, 1.12]},
    )

    # Panel (a): Event study
    ax = axes[0]
    es = sorted([r for r in d["screening"]["c50"]["event_study"] if r["e"] >= -8], key=lambda r: r["e"])

    ax.axvline(-0.5, color=GREY, lw=0.65, ls=(0, (2.5, 2)), zorder=1)
    ax.axvline(4.5, color=GREY, lw=0.5, ls=(0, (1.5, 2.5)), zorder=1)
    ax.axvline(14.5, color=GREY, lw=0.5, ls=(0, (1.5, 2.5)), zorder=1)

    for r in es:
        if r["e"] == -1:
            ax.plot(r["e"], 0.0, marker="s", color=BLACK, markersize=4.4, zorder=4, clip_on=False)
            continue
        col = BLUE if r["e"] >= 5 else ("#4C72B0" if r["e"] >= 0 else GREY)
        ax.errorbar(
            r["e"], r["pct"], yerr=[[r["pct"] - r["lo"]], [r["hi"] - r["pct"]]],
            fmt="o", color=col, ecolor=col, elinewidth=0.8, capsize=1.7,
            capthick=0.75, markersize=3.5, zorder=3, clip_on=False,
        )
    zero_line(ax)
    ax.set_xlabel("Years relative to organised programme adoption", fontsize=9)
    ax.set_ylabel("Change in breast cancer mortality, ages 50\u201369 (%)", fontsize=9)
    ax.set_title("(a) Event-study trajectory (30 adopters)", loc="left", fontsize=9.2, fontweight="bold", pad=7)

    los = [r["lo"] for r in es if r["e"] != -1]
    his = [r["hi"] for r in es if r["e"] != -1]
    y_lo, y_hi = min(los) - 4.2, max(his) + 7.2
    ax.set_ylim(y_lo, y_hi)
    ax.set_xlim(-8.8, 15.8)

    c50 = d["screening"]["c50"]
    ax.text(-4.8, y_hi - 1.0, f"Pre-adoption\n(sup-t {c50['pre_trend']['p_sup_fmt']})", fontsize=6.7, color=GREY, ha="center", va="top")
    ax.text(2.0, y_hi - 1.0, "Ramp\n(0\u20134 y)", fontsize=6.7, color="#4C72B0", ha="center", va="top")
    ax.text(
        9.5, y_hi - 1.0,
        f"Mature (5\u201314 y)\n{c50['mature']['pct_fmt']}\n({c50['mature']['ci_fmt']})",
        fontsize=6.5, color=BLUE, ha="center", va="top", fontweight="bold", linespacing=1.18,
    )
    style_ax(ax)

    # Panel (b): Pre-specified contrasts
    ax = axes[1]

    def ends(rec):
        if "perc_lo" in rec:
            return rec["pct"], rec["perc_lo"], rec["perc_hi"], rec["pct_fmt"], rec["ci_fmt"]
        return rec["pct"], rec["lo"], rec["hi"], rec["pct_fmt"], rec["ci_fmt"]

    specs = [
        ("Breast, ages 50\u201369\n(primary, 30 nations)", d["screening"]["c50"]["mature"], BLUE),
        ("Breast, \u22652 treated\ncountries per cell", d["screening"]["c50_multisite"]["mature"], BLUE),
        ("Breast, ages 40\u201344\n(uninvited, 30 nations)", d["screening"]["c50_40_44"]["mature"], SKY),
        ("Age contrast, 30 nations\n(50\u201369 minus 40\u201344)", d["screening"]["ddd_age_40_44"]["mature"], GREEN),
        ("Strict age-50+ contrast\n(27 nations, 50\u201369 vs 40\u201349)", d["screening"]["strict50_ddd_age"]["mature"], GREEN),
        ("Ovarian cancer,\nages 50\u201369 (C56)", d["screening"]["c56"]["mature"], ORANGE),
        ("Pancreatic cancer,\nages 50\u201369 (C25)", d["screening"]["c25"]["mature"], VERM),
        ("Poisson count model,\nage intercepts (C50)", d["poisson_age_intercepts"]["C50"], BLACK),
    ]
    ypos = np.arange(len(specs))[::-1].astype(float)
    xs = []
    for i, (lab, rec, col) in enumerate(specs):
        pct, lo, hi, pfmt, cifmt = ends(rec)
        ax.errorbar(
            pct, ypos[i],
            xerr=[[pct - lo], [hi - pct]],
            fmt="o", color=col, ecolor=col, elinewidth=0.95, capsize=2.2,
            capthick=0.85, markersize=4.2, zorder=3, clip_on=False,
        )
        if lab.startswith("Age contrast"):
            ax.text(pct - 0.5, ypos[i] + 0.21, pfmt, fontsize=6.7, color=col, ha="right", va="bottom", fontweight="bold")
        else:
            ax.text(pct, ypos[i] + 0.21, pfmt, fontsize=6.7, color=col, ha="center", va="bottom", fontweight="bold")
        xs.extend([lo, hi])

    ax.axhline(5.5, color=GREY, lw=0.45, ls=(0, (2, 2)), zorder=1)
    ax.axhline(0.5, color=GREY, lw=0.45, ls=(0, (2, 2)), zorder=1)
    zero_line(ax, "v")
    ax.set_yticks(ypos)
    ax.set_yticklabels([s[0] for s in specs], fontsize=6.9)
    ax.set_xlabel("Change in mortality rate, years 5\u201314 (%)", fontsize=9)
    ax.set_title("(b) Pre-specified & clean-age contrasts", loc="left", fontsize=9.0, fontweight="bold", pad=7)
    ax.set_xlim(min(xs) - 3.0, max(xs) + 4.0)
    ax.set_ylim(-0.6, len(specs) - 0.15)
    style_ax(ax)
    save(fig, "Figure_3")


def figure_4(d):
    fig, axes = plt.subplots(
        1, 3, figsize=(MM, 4.35), constrained_layout=True,
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.08]},
    )

    pol = pd.read_csv(RES / "screening_policy_table_77countries.csv").set_index("iso3")

    # Panel (a): Leave-one-country-out
    ax = axes[0]
    loo = sorted(d["screening"]["c50"]["loo"], key=lambda r: r["pct"])
    y = np.arange(len(loo))
    ax.scatter([r["pct"] for r in loo], y, s=16, color=BLUE, zorder=3, clip_on=False)
    mature = d["screening"]["c50"]["mature"]
    ax.axvline(mature["pct"], color=BLACK, lw=0.95, zorder=4)
    ax.axvline(mature["perc_lo"], color=GREY, lw=0.6, ls=(0, (2.5, 2)), zorder=1)
    ax.axvline(mature["perc_hi"], color=GREY, lw=0.6, ls=(0, (2.5, 2)), zorder=1)
    zero_line(ax, "v", lw=0.55)

    # All annotations positioned in the wide open region x = -7.5 to -0.5, zero collision!
    lo_r = loo[0]
    hi_r = loo[-1]
    lo_pct_s = uminus(f"{lo_r['pct']:.1f}%")
    hi_pct_s = uminus(f"{hi_r['pct']:.1f}%")
    ax.annotate(
        f"Omit {pol.loc[lo_r['iso3'], 'country_name']}\n({lo_pct_s})",
        xy=(lo_r["pct"], 0), xytext=(-7.4, 2.2),
        fontsize=6.5, color=BLACK, ha="left", va="center",
        arrowprops={"arrowstyle": "-", "color": GREY, "lw": 0.6},
    )
    ax.annotate(
        f"Omit {pol.loc[hi_r['iso3'], 'country_name']}\n({hi_pct_s})",
        xy=(hi_r["pct"], len(loo) - 1), xytext=(-6.8, len(loo) - 4.2),
        fontsize=6.5, color=BLACK, ha="left", va="center",
        arrowprops={"arrowstyle": "-", "color": GREY, "lw": 0.6},
    )
    ax.text(-7.8, 14.5, f"Full sample:\n{mature['pct_fmt']}", fontsize=6.6, color=BLACK, ha="left", va="center")
    ax.text(mature["perc_lo"] + 0.35, 28.8, "95%\nperc. CI", fontsize=6.2, color=GREY, ha="left", va="top")

    ax.set_yticks([])
    ax.set_ylabel("30 adopting countries (ordered)", fontsize=8.5)
    ax.set_xlabel("Mature-window estimate (%)", fontsize=8.5)
    ax.set_title("(a) Leave-one-country-out", loc="left", fontsize=9.1, fontweight="bold", pad=6)
    lo_b = min(mature["perc_lo"], min(r["pct"] for r in loo), 0.0)
    hi_b = max(mature["perc_hi"], max(r["pct"] for r in loo), 0.0)
    ax.set_xlim(lo_b - 1.2, hi_b + 1.5)
    ax.set_ylim(-1.8, len(loo) + 1.0)
    style_ax(ax)

    # Panel (b): HonestDiD relative-magnitude parallel-trends bounds
    ax = axes[1]
    hon = d["screening"]["c50"]["honest"]
    curve = hon["curve"]
    ms = np.array([r["M"] for r in curve], dtype=float)
    los = np.array([r["lo"] for r in curve], dtype=float)
    his = np.array([r["hi"] for r in curve], dtype=float)
    est_pct = mature["pct"]

    ax.fill_between(ms, los, his, color=SKY, alpha=0.22, zorder=2)
    ax.plot(ms, los, color=BLUE, lw=1.0, marker="o", ms=3.2, zorder=3)
    ax.plot(ms, his, color=BLUE, lw=1.0, marker="o", ms=3.2, zorder=3)
    ax.axhline(est_pct, color=BLACK, lw=0.75, ls=(0, (3, 2)), zorder=3)
    zero_line(ax, "h", lw=0.7)
    ax.axvline(hon["breakdown_M"], color=VERM, lw=0.85, ls=(0, (2, 1.5)), zorder=4)
    ax.annotate(
        f"Breakdown\nM = {hon['breakdown_M']:.2f}",
        xy=(hon["breakdown_M"], 0.0), xytext=(0.45, 58.0),
        fontsize=6.8, color=VERM, fontweight="bold", ha="left", va="center",
        arrowprops={"arrowstyle": "->", "color": VERM, "lw": 0.75},
    )
    ax.set_xticks(ms)
    ax.set_xticklabels([f"{m:.1f}" for m in ms], fontsize=7.5)
    ax.set_xlabel("Relative-magnitude bound (M)", fontsize=8.5)
    ax.set_ylabel("Robust 95% interval (%)", fontsize=8.5)
    ax.set_title("(b) Parallel-trends sensitivity", loc="left", fontsize=9.1, fontweight="bold", pad=6)
    ax.set_xlim(-0.08, 2.12)
    ax.set_ylim(min(los) - 8, max(his) + 12)
    style_ax(ax)

    # Panel (c): Invitation from age 40 ASCM mature gaps
    ax = axes[2]
    units = d["ascm_c50"]["units"]
    order = ["SWE", "ISL", "KOR", "JPN"]
    names = []
    pts = []
    pvals = []
    for iso in order:
        u = units[iso]
        short_n = "Rep. of Korea" if iso == "KOR" else u["country_name"]
        names.append(f"{short_n}\n({u['g_year']})")
        pts.append(u["mature_pct"])
        pvals.append(u["p_mature_fmt"])
    names.append("Four-country\ngeometric mean")
    pts.append(d["ascm_c50"]["pooled_mature_pct"])
    pvals.append(d["ascm_c50"]["pooled_p_fmt"])

    ypos = np.arange(len(pts))[::-1].astype(float)
    colors = [BLUE, BLUE, VERM, BLUE, BLACK]
    zero_line(ax, "v", lw=0.7)
    for p, yv, col, pv in zip(pts, ypos, colors, pvals):
        ax.plot([0, p], [yv, yv], color=GREY, lw=0.75, zorder=2)
        ax.scatter(p, yv, s=36, color=col, zorder=3, clip_on=False)
        lbl = uminus(f"{p:+.1f}%") + f" ({pv})"
        if p >= 25:
            ax.text(p - 2.0, yv + 0.24, lbl, fontsize=6.3, color=col, ha="right", va="bottom", fontweight="bold")
        elif p < -4:
            # Place cleanly right of x=0 so label NEVER crosses the vertical zero line
            ax.text(2.5, yv + 0.16, lbl, fontsize=6.3, color=col, ha="left", va="bottom")
        else:
            ax.text(max(p, 0) + 2.5, yv + 0.22, lbl, fontsize=6.3, color=col, ha="left", va="bottom")

    ax.axhline(0.5, color=GREY, lw=0.45, ls=(0, (2, 2)), zorder=1)
    ax.set_yticks(ypos)
    ax.set_yticklabels(names, fontsize=7.4)
    ax.set_xlabel("Mature gap vs synthetic control (%)", fontsize=8.5)
    ax.set_title("(c) Age-40 invitation (ASCM)", loc="left", fontsize=9.1, fontweight="bold", pad=6)
    ax.set_xlim(-22, 68)
    ax.set_ylim(-0.55, len(pts) - 0.28)
    style_ax(ax)
    save(fig, "Figure_4")


def figure_5(d):
    fig, axes = plt.subplots(2, 2, figsize=(MM, 5.35), constrained_layout=True, sharex=True)
    order = ["SWE", "ISL", "KOR", "JPN"]
    panel_tags = ["(a)", "(b)", "(c)", "(d)"]
    units = d["ascm_c50"]["units"]

    for ax, iso, tag in zip(axes.ravel(), order, panel_tags):
        u = units[iso]
        tr = u["trajectory"]
        e = np.array([r["e"] for r in tr], dtype=float)
        g = np.array([r["gap_pct"] for r in tr], dtype=float)

        ax.axvline(0.0, color=GREY, lw=0.65, ls=(0, (2.5, 2)), zorder=1)
        ax.axvline(5.0, color=GREY, lw=0.5, ls=(0, (1.2, 2.2)), zorder=1)
        zero_line(ax)

        col = VERM if iso == "KOR" else BLUE
        ax.plot(e, g, color=col, lw=1.05, zorder=3)
        ax.plot(e, g, color=col, marker="o", ms=2.5, lw=0, zorder=4)

        ax.set_title(f"{tag} {u['country_name']} (adopted {u['g_year']})", loc="left", fontsize=9.2, fontweight="bold", pad=5)
        lo, hi = float(g.min()), float(g.max())
        pad_lo, pad_hi = pad_limits(min(lo, 0.0), max(hi, 0.0), 0.20)
        ax.set_ylim(pad_lo, pad_hi + 0.14 * (pad_hi - pad_lo))

        # Compact callout kept strictly left of x = 0 with clean white pad
        ax.text(
            0.02, 0.96,
            f"Yrs 5\u201320: {u['mature_fmt']}\n"
            f"{u['p_mature_fmt']} | {u['n_donors']} donors\n"
            f"Pre-RMSPE: {u['pre_rmspe']:.3f}",
            transform=ax.transAxes, fontsize=6.5, color=BLACK,
            ha="left", va="top", linespacing=1.22,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2, "alpha": 0.92},
            zorder=5,
        )
        style_ax(ax)

    for ax in axes[1, :]:
        ax.set_xlabel("Years relative to age-40 screening adoption", fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("Mortality gap vs synthetic control (%)", fontsize=9)
    save(fig, "Figure_5")


def figure_s1(d):
    fig, ax = plt.subplots(figsize=(MM, 3.85), constrained_layout=True)
    c = pd.read_csv(RES / "country_drift_mortality_20_74.csv")
    c = c[c["estimable"] == 1]
    vals = c["gap_pp"].to_numpy()
    med = float(np.median(vals))
    q1, q3 = float(np.quantile(vals, 0.25)), float(np.quantile(vals, 0.75))
    n_neg = int(np.sum(vals < 0))

    ax.hist(vals, bins=18, color=BLUE, edgecolor="white", linewidth=0.5, alpha=0.9, zorder=2)
    ax.axvline(0.0, color=BLACK, lw=0.8, zorder=3)
    ax.axvline(d["mortality"]["gap"]["pp"], color=VERM, lw=1.1, zorder=4)
    ax.axvline(med, color=GREEN, lw=1.0, ls=(0, (3, 2)), zorder=4)

    handles = [
        Line2D([0], [0], color=VERM, lw=1.2, label=f"Joint pooled gap ({d['mortality']['gap']['pp_short']} pp/y)"),
        Line2D([0], [0], color=GREEN, lw=1.1, ls=(0, (3, 2)), label=uminus(f"Country median ({med:+.2f} pp/y)")),
        Line2D([0], [0], color=BLACK, lw=0.85, label="No difference (0)"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=7.8, loc="upper left", borderpad=0.2)
    ax.text(
        0.02, 0.66,
        uminus(
            f"Estimable countries: {len(vals)} of 77\n"
            f"IQR: {q1:+.2f} to {q3:+.2f} pp/y\n"
            f"Negative gap: {n_neg}/{len(vals)} countries"
        ),
        transform=ax.transAxes, fontsize=7.4, color=BLACK, ha="left", va="top", linespacing=1.3,
    )
    ax.set_xlabel("Mortality drift difference, ages 20\u201349 minus 50\u201374 (percentage points per year)", fontsize=9)
    ax.set_ylabel("Number of countries", fontsize=9)
    ax.set_title("Country-specific mortality drift differences (ages 20\u201349 minus 50\u201374)", loc="left", fontsize=9.4, fontweight="bold", pad=6)
    ax.set_xlim(*pad_limits(float(vals.min()), float(vals.max()), 0.08))
    style_ax(ax)
    save(fig, "Figure_S1")


def figure_s2(d):
    fig, ax = plt.subplots(figsize=(MM, 3.85), constrained_layout=True)
    c = pd.read_csv(RES / "post_covid_deviation_20_74.csv")
    data = [c["dev_early"].to_numpy(), c["dev_late"].to_numpy()]
    rng = np.random.default_rng(20261214)

    bp = ax.boxplot(
        data, widths=0.38, patch_artist=True, showfliers=False,
        medianprops={"color": BLACK, "lw": 1.15},
        whiskerprops={"color": BLACK, "lw": 0.75},
        capprops={"color": BLACK, "lw": 0.75},
        zorder=2,
    )
    for patch, col in zip(bp["boxes"], [BLUE, VERM]):
        patch.set_facecolor(col)
        patch.set_edgecolor(BLACK)
        patch.set_linewidth(0.7)
        patch.set_alpha(0.35)

    for pos, vals, col in [(1, data[0], BLUE), (2, data[1], VERM)]:
        jitter = rng.uniform(-0.11, 0.11, size=len(vals))
        ax.scatter(pos + jitter, vals, s=14, color=col, alpha=0.8, edgecolors="white", linewidths=0.25, zorder=3)

    zero_line(ax)
    cov = d["covid"]
    ax.text(
        1.0, 38.5,
        f"Median {cov['early']['median_fmt']} (IQR {cov['early']['iqr_fmt']}; {cov['early']['p_fmt']})",
        fontsize=7.3, color=BLUE, ha="center", va="bottom", fontweight="bold",
    )
    ax.text(
        2.0, 23.0,
        f"Median {cov['late']['median_fmt']} (IQR {cov['late']['iqr_fmt']}; {cov['late']['p_fmt']})",
        fontsize=7.3, color=VERM, ha="center", va="bottom", fontweight="bold",
    )

    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Ages 20\u201349 years", "Ages 50\u201374 years"], fontsize=8.5)
    ax.set_ylabel("Deviation from 2010\u20132019 log-linear trend (%)", fontsize=9)
    ax.set_title(f"Breast cancer mortality in 2020\u20132024 relative to preceding trend ({cov['n_countries']} countries)", loc="left", fontsize=9.4, fontweight="bold", pad=6)
    allv = np.concatenate(data)
    ax.set_ylim(float(allv.min()) - 8.0, float(allv.max()) + 16.0)
    style_ax(ax)
    save(fig, "Figure_S2")


def main():
    d = load()
    figure_1(d)
    figure_2(d)
    figure_3(d)
    figure_4(d)
    figure_5(d)
    figure_s1(d)
    figure_s2(d)
    print("All 7 refined publication-grade figures written and synced.")


if __name__ == "__main__":
    main()
