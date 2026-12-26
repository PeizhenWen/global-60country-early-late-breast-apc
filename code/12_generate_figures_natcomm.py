#!/usr/bin/env python3
"""
Article 09 (v3.0 Nature Communications high-standard Upgrade) — Publication-Grade Vector Figures.

Generates 7 single-page 170-mm native vector PDFs (100% TrueType Times New Roman,
Type 3 = 0, zero background gridlines, Okabe-Ito colorblind-safe palette) plus
300-DPI PNG previews for eyes-on visual inspection and Supplementary Material embedding.
"""
from __future__ import annotations

import json
import math
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

# Strict publication-grade Matplotlib styling: 100% TrueType Times New Roman, zero gridlines
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.grid": False,
    "axes.edgecolor": "#000000",
    "axes.linewidth": 0.75,
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "text.color": "#000000",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
})

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BASE = Path(__file__).resolve().parents[2]
RES = BASE / "_WORK/03_results"
FIG_OUT = BASE / "_WORK/04_figures_v3_natcomm"
PREV_OUT = FIG_OUT / "previews_300dpi"
FIG_OUT.mkdir(parents=True, exist_ok=True)
PREV_OUT.mkdir(parents=True, exist_ok=True)

MM = 170.0 / 25.4
BLUE = "#0072B2"
VERM = "#D55E00"
GREEN = "#009E73"
ORANGE = "#E69F00"
SKY = "#56B4E9"
PURPLE = "#CC79A7"
BLACK = "#000000"
GREY = "#555555"

REGION_COLOR = {
    "Western and Northern Europe": BLUE,
    "North America and Oceania": SKY,
    "Central and Eastern Europe and Central Asia": VERM,
    "High-income East Asia and Singapore": ORANGE,
    "Latin America and the Caribbean": GREEN,
    "Middle East, Africa, and other Asia": PURPLE,
}
REGION_SHORT = {
    "Western and Northern Europe": "Western & Northern Europe",
    "North America and Oceania": "North America & Oceania*",
    "Central and Eastern Europe and Central Asia": "Central & Eastern Europe /\nCentral Asia",
    "High-income East Asia and Singapore": "High-income East Asia &\nSingapore*",
    "Latin America and the Caribbean": "Latin America & Caribbean",
    "Middle East, Africa, and other Asia": "Middle East, Africa & other Asia",
}
REGION_LEGEND = {
    "Western and Northern Europe": "Western & Northern Europe",
    "North America and Oceania": "North America & Oceania",
    "Central and Eastern Europe and Central Asia": "Central & Eastern Europe / Central Asia",
    "High-income East Asia and Singapore": "High-income East Asia & Singapore",
    "Latin America and the Caribbean": "Latin America & Caribbean",
    "Middle East, Africa, and other Asia": "Middle East, Africa & other Asia",
}


def rhu(val: float, digits: int) -> str:
    q = Decimal("1") if digits == 0 else Decimal("1." + "0" * digits)
    d = Decimal(str(float(val))).quantize(q, rounding=ROUND_HALF_UP)
    if d == 0:
        d = Decimal("0").quantize(q)
    return format(d, "f")


def uminus(s: str) -> str:
    return s.replace("-", "\u2212")


def fmt_pct(x: float, digits: int = 1) -> str:
    s = rhu(x, digits)
    if not s.startswith("-") and float(s) != 0.0:
        s = "+" + s
    return uminus(s) + "%"


def age_label(band: str) -> str:
    a, b = band.split("_")
    return f"{a}\u2013{b}"


def style_ax(ax):
    ax.grid(False)
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BLACK)
    ax.spines["bottom"].set_color(BLACK)
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_linewidth(0.75)
    ax.tick_params(colors=BLACK, width=0.65, length=3.0, labelsize=7.8)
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
    pdf_path = FIG_OUT / f"{name}.pdf"
    png_path = PREV_OUT / f"{name}.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"  Saved {pdf_path.name} + 300-DPI PNG")


def figure_1(d):
    fig, axes = plt.subplots(
        1, 2, figsize=(MM, 5.05), constrained_layout=True,
        gridspec_kw={"width_ratios": [1.04, 1.18]},
    )

    # Panel (a): 11 five-year age-specific mortality drifts (country x age)
    ax = axes[0]
    rows = d["local_mortality_cxa"]
    x = np.arange(len(rows))
    y = [r["pct"] for r in rows]
    lo = [r["lo"] for r in rows]
    hi = [r["hi"] for r in rows]
    colors = [BLUE if r["stratum"] == "early" else VERM for r in rows]

    ax.plot(x[:6], y[:6], color=BLUE, lw=0.85, alpha=0.45, zorder=2)
    ax.plot(x[6:], y[6:], color=VERM, lw=0.85, alpha=0.45, zorder=2)
    for i in range(len(rows)):
        ax.errorbar(
            x[i], y[i], yerr=[[y[i] - lo[i]], [hi[i] - y[i]]],
            fmt="o", color=colors[i], ecolor=colors[i], elinewidth=0.9,
            capsize=2.1, capthick=0.85, markersize=4.2, zorder=3, clip_on=False,
        )
    zero_line(ax)
    ax.axvline(5.5, color=GREY, lw=0.6, ls=(0, (2.5, 2)), zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([age_label(r["age_band"]) for r in rows], rotation=45, ha="right", fontsize=7.4)
    ax.set_ylabel("Annual change in mortality (%/year)", fontsize=8.8)
    ax.set_xlabel("Age at death (years)", fontsize=8.8)
    ax.set_title("(a) Age-specific mortality drifts (77 populations)", loc="left", fontsize=9.0, fontweight="bold", pad=7)

    y_min, y_max = min(lo), max(hi)
    ax.set_ylim(y_min - 0.62, y_max + 0.42)
    ax.set_xlim(-0.6, len(rows) - 0.15)

    ax.text(2.4, y_max + 0.34, "Ages 20\u201349 years", color=BLUE, fontsize=7.1, ha="center", va="top", fontweight="bold")
    ax.text(8.1, y_max + 0.34, "Ages 50\u201374 years", color=VERM, fontsize=7.1, ha="center", va="top", fontweight="bold")

    m75 = d["mortality_cxa"]
    m10 = d["mortality_2010_cxa"]
    ax.text(
        5.75, y_min - 0.56,
        f"1975\u20132024: {m75['early']['pct_fmt']} vs {m75['late']['pct_fmt']}\n"
        f"  gap {m75['gap']['pp_short']} pp/y ({m75['gap']['p_fmt']})\n"
        f"2010\u20132024: {m10['early']['pct_fmt']} vs {m10['late']['pct_fmt']}\n"
        f"  gap {m10['gap']['pp_short']} pp/y ({m10['gap']['p_fmt']})",
        fontsize=5.8, color=BLACK, ha="left", va="bottom", linespacing=1.18,
    )
    style_ax(ax)

    # Panel (b): Global (1975-2024 & 2010-2024) and 6 regions (with East Asia 2010-2024)
    ax = axes[1]
    order = [
        "Western and Northern Europe",
        "North America and Oceania",
        "Central and Eastern Europe and Central Asia",
        "Latin America and the Caribbean",
        "High-income East Asia and Singapore",
        "Middle East, Africa, and other Asia",
    ]
    by = {r["label"]: r for r in d["regions_cxa"]}
    ea10 = d["east_asia_windows_cxa"]["2010_2024"]
    series = [
        ("All populations, 1975\u20132024 (n = 77)", d["mortality_cxa"], False),
        ("All populations, 2010\u20132024 (n = 77)", d["mortality_2010_cxa"], False),
    ] + [
        (f"{REGION_SHORT[k]} (n = {by[k]['n_countries']})", by[k], by[k]["n_countries"] <= 5)
        for k in order
    ] + [
        ("  East Asia & Singapore, 2010\u20132024*", ea10, True),
    ]
    ypos = np.arange(len(series))[::-1].astype(float)
    xs = []
    for i, (lbl, rec, use_t) in enumerate(series):
        e_lo = rec["early"]["lo_t"] if use_t else rec["early"]["lo"]
        e_hi = rec["early"]["hi_t"] if use_t else rec["early"]["hi"]
        l_lo = rec["late"]["lo_t"] if use_t else rec["late"]["lo"]
        l_hi = rec["late"]["hi_t"] if use_t else rec["late"]["hi"]
        ax.errorbar(
            rec["early"]["pct"], ypos[i] + 0.16,
            xerr=[[rec["early"]["pct"] - e_lo], [e_hi - rec["early"]["pct"]]],
            fmt="o", color=BLUE, ecolor=BLUE, elinewidth=0.9, capsize=1.9, capthick=0.8,
            markersize=3.9, zorder=3, clip_on=False,
        )
        ax.errorbar(
            rec["late"]["pct"], ypos[i] - 0.16,
            xerr=[[rec["late"]["pct"] - l_lo], [l_hi - rec["late"]["pct"]]],
            fmt="s", color=VERM, ecolor=VERM, elinewidth=0.9, capsize=1.9, capthick=0.8,
            markersize=3.6, zorder=3, clip_on=False,
        )
        xs.extend([e_lo, e_hi, l_lo, l_hi])
        if i == 1:
            ax.axhline(ypos[i] - 0.5, color=GREY, lw=0.5, ls=(0, (2, 2)), zorder=1)
        if i == len(series) - 2:
            ax.axhline(ypos[i] - 0.5, color=GREY, lw=0.45, ls=(0, (1.5, 2)), zorder=1)

    zero_line(ax, "v")
    ax.set_yticks(ypos)
    ax.set_yticklabels([s[0] for s in series], fontsize=7.0)
    ax.set_xlabel("Annual change in mortality (%/year)", fontsize=8.8)
    ax.set_title("(b) Global, temporal, and regional drifts", loc="left", fontsize=9.0, fontweight="bold", pad=7)
    ax.set_xlim(min(xs) - 0.55, max(xs) + 0.75)
    ax.set_ylim(-0.65, len(series) - 0.35)

    handles = [
        Line2D([0], [0], marker="o", color=BLUE, lw=0.9, markersize=4.1, label="Ages 20\u201349 years"),
        Line2D([0], [0], marker="s", color=VERM, lw=0.9, markersize=3.8, label="Ages 50\u201374 years"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=7.2, loc="upper right", borderpad=0.2)
    ax.text(max(xs) + 0.65, -0.52, "*t-distribution 95% CI (df = 3)", fontsize=6.0, color=GREY, ha="right", va="bottom", style="italic")
    style_ax(ax)
    save(fig, "Figure_1")


def figure_2(d):
    fig, axes = plt.subplots(
        1, 2, figsize=(MM, 4.90), constrained_layout=True,
        gridspec_kw={"width_ratios": [0.98, 1.18]},
    )

    # Panel (a): 20 genuinely national/territory-wide CI5plus registries (excluding subnational Canada)
    ax = axes[0]
    rows = d["local_incidence_20_cxa"]
    x = np.arange(len(rows))
    y = np.array([r["pct"] for r in rows])
    lo = np.array([r["lo"] for r in rows])
    hi = np.array([r["hi"] for r in rows])
    colors = [BLUE if r["stratum"] == "early" else VERM for r in rows]

    ax.plot(x[:6], y[:6], color=BLUE, lw=0.85, alpha=0.45, zorder=2)
    ax.plot(x[6:], y[6:], color=VERM, lw=0.85, alpha=0.45, zorder=2)
    for i in range(len(rows)):
        ax.errorbar(
            x[i], y[i], yerr=[[y[i] - lo[i]], [hi[i] - y[i]]],
            fmt="o", color=colors[i], ecolor=colors[i], elinewidth=0.9,
            capsize=2.1, capthick=0.85, markersize=4.2, zorder=3, clip_on=False,
        )
    zero_line(ax)
    ax.axvline(5.5, color=GREY, lw=0.6, ls=(0, (2.5, 2)), zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([age_label(r["age_band"]) for r in rows], rotation=45, ha="right", fontsize=7.4)
    ax.set_ylabel("Annual change in incidence (%/year)", fontsize=8.8)
    ax.set_xlabel("Age at diagnosis (years)", fontsize=8.8)
    ax.set_title("(a) National cancer registries (n = 20)", loc="left", fontsize=9.0, fontweight="bold", pad=7)
    ax.set_ylim(-0.75, float(hi.max()) + 0.95)
    ax.set_xlim(-0.6, len(rows) - 0.4)

    handles = [
        Line2D([0], [0], marker="o", color=BLUE, lw=0.9, markersize=4.1, label="Ages 20\u201349 years"),
        Line2D([0], [0], marker="o", color=VERM, lw=0.9, markersize=4.1, label="Ages 50\u201374 years"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=7.2, loc="upper right", borderpad=0.2)

    # Absolute burden grounding callout cleanly in open bottom-right
    r0, r5, r10 = rows[0], rows[5], rows[-1]
    ax.text(
        10.38, -0.66,
        f"Crude rate (per 100,000 py):\n"
        f"20\u201324 y: {r0['crude_rate_fmt']} ({r0['pct_fmt']}/y)\n"
        f"45\u201349 y: {r5['crude_rate_fmt']} ({r5['pct_fmt']}/y)\n"
        f"70\u201374 y: {r10['crude_rate_fmt']} ({r10['pct_fmt']}/y)",
        fontsize=6.1, color=BLACK, ha="right", va="bottom", linespacing=1.18,
    )
    style_ax(ax)

    # Panel (b): ALL 19 geographically matched national/territory-wide populations (profiled, ALL 19 labeled!)
    ax = axes[1]
    m = pd.read_csv(RES / "matched_national_decoupling_19.csv")
    reg_order = [
        "Western and Northern Europe",
        "North America and Oceania",
        "Central and Eastern Europe and Central Asia",
        "Latin America and the Caribbean",
        "High-income East Asia and Singapore",
        "Middle East, Africa, and other Asia",
    ]
    for region in reg_order:
        sub = m[m["region"] == region]
        if sub.empty:
            continue
        ax.scatter(
            sub["mort_early_pct"], sub["inc_early_pct"],
            s=32, color=REGION_COLOR.get(region, BLACK), zorder=3,
            label=REGION_LEGEND.get(region, region),
            edgecolors=BLACK, linewidths=0.35,
        )
    zero_line(ax)
    zero_line(ax, "v")

    # Hand-tuned collision-free placement for ALL 19 matched populations with thin leader lines where clustered
    label_specs = {
        "KOR": (0.57, 4.22, "center", "Rep. of Korea", False),
        "PRI": (-0.60, 2.32, "center", "Puerto Rico", True),
        "CYP": (-2.12, 2.18, "center", "Cyprus", True),
        "HRV": (-1.34, 1.98, "left", "Croatia", True),
        "CZE": (-3.32, 1.88, "right", "Czechia", True),
        "CRI": (-1.05, 1.54, "left", "Costa Rica", True),
        "LTU": (-2.55, 1.62, "right", "Lithuania", True),
        "NZL": (-1.94, 1.50, "center", "New Zealand", True),
        "SVN": (-3.32, 1.34, "right", "Slovenia", True),
        "NOR": (-1.10, 1.24, "left", "Norway", True),
        "LVA": (-0.68, 0.96, "left", "Latvia", True),
        "NLD": (-3.34, 1.02, "right", "Netherlands", True),
        "IRL": (-3.28, 0.68, "right", "Ireland", True),
        "EST": (-2.88, 0.48, "right", "Estonia", True),
        "ISR": (-1.22, 0.56, "left", "Israel", True),
        "AUT": (-1.52, 0.26, "left", "Austria", True),
        "MLT": (-3.45, 0.14, "right", "Malta", True),
        "DNK": (-2.05, -0.22, "left", "Denmark", True),
        "ISL": (-2.86, -0.32, "right", "Iceland", True),
    }
    for _, row in m.iterrows():
        iso = row["iso3"]
        tx, ty, ha, lbl, arrow = label_specs[iso]
        if arrow:
            ax.annotate(
                lbl, xy=(row["mort_early_pct"], row["inc_early_pct"]), xytext=(tx, ty),
                fontsize=6.1, color=BLACK, ha=ha, va="center", zorder=4,
                arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.45, "shrinkA": 0.5, "shrinkB": 2.5},
            )
        else:
            ax.text(tx, ty, lbl, fontsize=6.4, color=BLACK, ha=ha, va="center", fontweight="bold", zorder=4)

    ax.set_xlabel("Mortality drift, ages 20\u201349 (%/year)", fontsize=8.8)
    ax.set_ylabel("Incidence drift, ages 20\u201349 (%/year)", fontsize=8.8)
    ax.set_title("(b) Matched populations (19 of 19 estimable)", loc="left", fontsize=9.0, fontweight="bold", pad=7)
    ax.set_xlim(-4.35, 1.32)
    ax.set_ylim(-0.62, 5.20)

    ax.text(-4.22, 3.00, "Rising incidence,\nfalling mortality\n(18 of 19 populations)", fontsize=6.5, color=GREY, ha="left", va="center", style="italic")
    ax.text(0.10, 3.30, "Rising both\n(1 of 19)", fontsize=6.5, color=GREY, ha="left", va="center", style="italic")

    ax.legend(
        frameon=False, fontsize=6.1, loc="upper left",
        borderpad=0.15, handletextpad=0.35, labelspacing=0.20,
    )
    style_ax(ax)
    save(fig, "Figure_2")


def figure_3(d, r_xver):
    fig = plt.figure(figsize=(MM, 5.55), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[4.3, 1.0], width_ratios=[1.12, 1.14], hspace=0.05)

    # Panel (a): Event study with aligned treated/comparator support strip below
    ax = fig.add_subplot(gs[0, 0])
    ax_tbl = fig.add_subplot(gs[1, 0], sharex=ax)
    c50 = d["screening"]["c50_primary"]
    es = sorted([r for r in c50["event_study"] if r["e"] >= -8], key=lambda r: r["e"])

    ax.axvline(-0.5, color=GREY, lw=0.65, ls=(0, (2.5, 2)), zorder=1)
    ax.axvline(4.5, color=GREY, lw=0.5, ls=(0, (1.5, 2.5)), zorder=1)
    ax.axvline(14.5, color=GREY, lw=0.5, ls=(0, (1.5, 2.5)), zorder=1)

    for r in es:
        if r["e"] == -1:
            ax.plot(r["e"], 0.0, marker="s", color=BLACK, markersize=4.3, zorder=4, clip_on=False)
            continue
        if r["e"] > 14:
            ax.errorbar(
                r["e"], r["pct"], yerr=[[r["pct"] - r["lo"]], [r["hi"] - r["pct"]]],
                fmt="o", color=BLUE, ecolor=BLUE, mfc="white", mec=BLUE, mew=0.95,
                elinewidth=0.75, capsize=1.6, capthick=0.75, markersize=3.7, zorder=3, clip_on=False,
            )
            continue
        col = BLUE if r["e"] >= 5 else ("#4C72B0" if r["e"] >= 0 else GREY)
        ax.errorbar(
            r["e"], r["pct"], yerr=[[r["pct"] - r["lo"]], [r["hi"] - r["pct"]]],
            fmt="o", color=col, ecolor=col, elinewidth=0.8, capsize=1.6,
            capthick=0.75, markersize=3.4, zorder=3, clip_on=False,
        )
    zero_line(ax)
    ax.set_ylabel("Breast mortality change, ages 50\u201369 (%)", fontsize=8.6)
    ax.set_title("(a) Event study (30 adopters; 18 mature, 1992\u20132008)", loc="left", fontsize=8.8, fontweight="bold", pad=6)

    los = [r["lo"] for r in es if r["e"] != -1]
    his = [r["hi"] for r in es if r["e"] != -1]
    y_lo, y_hi = min(los) - 4.0, max(his) + 12.5
    ax.set_ylim(y_lo, y_hi)
    ax.set_xlim(-8.8, 15.8)

    ax.text(-4.8, y_hi - 0.9, f"Pre-adoption\n(sup-t {c50['pre_trend']['p_sup_fmt']})", fontsize=6.3, color=GREY, ha="center", va="top")
    ax.text(2.0, y_hi - 0.9, "Ramp\n(0\u20134 y)", fontsize=6.3, color="#4C72B0", ha="center", va="top")
    mat = c50["mature_fixed_cell"]
    ax.text(
        9.5, y_hi - 0.9,
        f"Mature (5\u201314 y)\n{mat['pct_fmt']}\n({mat['ci_fmt']})\nn: 18 (+5 y) to 6 (+14 y)",
        fontsize=5.6, color=BLUE, ha="center", va="top", fontweight="bold", linespacing=1.18,
    )
    ax.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", mfc="white", mec=BLUE, mew=0.95,
                   markersize=3.8, label="Year +15 (n = 7;\noutside 5\u201314 y)")
        ],
        loc="lower left", frameon=False, fontsize=5.6, handletextpad=0.25, borderaxespad=0.35,
    )
    style_ax(ax)
    plt.setp(ax.get_xticklabels(), visible=False)

    # Risk-set support strip (treated counts & comparator counts at key event years)
    ax_tbl.set_facecolor("white")
    for sp in ("top", "right", "left", "bottom"):
        ax_tbl.spines[sp].set_visible(False)
    ax_tbl.set_yticks([])
    ticks_show = [-8, -6, -4, -2, 0, 2, 4, 6, 8, 10, 12, 14]
    ax_tbl.set_xticks(ticks_show)
    ax_tbl.set_xticklabels([uminus(str(t)) for t in ticks_show], fontsize=7.2)
    ax_tbl.tick_params(axis="x", length=2.5, width=0.6, colors=BLACK)
    ax_tbl.set_xlabel("Years relative to organised programme adoption", fontsize=8.6)
    ax_tbl.set_ylim(0, 2.3)

    by_e = {r["e"]: r for r in es}
    ax_tbl.text(-9.2, 1.55, "Treated n:", fontsize=6.1, fontweight="bold", ha="right", va="center", color=BLACK)
    ax_tbl.text(-9.2, 0.55, "Ctrl min:", fontsize=6.1, fontweight="bold", ha="right", va="center", color=GREY)
    for t in ticks_show:
        if t in by_e and t != -1:
            ax_tbl.text(t, 1.55, str(by_e[t]["n_treated"]), fontsize=6.1, ha="center", va="center", color=BLACK)
            ax_tbl.text(t, 0.55, str(by_e[t]["ctrl_min"]), fontsize=6.1, ha="center", va="center", color=GREY)

    # Panel (b): Diagnostic specificity & estimator contrasts (spanning both rows on right)
    ax2 = fig.add_subplot(gs[:, 1])
    sc = d["screening"]
    tw = d["twfe_poisson"]
    etwfe_c50 = r_xver["wooldridge_poisson_etwfe"]["adopters30_C50"]

    specs = [
        ("Breast, 50\u201369 y (30 adopters,\nfixed-cell bootstrap)", sc["c50_primary"]["mature_fixed_cell"], BLUE),
        ("Breast, 50\u201369 y (multiplicity-\nrecomputed bootstrap)", sc["c50_primary"]["mature_multiplicity"], SKY),
        ("Breast, \u22652 treated/cell\n(30 adopters)", sc["c50_multisite"]["mature_fixed_cell"], BLUE),
        ("Breast, alternative rollout\nyears (30 adopters)", sc["c50_alt_dates"]["mature_fixed_cell"], BLUE),
        ("Strict age-50+ contrast\n(25 adopters, 50\u201369 vs 40\u201349)", sc["strict25_ddd"]["mature_fixed_cell"], GREEN),
        ("Paired Breast vs Pancreas\n(common support, 71 cells)", sc["cs_paired_c50_vs_c25"]["mature_fixed_cell"], VERM),
        ("Paired Breast vs Ovary\n(common support, 71 cells)", sc["cs_paired_c50_vs_c56"]["mature_fixed_cell"], ORANGE),
        ("Corrected TWFE Poisson\n(explicit \u226515 y bin, C50)", tw["corrected_ge15_C50"], BLACK),
        ("Wooldridge Poisson ETWFE\n(cohort \u00d7 time, C50)", {
            "pct": etwfe_c50["pct"], "lo": etwfe_c50["lo"], "hi": etwfe_c50["hi"],
            "pct_fmt": fmt_pct(etwfe_c50["pct"], 1),
        }, BLACK),
    ]
    ypos = np.arange(len(specs))[::-1].astype(float)
    xs = []
    for i, (lab, rec, col) in enumerate(specs):
        pct = rec["pct"]
        lo = rec.get("perc_lo", rec.get("lo"))
        hi = rec.get("perc_hi", rec.get("hi"))
        pfmt = fmt_pct(pct, 1)
        ax2.errorbar(
            pct, ypos[i], xerr=[[pct - lo], [hi - pct]],
            fmt="o", color=col, ecolor=col, elinewidth=0.95, capsize=2.1,
            capthick=0.85, markersize=4.0, zorder=3, clip_on=False,
        )
        if lab.startswith("Paired Breast vs Ovary"):
            ax2.text(pct - 1.2, ypos[i] + 0.22, pfmt, fontsize=6.4, color=col, ha="right", va="bottom", fontweight="bold")
        elif lab.startswith("Paired Breast vs Pancreas"):
            ax2.text(pct + 0.8, ypos[i] + 0.22, pfmt, fontsize=6.4, color=col, ha="left", va="bottom", fontweight="bold")
        else:
            ax2.text(pct, ypos[i] + 0.22, pfmt, fontsize=6.4, color=col, ha="center", va="bottom", fontweight="bold")
        xs.extend([lo, hi])

    ax2.axhline(4.5, color=GREY, lw=0.45, ls=(0, (2, 2)), zorder=1)
    ax2.axhline(1.5, color=GREY, lw=0.45, ls=(0, (2, 2)), zorder=1)
    zero_line(ax2, "v")
    ax2.set_yticks(ypos)
    ax2.set_yticklabels([s[0] for s in specs], fontsize=6.6)
    ax2.set_xlabel("Mortality change or relative contrast, years 5\u201314 (%)", fontsize=8.6)
    ax2.set_title("(b) Specificity, support, and count-model contrasts", loc="left", fontsize=8.8, fontweight="bold", pad=6)
    ax2.set_xlim(min(xs) - 3.5, max(xs) + 4.5)
    ax2.set_ylim(-0.6, len(specs) - 0.1)
    style_ax(ax2)
    save(fig, "Figure_3")


def figure_4(d):
    fig, axes = plt.subplots(
        1, 3, figsize=(MM, 4.45), constrained_layout=True,
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.12]},
    )
    pol = pd.read_csv(RES / "screening_policy_table_77_verified.csv").set_index("iso3")
    c50 = d["screening"]["c50_primary"]

    # Panel (a): Leave-one-country-out
    ax = axes[0]
    loo = sorted(c50["loo"], key=lambda r: r["pct"])
    y = np.arange(len(loo))
    ax.scatter([r["pct"] for r in loo], y, s=16, color=BLUE, zorder=3, clip_on=False)
    mat = c50["mature_fixed_cell"]
    ax.axvline(mat["pct"], color=BLACK, lw=0.95, zorder=4)
    ax.axvline(mat["perc_lo"], color=GREY, lw=0.6, ls=(0, (2.5, 2)), zorder=1)
    ax.axvline(mat["perc_hi"], color=GREY, lw=0.6, ls=(0, (2.5, 2)), zorder=1)
    zero_line(ax, "v", lw=0.65)

    lo_r, hi_r = loo[0], loo[-1]
    ax.annotate(
        f"Omit {pol.loc[lo_r['iso3'], 'country_name']}\n({fmt_pct(lo_r['pct'], 1)})",
        xy=(lo_r["pct"], 0), xytext=(-8.8, 2.8),
        fontsize=6.0, color=BLACK, ha="left", va="center",
        arrowprops={"arrowstyle": "-", "color": GREY, "lw": 0.6},
    )
    ax.annotate(
        f"Omit\n{pol.loc[hi_r['iso3'], 'country_name']}\n({fmt_pct(hi_r['pct'], 1)})",
        xy=(hi_r["pct"], len(loo) - 1), xytext=(-15.1, len(loo) - 6.0),
        fontsize=6.0, color=BLACK, ha="left", va="center",
        arrowprops={"arrowstyle": "-", "color": GREY, "lw": 0.6},
    )
    ax.text(-8.8, 14.5, f"Full:\n{mat['pct_fmt']}", fontsize=6.2, color=BLACK, ha="left", va="center")
    ax.text(mat["perc_lo"] + 0.35, 29.2, "95%\nCI", fontsize=5.9, color=GREY, ha="left", va="top")
    ax.text(-0.35, 29.2, "Null\n(0%)", fontsize=5.8, color=BLACK, ha="right", va="top")

    ax.set_yticks([])
    ax.set_ylabel("30 adopting countries (ordered)", fontsize=8.4)
    ax.set_xlabel("Mature-window estimate (%)", fontsize=8.4)
    ax.set_title("(a) Leave-one-country-out", loc="left", fontsize=8.9, fontweight="bold", pad=6)
    ax.set_xlim(min(mat["perc_lo"], lo_r["pct"]) - 1.4, 2.0)
    ax.set_ylim(-1.8, len(loo) + 1.2)
    style_ax(ax)

    # Panel (b): Covariance-based Rambachan & Roth Delta^RM(M) folded-normal sensitivity bounds
    ax = axes[1]
    rr = c50["rambachan_roth_delta_rm"]
    curve = rr["curve"]
    ms = np.array([r["M"] for r in curve], dtype=float)
    los = np.array([r["lo"] for r in curve], dtype=float)
    his = np.array([r["hi"] for r in curve], dtype=float)

    ax.fill_between(ms, los, his, color=SKY, alpha=0.22, zorder=2)
    ax.plot(ms, los, color=BLUE, lw=1.0, marker="o", ms=3.0, zorder=3)
    ax.plot(ms, his, color=BLUE, lw=1.0, marker="o", ms=3.0, zorder=3)
    ax.axhline(mat["pct"], color=BLACK, lw=0.75, ls=(0, (3, 2)), zorder=3)
    zero_line(ax, "h", lw=0.7)
    ax.axvline(rr["breakdown_M"], color=VERM, lw=0.85, ls=(0, (2, 1.5)), zorder=4)
    ax.annotate(
        f"Breakdown\nM = {rr['breakdown_M_fmt']}",
        xy=(rr["breakdown_M"], 0.0), xytext=(0.48, 52.0),
        fontsize=6.6, color=VERM, fontweight="bold", ha="left", va="center",
        arrowprops={"arrowstyle": "->", "color": VERM, "lw": 0.75},
    )
    ax.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax.set_xticklabels(["0.0", "0.5", "1.0", "1.5", "2.0"], fontsize=7.4)
    ax.set_xlabel("Relative-magnitude bound (M)", fontsize=8.4)
    ax.set_ylabel("Relative-magnitude 95% CI (%)", fontsize=8.4)
    ax.set_title("(b) Parallel-trends sensitivity", loc="left", fontsize=8.9, fontweight="bold", pad=6)
    ax.set_xlim(-0.08, 2.12)
    ax.set_ylim(min(los) - 8, max(his) + 12)
    style_ax(ax)

    # Panel (c): Age-40 invitation descriptive ASCM (Japan=2004, clean donor pool)
    ax = axes[2]
    units = d["ascm_c50"]["units"]
    order = ["SWE", "ISL", "KOR", "JPN"]
    names, pts, pvals = [], [], []
    for iso in order:
        u = units[iso]
        sn = "Rep. of Korea" if iso == "KOR" else u["country_name"]
        sub_note = f"{u['g_year']}" if iso != "JPN" else f"{u['g_year']}*"
        names.append(f"{sn}\n({sub_note})")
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
        ax.scatter(p, yv, s=34, color=col, zorder=3, clip_on=False)
        lbl = f"{fmt_pct(p, 1)} ({pv})"
        if p >= 25:
            ax.text(p - 2.0, yv + 0.24, lbl, fontsize=6.1, color=col, ha="right", va="bottom", fontweight="bold")
        elif p < -4:
            ax.text(2.2, yv + 0.16, lbl, fontsize=6.1, color=col, ha="left", va="bottom")
        else:
            ax.text(max(p, 0) + 2.2, yv + 0.22, lbl, fontsize=6.1, color=col, ha="left", va="bottom")

    ax.axhline(0.5, color=GREY, lw=0.45, ls=(0, (2, 2)), zorder=1)
    ax.set_yticks(ypos)
    ax.set_yticklabels(names, fontsize=7.1)
    ax.set_xlabel("Mature gap vs synthetic control (%)", fontsize=8.4)
    ax.set_title("(c) Age-40 invitation (ASCM)", loc="left", fontsize=8.9, fontweight="bold", pad=6)
    ax.set_xlim(-22, 68)
    ax.set_ylim(-0.62, len(pts) - 0.28)
    ax.text(67, -0.54, "*Japan yrs 5\u201319 (to 2023)", fontsize=5.8, color=GREY, ha="right", va="bottom", style="italic")
    style_ax(ax)
    save(fig, "Figure_4")


def figure_5(d):
    fig, axes = plt.subplots(2, 2, figsize=(MM, 5.40), constrained_layout=True, sharex=True)
    order = ["SWE", "ISL", "KOR", "JPN"]
    tags = ["(a)", "(b)", "(c)", "(d)"]
    units = d["ascm_c50"]["units"]

    for ax, iso, tag in zip(axes.ravel(), order, tags):
        u = units[iso]
        tr = sorted(u["trajectory"], key=lambda r: r["e"])
        # Insert NaN break whenever consecutive years have a gap > 1 (e.g. Korea missing pre-period year)
        e_plot, g_plot = [], []
        for idx, r in enumerate(tr):
            if idx > 0 and (r["e"] - tr[idx - 1]["e"]) > 1:
                e_plot.append(np.nan)
                g_plot.append(np.nan)
            e_plot.append(float(r["e"]))
            g_plot.append(float(r["gap_pct"]))
        e_arr = np.array(e_plot, dtype=float)
        g_arr = np.array(g_plot, dtype=float)

        ax.axvline(0.0, color=GREY, lw=0.65, ls=(0, (2.5, 2)), zorder=1)
        ax.axvline(5.0, color=GREY, lw=0.5, ls=(0, (1.2, 2.2)), zorder=1)
        zero_line(ax)

        col = VERM if iso == "KOR" else BLUE
        ax.plot(e_arr, g_arr, color=col, lw=1.05, zorder=3)
        ax.plot(e_arr, g_arr, color=col, marker="o", ms=2.4, lw=0, zorder=4)

        win_txt = f"Yrs {u['mature_e_min']}\u2013{u['mature_e_max']}"
        ax.set_title(f"{tag} {u['country_name']} (adopted {u['g_year']})", loc="left", fontsize=9.0, fontweight="bold", pad=5)
        lo, hi = float(np.nanmin(g_arr)), float(np.nanmax(g_arr))
        pad_lo, pad_hi = pad_limits(min(lo, 0.0), max(hi, 0.0), 0.22)
        ax.set_ylim(pad_lo, pad_hi + 0.16 * (pad_hi - pad_lo))

        ax.text(
            0.02, 0.96,
            f"{win_txt}: {u['mature_fmt']}\n"
            f"{u['p_mature_fmt']} | {u['n_donors']} donors\n"
            f"Pre-RMSPE: {u['pre_rmspe_fmt']}",
            transform=ax.transAxes, fontsize=6.4, color=BLACK,
            ha="left", va="top", linespacing=1.22,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2, "alpha": 0.92},
            zorder=5,
        )
        style_ax(ax)

    for ax in axes[1, :]:
        ax.set_xlabel("Years relative to age-40 screening adoption", fontsize=8.8)
    for ax in axes[:, 0]:
        ax.set_ylabel("Mortality gap vs synthetic control (%)", fontsize=8.8)
    save(fig, "Figure_5")


def figure_s1(d):
    fig, ax = plt.subplots(figsize=(MM, 3.90), constrained_layout=True)
    c = pd.read_csv(RES / "country_drift_mortality_77_profiled.csv")
    vals = c["gap_pp"].to_numpy()
    ps = d["profiled_77_summary"]

    ax.hist(vals, bins=18, color=BLUE, edgecolor="white", linewidth=0.5, alpha=0.9, zorder=2)
    ax.axvline(0.0, color=BLACK, lw=0.8, zorder=3)
    ax.axvline(d["mortality_cxa"]["gap"]["pp"], color=VERM, lw=1.15, zorder=4)
    ax.axvline(ps["median_gap_pp"], color=GREEN, lw=1.05, ls=(0, (3, 2)), zorder=4)

    handles = [
        Line2D([0], [0], color=VERM, lw=1.2, label=f"Joint pooled gap ({d['mortality_cxa']['gap']['pp_short']} pp/y)"),
        Line2D([0], [0], color=GREEN, lw=1.1, ls=(0, (3, 2)), label=f"Population median ({ps['median_fmt']} pp/y)"),
        Line2D([0], [0], color=BLACK, lw=0.85, label="No difference (0)"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=7.6, loc="upper left", borderpad=0.2)
    ax.text(
        0.02, 0.65,
        f"Profiled populations: {ps['n_estimable']} of {ps['n_total']}\n"
        f"IQR: {ps['iqr_fmt']} pp/y\n"
        f"Negative gap: {ps['n_negative']}/{ps['n_total']} populations",
        transform=ax.transAxes, fontsize=7.3, color=BLACK, ha="left", va="top", linespacing=1.3,
    )
    ax.set_xlabel("Mortality drift difference, ages 20\u201349 minus 50\u201374 (percentage points per year)", fontsize=8.8)
    ax.set_ylabel("Number of countries and territories", fontsize=8.8)
    ax.set_title("Population-specific mortality drift differences across all 77 countries and territories", loc="left", fontsize=9.1, fontweight="bold", pad=6)
    ax.set_xlim(*pad_limits(float(vals.min()), float(vals.max()), 0.08))
    style_ax(ax)
    save(fig, "Figure_S1")


def figure_s2(d):
    fig, ax = plt.subplots(figsize=(MM, 4.00), constrained_layout=True)
    c = pd.read_csv(RES / "post_covid_deviation_63.csv")
    data = [c["dev_early"].to_numpy(), c["dev_late"].to_numpy()]
    comp = c["complete_5yr"].to_numpy() == 1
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
        patch.set_alpha(0.32)

    for pos, vals, col in [(1, data[0], BLUE), (2, data[1], VERM)]:
        jitter = rng.uniform(-0.11, 0.11, size=len(vals))
        ax.scatter(pos + jitter[comp], vals[comp], s=18, color=col, alpha=0.9, edgecolors=BLACK, linewidths=0.4, zorder=4)
        ax.scatter(pos + jitter[~comp], vals[~comp], s=16, facecolors="white", edgecolors=col, linewidths=0.8, zorder=3)

    zero_line(ax)
    cov = d["covid"]
    ax.text(
        1.0, float(np.max(data[0])) + 4.5,
        f"Median {cov['early']['median_fmt']} (IQR {cov['early']['iqr_fmt']}; {cov['early']['p_fmt']})",
        fontsize=7.1, color=BLUE, ha="center", va="bottom", fontweight="bold",
    )
    ax.text(
        2.0, float(np.max(data[1])) + 4.5,
        f"Median {cov['late']['median_fmt']} (IQR {cov['late']['iqr_fmt']}; {cov['late']['p_fmt']})",
        fontsize=7.1, color=VERM, ha="center", va="bottom", fontweight="bold",
    )

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=GREY, markeredgecolor=BLACK, markersize=4.5,
               label=f"All 5 years 2020\u20132024 (n = {cov['n_complete_5yr']})"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=GREY, markeredgewidth=0.9, markersize=4.5,
               label=f"Partial 2\u20134 years (n = {cov['n_partial_post']})"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=7.0, loc="lower right", borderpad=0.25)

    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Ages 20\u201349 years", "Ages 50\u201374 years"], fontsize=8.5)
    ax.set_ylabel("Deviation from 2010\u20132019 log-linear trend (%)", fontsize=8.8)
    ax.set_title(f"Breast cancer mortality in 2020\u20132024 relative to preceding trend ({cov['n_populations']} populations)", loc="left", fontsize=9.1, fontweight="bold", pad=6)
    allv = np.concatenate(data)
    ax.set_ylim(float(allv.min()) - 10.0, float(allv.max()) + 16.0)
    style_ax(ax)
    save(fig, "Figure_S2")


def main():
    import sys
    d = json.loads((RES / "natcomm_v3_results.json").read_text(encoding="utf-8"))
    r_xver = json.loads((RES / "natcomm_v3_r_cross_verify.json").read_text(encoding="utf-8"))
    only = None
    if len(sys.argv) >= 3 and sys.argv[1] == "--only":
        only = set(sys.argv[2].split(","))
    dispatch = [
        ("figure_1", lambda: figure_1(d)),
        ("figure_2", lambda: figure_2(d)),
        ("figure_3", lambda: figure_3(d, r_xver)),
        ("figure_4", lambda: figure_4(d)),
        ("figure_5", lambda: figure_5(d)),
        ("figure_s1", lambda: figure_s1(d)),
        ("figure_s2", lambda: figure_s2(d)),
    ]
    ran = []
    for name, fn in dispatch:
        if only is None or name in only:
            fn()
            ran.append(name)
    print(f"Generated v3.0 Nature Communications vector PDFs and 300-DPI PNG previews: {', '.join(ran)}.")


if __name__ == "__main__":
    main()
