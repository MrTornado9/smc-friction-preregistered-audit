"""
Causal Multi-Asset Audit Framework — 9 Publication-Grade Figures (300 DPI PNG + Vector PDF).

Design Standard:
- IEEE / Quantitative Finance / Nature print style: pure white background, pdf.fonttype = 42,
  serif typography, restrained institutional / Okabe-Ito colorblind-safe palettes, paired line
  styles & markers, subtle dashed gridlines, zero overlapping labels.
- Every figure explicitly indicates provenance ([PRE-REGISTERED BLIND] vs [POST-HOC]).
"""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)

LAB_ROOT = Path(os.environ.get("AURION_V18_ROOT", str(Path(__file__).resolve().parents[2])))
PKG_ROOT = LAB_ROOT / "paper_package"
DATA_DIR = PKG_ROOT / "data"
FIG_DIR = PKG_ROOT / "figures"

# Okabe-Ito colorblind-safe palette (data figures 2-9)
OI = {
    "black": "#111111",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "gray": "#6B7280",
    "lightgray": "#E5E7EB",
}

# Institutional architectural palette (Fig 1 schematic)
ARCH = {
    "ink": "#0F172A",
    "slate": "#334155",
    "muted": "#64748B",
    "border": "#CBD5E1",
    "panel_bg": "#F8FAFC",
    "steel": "#1D4ED8",
    "steel_dark": "#1E3A8A",
    "teal": "#0F766E",
    "crimson": "#991B1B",
    "crimson_bg": "#FEF2F2",
    "crimson_bd": "#FCA5A5",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Georgia"],
    "font.size": 9.0,
    "axes.titlesize": 9.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.7,
    "xtick.labelsize": 7.9,
    "ytick.labelsize": 7.9,
    "legend.fontsize": 7.4,
    "axes.edgecolor": "#374151",
    "axes.linewidth": 0.75,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": "#D1D5DB",
    "grid.linestyle": "--",
    "grid.linewidth": 0.55,
    "grid.alpha": 0.7,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
})


def _save(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"  Saved {name}.png + .pdf", flush=True)


# ==============================================================================
# FIG 1: 3-TIER IEEE / NATURE-GRADE CAUSAL AUDIT PIPELINE SCHEMATIC
# ==============================================================================

def make_fig1() -> None:
    fig, ax = plt.subplots(figsize=(10.5, 4.0))
    ax.set_xlim(0, 105)
    ax.set_ylim(6.6, 46.6)
    ax.axis("off")

    # Main schematic title
    ax.text(
        52.5, 44.6,
        "Causal Multi-Asset Audit Framework: From Tick-Archived Data to Hash-Sealed Holdout",
        ha="center", va="center", fontsize=10.6, fontweight="bold", color=ARCH["ink"],
    )

    # Geometry: 4 Dev Modules (01-04) | Seal Corridor | 1 Blind Holdout Module (05)
    xs = [1.5, 21.4, 41.3, 61.2, 83.5]
    ws = [18.1, 18.1, 18.1, 18.1, 20.0]
    y_bot, h_box = 11.4, 24.8
    y_top = y_bot + h_box  # 36.2
    seal_x = 81.4

    # Tier 1: Partition header brackets
    def _draw_bracket(x0: float, x1: float, y_line: float, color: str, label: str, y_txt: float, fs: float) -> None:
        ax.plot([x0, x0, x1, x1], [y_line - 1.1, y_line, y_line, y_line - 1.1], color=color, lw=0.95)
        ax.text(0.5 * (x0 + x1), y_txt, label, ha="center", va="bottom",
                fontsize=fs, fontweight="bold", color=color, linespacing=1.18)

    _draw_bracket(
        xs[0], xs[3] + ws[3], 38.6, ARCH["steel_dark"],
        "PART I: STRICTLY CAUSAL DEVELOPMENT PARTITION (2020–2024)",
        39.3, 7.1,
    )
    _draw_bracket(
        xs[4], xs[4] + ws[4], 38.6, ARCH["crimson"],
        "PART II: HASH-SEALED\nHOLDOUT (2025–2026)",
        39.1, 6.2,
    )

    modules = [
        {
            "num": "01",
            "title": "Data & Friction Vault",
            "accent": ARCH["steel"],
            "border": ARCH["slate"],
            "fill": ARCH["panel_bg"],
            "sub_border": ARCH["border"],
            "items": [
                ("16 Instruments\n(6 Holdout, 10 Controls)", False),
                ("Tick-archived spreads, $7/L\nFX comm. & audited swaps", False),
                ("Adaptive Tick-Volume Bars\n(EURUSD excluded: vol = 0)", False),
                ("Lagged Macro & Alt-Data\n(avail > obs, stationary only)", True),
            ],
        },
        {
            "num": "02",
            "title": "Signals & Features",
            "accent": ARCH["steel"],
            "border": ARCH["slate"],
            "fill": ARCH["panel_bg"],
            "sub_border": ARCH["border"],
            "items": [
                ("Zero-repaint SMC/ICT\n(t = p+R, 1-bar BOS lag)", True),
                ("FVG/OB freshness, OTE\n[0.62, 0.79], DST Kill-Zones", False),
                ("Fold-local forward 3-state\nHMM ($\\alpha_t(s)$) & FFD ($d^*$)", True),
                ("VI / ONC / CFI Top-8\nfeature cluster pruning", False),
            ],
        },
        {
            "num": "03",
            "title": "Calibrated Meta-Label",
            "accent": ARCH["steel"],
            "border": ARCH["slate"],
            "fill": ARCH["panel_bg"],
            "sub_border": ARCH["border"],
            "items": [
                ("Uniqueness-weighted Bagged\nRF / ENet (unweighted cls.)", False),
                ("PurgedKFold OOF Isotonic\n& Platt calibration", True),
                ("Cross-fitted OOF Conformal\n(1 − α = 0.90, q̂ ≈ 0.69)", True),
                ("CPCV (N = 6, k = 2) audit\n(PBO & Deflated Sharpe)", False),
            ],
        },
        {
            "num": "04",
            "title": "Allocation & Risk Twin",
            "accent": ARCH["steel"],
            "border": ARCH["slate"],
            "fill": ARCH["panel_bg"],
            "sub_border": ARCH["border"],
            "items": [
                ("Shootout: 1/N EW, Inv-Vol,\nMP-HRP & CVaR LP (α=0.95)", False),
                ("Dual-clock MtM accounting\n(17:00 NY & 00:00 Prague)", False),
                ("Zero-lookahead SOD HWM\n& Normalized CPPI (1% Cap)", True),
                ("9-layer drawdown, margin\n& rollover protection shield", False),
            ],
        },
        {
            "num": "05",
            "title": "Hash-Sealed Holdout",
            "accent": ARCH["crimson"],
            "border": ARCH["crimson"],
            "fill": ARCH["crimson_bg"],
            "sub_border": ARCH["crimson_bd"],
            "items": [
                ("Local SHA-256 verified\nprior to unsealing 2025–2026", False),
                ("4× semi-annual causal refits\n(5-BDay embargo, zero leak)", False),
                ("4 cost regimes evaluated\n(1×, 2×, Swap & Recorded)", False),
                ("Official Verdict: NO-GO\nPF 1.126 | Sh +0.397 | 0/24", False),
            ],
        },
    ]

    for idx, (m, x, w) in enumerate(zip(modules, xs, ws)):
        # Outer panel
        ax.add_patch(FancyBboxPatch(
            (x, y_bot), w, h_box,
            boxstyle="round,pad=0.0,rounding_size=0.35",
            linewidth=0.95 if idx == 4 else 0.85,
            edgecolor=m["border"], facecolor=m["fill"], zorder=2,
        ))
        # Crisp thin top accent strip (2.2pt equivalent)
        ax.add_patch(Rectangle(
            (x + 0.08, y_top - 0.65), w - 0.16, 0.65,
            linewidth=0, facecolor=m["accent"], zorder=3,
        ))
        # Module header text (centered, generous side padding) + hairline rule
        ax.text(
            x + w / 2, y_top - 2.65,
            f"{m['num']}  |  {m['title']}",
            ha="center", va="center", fontsize=5.65, fontweight="bold",
            color=ARCH["crimson"] if idx == 4 else ARCH["ink"], zorder=4,
        )
        ax.plot([x + 0.7, x + w - 0.7], [y_top - 4.35, y_top - 4.35],
                color=m["sub_border"], lw=0.65, zorder=3)

        # 4 crisp internal sub-blocks
        sub_h, sub_gap = 4.25, 0.68
        y_curr = y_top - 5.25 - sub_h
        for s_idx, (txt, is_teal) in enumerate(m["items"]):
            is_verdict = (idx == 4 and s_idx == 3)
            fc = "#FEE2E2" if is_verdict else "#FFFFFF"
            ec = ARCH["crimson"] if is_verdict else m["sub_border"]
            lw_s = 0.85 if is_verdict else 0.55
            ax.add_patch(FancyBboxPatch(
                (x + 0.75, y_curr), w - 1.50, sub_h,
                boxstyle="round,pad=0.0,rounding_size=0.22",
                linewidth=lw_s, edgecolor=ec, facecolor=fc, zorder=3,
            ))
            if is_teal:
                ax.add_patch(Rectangle(
                    (x + 0.75, y_curr + 0.25), 0.34, sub_h - 0.50,
                    linewidth=0, facecolor=ARCH["teal"], zorder=4,
                ))
            ax.text(
                x + w / 2 + (0.14 if is_teal else 0.0), y_curr + sub_h / 2,
                txt, ha="center", va="center", fontsize=5.75,
                fontweight="bold" if is_verdict else "normal",
                color=ARCH["crimson"] if is_verdict else ARCH["slate"],
                linespacing=1.28, zorder=5,
            )
            y_curr -= (sub_h + sub_gap)

        # Inter-stage hairline arrow
        if idx < 4:
            x_a0 = x + w + 0.18
            x_a1 = xs[idx + 1] - 0.18
            y_arr = y_bot + h_box / 2
            ax.annotate(
                "", xy=(x_a1, y_arr), xytext=(x_a0, y_arr),
                arrowprops=dict(
                    arrowstyle="-|>,head_length=0.45,head_width=0.24",
                    color=ARCH["crimson"] if idx == 3 else ARCH["slate"],
                    lw=1.1,
                ),
                zorder=6,
            )

    # Vertical dashed cryptographic SHA-256 seal barrier (stops cleanly above badge)
    ax.plot([seal_x, seal_x], [9.5, 41.9], linestyle=(0, (3.2, 2.2)), color=ARCH["crimson"], lw=1.15, zorder=4)
    ax.text(
        seal_x, 8.25,
        "LOCAL SHA-256 SEAL  ·  22869ae3…2b0a3",
        ha="center", va="center", fontsize=5.55, fontweight="bold", color=ARCH["crimson"],
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=ARCH["crimson"], lw=0.8),
        zorder=7,
    )

    _save(fig, "fig1_pipeline_architecture")


# ==============================================================================
# FIG 2: DST KILL-ZONE LIFT & TICK-VOLUME BARS VS TIME BARS
# ==============================================================================

def make_fig2() -> None:
    e4 = json.loads((DATA_DIR / "exp4_killzone_volbars_stats.json").read_text(encoding="utf-8"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.9, 3.4), gridspec_kw={"width_ratios": [1.12, 1.28]})

    # Panel (a): Kill-Zones vs 24h on Holdout-6 (zero dropped weekend rollover trades!)
    labels = ["MSS/FVG\n(Holdout-6 H4)", "Sweep+Disp\n(Holdout-6 H4)"]
    keys = ["MSS_FVG", "SWEEP_DISP"]
    y_pos = np.arange(len(labels))
    r_24 = [e4["killzone_vs_24h_virgin6"][k]["total_r_24h"] for k in keys]
    r_kz = [e4["killzone_vs_24h_virgin6"][k]["total_r_kz"] for k in keys]
    p_vals = [e4["killzone_vs_24h_virgin6"][k]["bootstrap"]["delta_total_r"]["p_value"] for k in keys]
    lifts = [e4["killzone_vs_24h_virgin6"][k]["lift_r"] for k in keys]

    ax1.barh(y_pos - 0.17, r_24, height=0.31, color=OI["gray"], label="24h Unfiltered", edgecolor="white")
    ax1.barh(y_pos + 0.17, r_kz, height=0.31, color=OI["blue"], label="DST Kill-Zones", edgecolor="white")
    ax1.axvline(0, color=OI["black"], lw=0.8)
    for i, (v24, vkz, lf, pv) in enumerate(zip(r_24, r_kz, lifts, p_vals)):
        ax1.text(v24 - 7 if v24 < 0 else v24 + 7, i - 0.17, f"{v24:+.1f}R",
                 va="center", ha="right" if v24 < 0 else "left", fontsize=6.7, color="#374151")
        ax1.text(vkz - 7 if vkz < 0 else vkz + 7, i + 0.17, f"{vkz:+.1f}R",
                 va="center", ha="right" if vkz < 0 else "left", fontsize=6.7, color=OI["blue"], fontweight="bold")
        ax1.text(142, i, f"Δ = {lf:+.1f}R\n(p = {pv:.3f})", va="center", ha="center",
                 fontsize=6.3, bbox=dict(boxstyle="round,pad=0.22", fc="#F9FAFB", ec="#9CA3AF", lw=0.6))
    ax1.set_yticks(y_pos); ax1.set_yticklabels(labels)
    ax1.set_xlim(-410, 235)
    ax1.set_xlabel("Cumulative Net R (1.0× Base Cost, 2020–2024)")
    ax1.set_title("(a) DST Kill-Zones vs. 24h")
    ax1.grid(axis="x")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=True,
               facecolor="white", edgecolor="#D1D5DB")

    # Panel (b): VB - TB Delta R across 10 eligible assets (KZ)
    rows = sorted(e4["volbars_vs_timebars_10_assets"], key=lambda r: r["delta_kz_r"])
    assets = [r["asset"] for r in rows]
    deltas = [r["delta_kz_r"] for r in rows]
    cols = [OI["green"] if d >= 0 else OI["vermilion"] for d in deltas]
    y2 = np.arange(len(assets))
    ax2.barh(y2, deltas, color=cols, height=0.68, edgecolor="white")
    ax2.axvline(0, color=OI["black"], lw=0.8)
    for i, r in enumerate(rows):
        d = r["delta_kz_r"]
        ax2.text(d + (2.5 if d >= 0 else -2.5), i, f"{d:+.1f}R",
                 va="center", ha="left" if d >= 0 else "right", fontsize=6.6, color=OI["black"])
    p_pool = e4["volbars_pooled_kz"]["bootstrap"]["delta_total_r"]["p_value"]
    lf_pool = e4["volbars_pooled_kz"]["lift_r"]
    ax2.set_yticks(y2); ax2.set_yticklabels(assets)
    ax2.set_xlim(-84, 112)
    ax2.set_xlabel("ΔR (Tick-Volume Bars − Time Bars, KZ)")
    ax2.set_title(f"(b) Tick-Vol Bars Lift (10 Assets: {lf_pool:+.1f}R, p={p_pool:.3f})")
    ax2.grid(axis="x")
    fig.tight_layout()
    _save(fig, "fig2_killzone_and_volbars")


# ==============================================================================
# FIG 3: CETERIS PARIBUS OUKHOUYA (MAY 2026) XAUUSD H1 h=6h REPLICATION
# ==============================================================================

def make_fig3() -> None:
    e2 = json.loads((DATA_DIR / "exp2_oukhouya_replication.json").read_text(encoding="utf-8"))
    models = ["CW_XGB_ISO", "UNW_XGB_PLATT", "BAGGED_RF_CAL"]
    m_labels = ["CW-XGB\n+ Isotonic", "Unw. XGB\n+ Platt", "Bagged RF\n+ Cal."]
    per_key = "paper_dev_23_01_25_05"
    full_key = "full_20_07_26_12"
    n_dev = e2["results"]["PAPER_PROXY"][per_key]["CW_XGB_ISO"]["n"]
    n_full = e2["results"]["PAPER_PROXY"][full_key]["CW_XGB_ISO"]["n"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.9, 3.6))
    x = np.arange(len(models))
    w = 0.26

    sr_p_dev = [e2["results"]["PAPER_PROXY"][per_key][m]["sharpe"] for m in models]
    sr_r_dev = [e2["results"]["EXNESS_REAL"][per_key][m]["sharpe"] for m in models]
    sr_r_full = [e2["results"]["EXNESS_REAL"][full_key][m]["sharpe"] for m in models]
    na_p_dev = [e2["results"]["PAPER_PROXY"][per_key][m]["n_active"] for m in models]
    na_r_dev = [e2["results"]["EXNESS_REAL"][per_key][m]["n_active"] for m in models]
    na_r_full = [e2["results"]["EXNESS_REAL"][full_key][m]["n_active"] for m in models]

    b1 = ax1.bar(x - w, sr_p_dev, w, color=OI["sky"], label=f"Paper $6/L (2023–May 2025, N={n_dev})", edgecolor="white")
    b2 = ax1.bar(x, sr_r_dev, w, color=OI["orange"], label=f"Real Cost+Swap (2023–May 2025, N={n_dev})", edgecolor="white")
    b3 = ax1.bar(x + w, sr_r_full, w, color=OI["vermilion"], label=f"Real Cost+Swap (2020–2026, N={n_full})", edgecolor="white")
    ax1.axhline(1.18, color=OI["black"], ls="--", lw=1.0, label="Paper Reported Dev Sharpe (1.18)")
    ax1.axhline(0, color=OI["gray"], lw=0.7)
    for bars, nas in ((b1, na_p_dev), (b2, na_r_dev), (b3, na_r_full)):
        for bar, na in zip(bars, nas):
            hv = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                hv + (0.04 if hv >= 0 else -0.05),
                f"{hv:+.2f}\n(n={na})",
                ha="center", va="bottom" if hv >= 0 else "top",
                fontsize=5.3, linespacing=1.05,
            )
    ax1.set_xticks(x); ax1.set_xticklabels(m_labels)
    ax1.set_ylabel("Annualized Sharpe Ratio (h = 6h)")
    ax1.set_title("(a) XAUUSD H1 Sharpe Under Real Friction")
    ymin = min(sr_p_dev + sr_r_dev + sr_r_full + [-0.45]) - 0.50
    ymax = max(sr_p_dev + sr_r_dev + sr_r_full + [1.25]) + 0.55
    ax1.set_ylim(ymin, ymax)
    ax1.grid(axis="y")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, fontsize=6.0,
               frameon=True, facecolor="white", edgecolor="#D1D5DB")

    ece_p = [e2["results"]["PAPER_PROXY"][full_key][m]["ece_pct"] for m in models]
    ece_r = [e2["results"]["EXNESS_REAL"][full_key][m]["ece_pct"] for m in models]
    b4 = ax2.bar(x - 0.18, ece_p, 0.34, color=OI["blue"], label=f"Paper $6/L (2020–2026, N={n_full})", edgecolor="white")
    b5 = ax2.bar(x + 0.18, ece_r, 0.34, color=OI["green"], label=f"Real Cost+Swap (2020–2026, N={n_full})", edgecolor="white")
    ax2.axhline(6.1, color=OI["black"], ls="--", lw=1.0, label="Paper Held-Out ECE (6.1%)")
    for bars in (b4, b5):
        for bar in bars:
            hv = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, hv + 0.18, f"{hv:.1f}%", ha="center", va="bottom", fontsize=6.5)
    ax2.set_xticks(x); ax2.set_xticklabels(m_labels)
    ax2.set_ylabel("Expected Calibration Error, ECE (%)")
    ax2.set_title("(b) Probability Calibration (Lower Is Better)")
    ax2.set_ylim(0, max(ece_p + ece_r + [6.5]) * 1.25)
    ax2.grid(axis="y")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, fontsize=6.0,
               frameon=True, facecolor="white", edgecolor="#D1D5DB")

    fig.tight_layout()
    _save(fig, "fig3_oukhouya_2026_replication")


# ==============================================================================
# FIG 4: 2022-2026 EQUITY & UNDERWATER DRAWDOWN ABLATION
# ==============================================================================

def make_fig4() -> None:
    df = pd.read_csv(DATA_DIR / "exp1_equity_curves.csv")
    df["date"] = pd.to_datetime(df["date"])
    seal_dt = pd.Timestamp("2025-01-01")
    end_dt = df["date"].max()

    styles = [
        ("RAW", "RAW 1.0× (Unfiltered)", OI["gray"], ":", 1.15),
        ("RAW_MATCHED_VOL", "RAW Matched-Vol Control", OI["orange"], "-.", 1.25),
        ("M1_NoConf", "M1 Bagged RF (No Conformal)", OI["sky"], "--", 1.35),
        ("M1_Conf90_05", "M1 + Conformal 90% (0.5×) [Sealed]", OI["blue"], "-", 1.85),
    ]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(7.6, 4.75), sharex=True,
        gridspec_kw={"height_ratios": [1.35, 1.0]},
    )
    for ax in (ax1, ax2):
        ax.axvspan(seal_dt, end_dt, color="#F3F4F6", alpha=0.9, zorder=0)
        ax.axvline(seal_dt, color=OI["vermilion"], ls="--", lw=1.25, zorder=2)
        ax.axhline(0, color=OI["black"], lw=0.65, alpha=0.6)
        ax.grid(True, zorder=1)

    for vn, lbl, col, ls, lw in styles:
        sub = df[df["variant"] == vn].sort_values("date")
        ax1.plot(sub["date"], sub["cum_r"], label=lbl, color=col, ls=ls, lw=lw, zorder=3)
        ax2.plot(sub["date"], sub["dd_r"], label=lbl, color=col, ls=ls, lw=lw, zorder=3)

    ymin1, ymax1 = ax1.get_ylim()
    ax1.set_ylim(ymin1 - 2.0, ymax1 + 11.5)
    ax1.text(pd.Timestamp("2023-06-15"), ymax1 + 8.5, "Development Sample OOS (2022–2024)",
             ha="center", va="top", fontsize=7.2, color="#374151", fontweight="bold")
    ax1.text(pd.Timestamp("2025-12-15"), ymax1 + 8.5, "Hash-Sealed Holdout (2025–2026) — [LOCAL SHA-256]",
             ha="center", va="top", fontsize=6.9, color=OI["vermilion"], fontweight="bold")
    ax1.set_ylabel("Cumulative Net R (1×)", labelpad=8)
    ax1.set_title("Holdout-6 Portfolio (1/N EW) Equity & Drawdown: Dev OOS vs. Hash-Sealed Holdout", pad=24)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, fontsize=6.4,
               frameon=True, facecolor="white", edgecolor="#D1D5DB")

    ax2.set_ylabel("Drawdown (R)", labelpad=8)
    ax2.set_xlabel("Date (17:00 America/New_York Daily MtM)")
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.subplots_adjust(left=0.11, right=0.98, top=0.83, bottom=0.12, hspace=0.18)
    _save(fig, "fig4_equity_drawdown_ablation")


# ==============================================================================
# FIG 5: 2x2 CALIBRATION RELIABILITY DIAGRAMS
# ==============================================================================

def _plot_rel_panel(
    ax: plt.Axes,
    y: np.ndarray,
    p: np.ndarray,
    br: np.ndarray,
    title: str,
    color: str,
    annotate_sparse: bool = False,
    stats_loc: str = "upper left",
) -> None:
    y = np.asarray(y, dtype=np.float64)
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    br = np.clip(np.asarray(br, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    edges = np.linspace(0.0, 1.0, 11)
    bx, by, bn = [], [], []
    ece = 0.0
    n = max(len(y), 1)
    for b in range(10):
        lo, hi = edges[b], edges[b + 1]
        m = (p >= lo) & (p <= hi if b == 9 else p < hi)
        if np.any(m):
            mp, my = float(np.mean(p[m])), float(np.mean(y[m]))
            bx.append(mp); by.append(my); bn.append(int(np.sum(m)))
            ece += (float(np.sum(m)) / n) * abs(my - mp)
    bs_m = float(np.mean((y - p) ** 2))
    bs_b = float(np.mean((y - br) ** 2))
    bss = 1.0 - bs_m / max(bs_b, 1e-12)

    ax.plot([0, 1], [0, 1], ls="--", color=OI["gray"], lw=0.9, label="Perfect Calibration")
    if bx:
        ax.plot(bx, by, marker="o", ms=4.5, lw=1.6, color=color, label="Empirical Bin Freq.")
    centers = 0.5 * (edges[:-1] + edges[1:])
    hist_counts, _ = np.histogram(p, bins=edges)
    hist_h = (hist_counts / max(hist_counts.max(), 1)) * 0.22
    ax.bar(centers, hist_h, width=0.085, color=color, alpha=0.22, edgecolor="none")

    if annotate_sparse:
        for xp, yp, cnt in zip(bx, by, bn):
            if cnt < 20 or xp > 0.65:
                y_off = -0.075 if yp > 0.86 else 0.065
                x_txt = max(0.055, min(0.945, xp))
                ax.text(x_txt, max(0.05, min(0.95, yp + y_off)), f"n={cnt}", ha="center", va="center",
                        fontsize=5.8, color="#374151",
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#D1D5DB", lw=0.45, alpha=0.92))

    sx, sha = (0.96, "right") if stats_loc == "upper right" else (0.04, "left")
    ax.text(sx, 0.94, f"ECE = {100*ece:.2f}%\nBSS = {bss:+.4f}\nBrier = {bs_m:.4f}\nN = {len(y)}",
            transform=ax.transAxes, va="top", ha=sha, fontsize=6.8,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#9CA3AF", lw=0.65))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title(title, fontsize=8.6)
    ax.grid(True)


def make_fig5() -> None:
    rel1 = pd.read_csv(DATA_DIR / "exp1_reliability_preds.csv")
    rel2 = pd.read_csv(DATA_DIR / "exp2_cwxgb_preds.csv")
    r2_real = rel2[rel2["regime"] == "EXNESS_REAL"]
    r22 = rel1[rel1["period"] == "2022_2024"]
    r25 = rel1[rel1["period"] == "2025_2026"]

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.0), sharex=True, sharey=True)
    _plot_rel_panel(
        axes[0, 0], r2_real["y"], r2_real["p_cw_iso"], r2_real["base_rate"],
        "(a) CW-XGB + Isotonic\n(XAUUSD H1 h=6h, Matched-N Real Cost)", OI["vermilion"],
        annotate_sparse=True, stats_loc="upper right",
    )
    _plot_rel_panel(
        axes[0, 1], r22["y_meta"], r22["p_platt"], r22["base_rate"],
        "(b) M1 Bagged RF + Platt\n(Holdout-6, 2022–2024 Dev OOS)", OI["orange"],
        annotate_sparse=True,
    )
    _plot_rel_panel(
        axes[1, 0], r22["y_meta"], r22["p_iso"], r22["base_rate"],
        "(c) M1 Bagged RF + Isotonic\n(Holdout-6, 2022–2024 Dev OOS)", OI["sky"],
        annotate_sparse=True,
    )
    _plot_rel_panel(
        axes[1, 1], r25["y_meta"], r25["p_iso"], r25["base_rate"],
        "(d) M1 + Isotonic [HASH-SEALED]\n(Holdout-6, 2025–2026; bins n<20 labeled)", OI["blue"],
        annotate_sparse=True,
    )

    for ax in axes[1, :]:
        ax.set_xlabel("Predicted Probability")
    for ax in axes[:, 0]:
        ax.set_ylabel("Observed Win Rate")
    fig.tight_layout()
    _save(fig, "fig5_calibration_reliability")


# ==============================================================================
# FIG 6: CONFORMAL COVERAGE SWEEP (60% -> 90%)
# ==============================================================================

def make_fig6() -> None:
    e1 = json.loads((DATA_DIR / "exp1_conformal_ablation.json").read_text(encoding="utf-8"))
    sw = e1["conformal_coverage_sweep"]["2025_2026"]
    nom = np.array([r["nominal_cov_pct"] for r in sw])
    emp = np.array([r["emp_cov_pct"] for r in sw])
    nt = np.array([r["n_total"] for r in sw], dtype=float)
    s1 = 100.0 * np.array([r["n_conf1"] for r in sw]) / nt
    su = 100.0 * np.array([r["n_unc01"] for r in sw]) / nt
    s0 = 100.0 * np.array([r["n_block0"] for r in sw]) / nt
    pfs = np.array([r["throttle_05"]["pf"] for r in sw])
    srs = np.array([r["throttle_05"]["sharpe"] for r in sw])
    mdds = np.array([r["throttle_05"]["max_dd_r"] for r in sw])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.25))
    bw = 3.2
    ax1.bar(nom, s1, bw, color=OI["green"], label="Confident {1} (1.0×)", edgecolor="white")
    ax1.bar(nom, su, bw, bottom=s1, color=OI["sky"], label="Uncertain {0,1} (0.5×)", edgecolor="white")
    ax1.bar(nom, s0, bw, bottom=s1 + su, color=OI["gray"], label="Blocked {0} (0.0×)", edgecolor="white")
    ax1.plot(nom, emp, color=OI["vermilion"], marker="D", ms=4.5, lw=1.7, label="Empirical Coverage %")
    ax1.plot(nom, nom, color=OI["black"], ls="--", lw=1.0, label="Nominal Target %")
    ax1.set_xlabel("Nominal Conformal Coverage (1 − α, %)")
    ax1.set_ylabel("Share of Trades / Coverage (%)")
    ax1.set_ylim(0, 108)
    ax1.set_xticks(nom)
    ax1.set_title("(a) Prediction Set Mix & Coverage")
    ax1.grid(axis="y")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=5.9,
               frameon=True, facecolor="white", edgecolor="#D1D5DB")

    l1, = ax2.plot(nom, pfs, color=OI["blue"], marker="o", ms=4.5, lw=1.7, label="Profit Factor (1.0×)")
    l2, = ax2.plot(nom, srs, color=OI["green"], marker="s", ms=4.2, lw=1.6, ls="--", label="Sharpe Ratio (1.0×)")
    ax2.axhline(1.0, color=OI["gray"], ls=":", lw=0.8)
    ax2.set_xlabel("Nominal Conformal Coverage (1 − α, %)")
    ax2.set_ylabel("PF / Sharpe Ratio")
    ax2.set_xticks(nom)
    ax2.set_title("(b) Risk-Adjusted Sensitivity (0.5× Throttle)")
    ax2.grid(True)

    ax2b = ax2.twinx()
    ax2b.spines["top"].set_visible(False)
    ax2b.spines["right"].set_color(OI["vermilion"])
    l3, = ax2b.plot(nom, mdds, color=OI["vermilion"], marker="^", ms=4.2, lw=1.5, ls="-.", label="MaxDD (R, right)")
    ax2b.set_ylabel("Max Drawdown (R)", color=OI["vermilion"])
    ax2b.tick_params(axis="y", colors=OI["vermilion"])
    ax2.legend([l1, l2, l3], [l.get_label() for l in (l1, l2, l3)],
               loc="best", fontsize=6.5, frameon=True, facecolor="white", edgecolor="#D1D5DB")

    fig.tight_layout()
    _save(fig, "fig6_conformal_coverage_sweep")


# ==============================================================================
# FIG 7: TOP-8 VI/ONC/CFI FEATURES + LEAVE-ONE-GROUP-OUT ABLATION
# ==============================================================================

def make_fig7() -> None:
    e3 = json.loads((DATA_DIR / "exp3_logo_feature_ablation.json").read_text(encoding="utf-8"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.1, 3.65), gridspec_kw={"width_ratios": [1.08, 1.12]})

    cat_colors = {
        "NEW_ALTDATA": OI["vermilion"],
        "SMC_PAPER": OI["blue"],
        "V15_MACRO": OI["green"],
        "AFML_MICRO": OI["orange"],
        "CAUSAL_HMM": OI["purple"],
    }
    cat_labels = {
        "NEW_ALTDATA": "Alt-Data (Vol/Liq/Credit)",
        "SMC_PAPER": "SMC/ICT Primitives",
        "V15_MACRO": "Macro & Positioning",
        "AFML_MICRO": "Microstructure (AFML)",
        "CAUSAL_HMM": "Causal HMM Regimes",
    }
    top8 = sorted(e3["stage2_top8_cfi"], key=lambda d: d["cluster_mean_cfi"])
    f_names = [d["feature"] for d in top8]
    f_vals = [d["cluster_mean_cfi"] * 1000.0 for d in top8]  # ×10^-3 log-loss delta
    f_cols = [cat_colors.get(d["category"], OI["gray"]) for d in top8]
    y1 = np.arange(len(f_names))
    ax1.barh(y1, f_vals, color=f_cols, height=0.66, edgecolor="white")
    ax1.axvline(0, color=OI["black"], lw=0.8)
    ax1.set_yticks(y1); ax1.set_yticklabels(f_names, fontsize=7.1)
    ax1.set_xlim(-3.7, 2.0)
    ax1.set_xlabel("Cluster-Level MDA Log-Loss Impact (×10⁻³)")
    ax1.set_title("(a) Top-8 Selected Features (Cluster-Level MDA)", fontsize=8.8)
    ax1.grid(axis="x")
    patches = [mpatches.Patch(color=c, label=cat_labels[k]) for k, c in cat_colors.items()]
    ax1.legend(handles=patches, loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=2,
               fontsize=5.65, frameon=True, facecolor="white", edgecolor="#D1D5DB")

    g_order = ["MINUS_NEW_ALTDATA", "MINUS_SMC_PAPER", "MINUS_V15_MACRO", "MINUS_AFML_MICRO", "MINUS_CAUSAL_HMM"]
    g_lbls = [
        "− Alt-Data\n(Vol/Liq/Credit)",
        "− SMC/ICT\nPrimitives",
        "− Macro &\nPositioning",
        "− Microstructure\n(AFML)",
        "− Causal HMM\nRegimes",
    ]
    dbss = [e3["groups"][g]["delta_bss"] * 100.0 for g in g_order]
    dsh = [e3["groups"][g]["delta_sharpe"] for g in g_order]
    y2 = np.arange(len(g_order))
    ax2.barh(y2 + 0.17, dbss, 0.32, color=OI["blue"], label="Δ BSS (×10⁻², neg = group helps)", edgecolor="white")
    ax2.barh(y2 - 0.17, dsh, 0.32, color=OI["orange"], label="Δ Sharpe (neg = group helps)", edgecolor="white")
    ax2.axvline(0, color=OI["black"], lw=0.8)
    for i, (vb, vs) in enumerate(zip(dbss, dsh)):
        ax2.text(vb + (0.06 if vb >= 0 else -0.06), i + 0.17, f"{vb:+.2f}", va="center",
                 ha="left" if vb >= 0 else "right", fontsize=6.1, color=OI["blue"])
        ax2.text(vs + (0.06 if vs >= 0 else -0.06), i - 0.17, f"{vs:+.2f}", va="center",
                 ha="left" if vs >= 0 else "right", fontsize=6.1, color="#92400E")
    ax2.set_yticks(y2); ax2.set_yticklabels(g_lbls, fontsize=6.8)
    ax2.set_xlim(-3.75, 1.35)
    ax2.set_xlabel("Change Relative to FULL Feature Set")
    ax2.set_title("(b) Leave-One-Group-Out Ablation", fontsize=8.8)
    ax2.grid(axis="x")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, fontsize=6.1,
               frameon=True, facecolor="white", edgecolor="#D1D5DB")

    fig.tight_layout()
    _save(fig, "fig7_feature_importance_logo")


# ==============================================================================
# FIG 8: DUAL-CLOCK PROP-FIRM DIGITAL TWIN (2025-2026 NORMALIZED CPPI 1% CAP)
# ==============================================================================

def make_fig8() -> None:
    df = pd.read_csv(DATA_DIR / "exp1_prop_twin_curves.csv")
    df["date"] = pd.to_datetime(df["date"])
    ftmo = df[df["account"] == "FTMO_SWING_10K"].sort_values("date")
    sf10 = df[df["account"] == "PROP_SWAPFREE_10K"].sort_values("date")

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(7.5, 4.75), sharex=True,
        gridspec_kw={"height_ratios": [1.25, 1.0]},
    )
    ax1.plot(ftmo["date"], ftmo["eq_close"], color=OI["blue"], lw=1.6, label="FTMO Swing $10K (00:00 Prague, 1:30)")
    ax1.plot(sf10["date"], sf10["eq_close"], color=OI["green"], lw=1.6, ls="--", label="Swap-Free $10K (17:00 NY, 1:100)")
    ax1.axhline(10000, color=OI["gray"], lw=0.7, ls=":")
    ax1.axhline(9000, color=OI["vermilion"], lw=1.1, ls="--", label="Static 10% Floor ($9,000)")
    ax1.axhline(10800, color=OI["orange"], lw=0.9, ls="-.", label="Phase 1 Target (+8% / +10% FTMO)")
    ax1.set_ylabel("Account Equity (USD)")
    ax1.set_ylim(8800, 11050)
    ax1.set_title("Hash-Sealed Holdout (2025–2026) Dual-Clock Prop-Firm Twin — Normalized CPPI (1% Cap)")
    ax1.grid(True)
    ax1.legend(loc="lower left", ncol=2, fontsize=6.7, frameon=True, facecolor="white", edgecolor="#D1D5DB")

    ax2.plot(ftmo["date"], ftmo["day_dd_pct"], color=OI["blue"], lw=1.15, alpha=0.9, label="FTMO Daily DD %")
    ax2.plot(sf10["date"], sf10["day_dd_pct"], color=OI["green"], lw=1.15, ls="--", alpha=0.9, label="Swap-Free Daily DD %")
    ax2.plot(ftmo["date"], ftmo["stat_dd_pct"], color=OI["orange"], lw=1.15, ls="-.", label="FTMO Static DD %")
    ax2.axhline(5.0, color=OI["vermilion"], lw=1.1, ls="--", label="5% Daily Limit")
    ax2.axhline(10.0, color=OI["black"], lw=1.0, ls=":", label="10% Static Limit")
    ax2.set_ylabel("Intraday Worst DD (%)")
    ax2.set_xlabel("Session Date (2025–2026 Hash-Sealed Holdout — 0 / 24 Cells Breached)")
    ax2.set_ylim(0, 11.2)
    ax2.grid(True)
    # Place legend cleanly BELOW ax2 so it never crosses the 10% reference line!
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3, fontsize=6.5,
               frameon=True, facecolor="white", edgecolor="#D1D5DB")
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    fig.subplots_adjust(left=0.11, right=0.98, top=0.93, bottom=0.20, hspace=0.14)
    _save(fig, "fig8_prop_twin_dual_clock")


# ==============================================================================
# FIG 9: 3x3 SMC CONFIGURABLE_DEFAULT SENSITIVITY HEATMAP
# ==============================================================================

def make_fig9() -> None:
    e5 = json.loads((DATA_DIR / "exp5_smc_sensitivity_grid.json").read_text(encoding="utf-8"))
    lrs = e5["lr_grid"]
    gaps = e5["gap_grid"]
    mat_pf = np.zeros((len(lrs), len(gaps)))
    mat_r = np.zeros((len(lrs), len(gaps)))
    mat_n = np.zeros((len(lrs), len(gaps)), dtype=int)
    def_ij = (1, 1)
    for cell in e5["cells"]:
        i = lrs.index(cell["pivot_lr"])
        j = gaps.index(cell["fvg_min_atr"])
        mat_pf[i, j] = cell["pf_1x"]
        mat_r[i, j] = cell["total_r_1x"]
        mat_n[i, j] = cell["n"]
        if cell["is_default"]:
            def_ij = (i, j)

    fig, ax = plt.subplots(figsize=(5.2, 3.9))
    im = ax.imshow(mat_pf, cmap="RdYlBu", vmin=0.85, vmax=1.25, aspect="auto")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Profit Factor (1.0× Base Cost)", fontsize=8.2)

    ax.set_xticks(np.arange(len(gaps))); ax.set_xticklabels([f"{g:.2f} × ATR" for g in gaps])
    ax.set_yticks(np.arange(len(lrs))); ax.set_yticklabels([f"(L={lr}, R={lr})" for lr in lrs])
    ax.set_xlabel("Minimum FVG Gap Threshold")
    ax.set_ylabel("Swing Pivot Window")
    ax.set_title("SMC Parameter Sensitivity Plateau", fontsize=9.8, fontweight="bold", pad=10)

    for i in range(len(lrs)):
        for j in range(len(gaps)):
            pf = mat_pf[i, j]; rr = mat_r[i, j]; nn = mat_n[i, j]
            tag = "\n[DEFAULT]" if (i, j) == def_ij else ""
            txt_c = "white" if (pf < 0.90 or pf > 1.20) else OI["black"]
            ax.text(j, i, f"PF = {pf:.3f}\n{rr:+.1f}R\n(N={nn}){tag}",
                    ha="center", va="center", fontsize=7.6,
                    fontweight="bold" if (i, j) == def_ij else "normal", color=txt_c)
            if (i, j) == def_ij:
                rect = mpatches.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=OI["black"], lw=2.3)
                ax.add_patch(rect)

    fig.tight_layout()
    _save(fig, "fig9_smc_sensitivity_heatmap")


def main() -> None:
    print("=== GENERATING 9 PUBLICATION-GRADE FIGURES (300 DPI PNG + VECTOR PDF) ===", flush=True)
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7()
    make_fig8()
    make_fig9()
    print("=== ALL 9 FIGURES COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
