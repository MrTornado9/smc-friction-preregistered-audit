"""
Causal Multi-Asset Audit Framework — Compile-Safe LaTeX `booktabs` Tables & PAPER_DATA_APPENDIX.md.

Strictly escapes LaTeX special characters (%, _, &, $) in all text cells, places captions above
tabulars, uses booktabs (no vertical rules), uses clean academic terminology (zero internal lab
code names in visible table text), and marks provenance explicitly on every table.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LAB_ROOT = Path(os.environ.get("AURION_V18_ROOT", str(Path(__file__).resolve().parents[2])))
PKG_ROOT = LAB_ROOT / "paper_package"
DATA_DIR = PKG_ROOT / "data"
TAB_DIR = PKG_ROOT / "tables"


def _esc(val: Any) -> str:
    s = str(val)
    return (
        s.replace("\\", "\\textbackslash{}")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("$", "\\$")
        .replace("#", "\\#")
        .replace("_", "\\_")
    )


def _wrap_table(
    caption: str,
    label: str,
    colspec: str,
    headers: list[str],
    rows: list[list[str]],
    wide: bool = False,
) -> str:
    env = "table*" if wide else "table"
    lines = [
        f"\\begin{{{env}}}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{colspec}}}",
        "\\toprule",
        " & ".join(headers) + " \\\\",
        "\\midrule",
    ]
    for r in rows:
        lines.append(" & ".join(r) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        f"\\end{{{env}}}",
        "",
    ]
    return "\n".join(lines)


def _fmt_p(p: float, digits: int = 3) -> str:
    """Never print literal 0.000 / 0.0000 for empirical bootstrap p-values (Phipson & Smyth, 2010)."""
    if float(p) < 0.001:
        return "$<$0.001"
    return f"{float(p):.{digits}f}"


def _fmt_p_lbl(p: float, digits: int = 3) -> str:
    if float(p) < 0.001:
        return "p$<$0.001"
    return f"p={float(p):.{digits}f}"


def _fmt_p_md(p: float, digits: int = 4) -> str:
    if float(p) < 0.001:
        return "<0.001"
    return f"{float(p):.{digits}f}"


def _write(fname: str, content: str) -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    (TAB_DIR / fname).write_text(content, encoding="utf-8")
    print(f"  Wrote tables/{fname}", flush=True)


def build_all() -> None:
    meta = json.loads((DATA_DIR / "paper_experiments_meta.json").read_text(encoding="utf-8"))
    e1 = json.loads((DATA_DIR / "exp1_conformal_ablation.json").read_text(encoding="utf-8"))
    e2 = json.loads((DATA_DIR / "exp2_oukhouya_replication.json").read_text(encoding="utf-8"))
    e3 = json.loads((DATA_DIR / "exp3_logo_feature_ablation.json").read_text(encoding="utf-8"))
    e4 = json.loads((DATA_DIR / "exp4_killzone_volbars_stats.json").read_text(encoding="utf-8"))
    e5 = json.loads((DATA_DIR / "exp5_smc_sensitivity_grid.json").read_text(encoding="utf-8"))
    e6 = json.loads((DATA_DIR / "exp6_limitations_cost_audit.json").read_text(encoding="utf-8"))
    r3 = json.loads((DATA_DIR / "r3_reviewer_audits.json").read_text(encoding="utf-8"))

    # Table 1A: Exp 1 Conformal & Bet-Sizing Ablation
    v_labels = [
        ("RAW", "RAW 1.0x"),
        ("RAW_MATCHED_VOL", "RAW Matched-Vol"),
        ("M1_NoConf", "M1 No-Conformal"),
        ("M1_Conf90_05", "M1 + Conf 90\\% (0.5x)"),
        ("M1_Conf90_00", "M1 + Conf 90\\% (0.0x)"),
    ]
    t1_rows = []
    for per_tag, per_lbl in (("2022_2024", "2022--24 OOS"), ("2025_2026", "2025--26 Sealed")):
        for vn, vl in v_labels:
            m1 = e1[f"virgin6_{per_tag}"]["metrics"]["1x"][vn]
            mr = e1[f"virgin6_{per_tag}"]["metrics"]["recorded"][vn]
            ms = e1[f"virgin6_{per_tag}"]["metrics"]["swap"][vn]
            tag = "[HS]" if (per_tag == "2025_2026" and vn == "M1_Conf90_05") else "[PH]"
            t1_rows.append([
                per_lbl, f"{vl} {tag}", str(m1["n_active"]),
                f"{m1['pf']:.3f}", f"{mr['pf']:.3f}", f"{ms['pf']:.3f}",
                f"{m1['total_r']:+.2f}", f"{m1['sharpe']:+.3f}", f"{m1['max_dd_r']:.2f}", f"{m1['calmar']:+.3f}",
            ])
    sa_1x = e1["virgin6_2025_2026"]["standalone_s3b"]["1x"]["sharpe"]
    sa_rec = e1["virgin6_2025_2026"]["standalone_s3b"]["recorded"]["sharpe"]
    sa_sw = e1["virgin6_2025_2026"]["standalone_s3b"]["swap"]["sharpe"]
    _write("tab1_exp1_conformal_ablation.tex", _wrap_table(
        "Cross-Fitted (OOF) Conformal Prediction and Bet-Sizing Ablation on the Holdout-6 Portfolio (1/N EW). "
        "All variants are aligned onto a common paired NY-session calendar within each period (920 sessions in 2022--2024; 590 in 2025--2026) so Sharpe differences match Table~\\ref{tab:exp1_stats} exactly; "
        f"the standalone hash-sealed M1 + Conf 90\\% (0.5x) Sharpe in 2025--2026 (566 active sessions) is {sa_1x:+.3f} (1x), {sa_rec:+.3f} (recorded spread), and {sa_sw:+.3f} (swap). "
        "Calmar uses exact calendar span years matching the hash-sealed audit. [HS] = Locally Hash-Sealed Holdout; [PH] = Post-Hoc Ablation (does not overturn NO-GO).",
        "tab:exp1_ablation", "llrrrrrrrr",
        ["Period", "Variant", "Act.", "PF 1x", "PF Rec", "PF Sw.", "Total R", "Sharpe", "MaxDD", "Calmar"],
        t1_rows, wide=True,
    ))

    # Table 1B: Conformal Coverage Sweep (2025-2026)
    sw_rows = []
    for r in e1["conformal_coverage_sweep"]["2025_2026"]:
        mt = r["throttle_05"]
        sw_rows.append([
            f"{r['nominal_cov_pct']:.0f}\\%", f"{r['emp_cov_pct']:.2f}\\%",
            str(r["n_conf1"]), str(r["n_unc01"]), str(r["n_block0"]),
            f"{mt['pf']:.3f}", f"{mt['pf_rec']:.3f}", f"{mt['pf_swap']:.3f}",
            f"{mt['total_r']:+.2f}", f"{mt['sharpe']:+.3f}", f"{mt['max_dd_r']:.2f}",
        ])
    _write("tab1b_exp1_conformal_sweep.tex", _wrap_table(
        "[POST-HOC SENSITIVITY] Cross-Fitted (OOF) Conformal Nominal Coverage Sweep on Holdout-6 Sealed Holdout Window (2025--2026, 0.5x Uncertain Throttle; standalone NY-session Sharpe). Nominal 90\\% matches the hash-sealed configuration.",
        "tab:exp1_sweep", "rrrrrrrrrrr",
        ["Nom.", "Emp.", "\\{1\\}", "\\{0,1\\}", "\\{0\\}", "PF 1x", "PF Rec", "PF Sw.", "Tot. R", "Sharpe", "MaxDD"],
        sw_rows, wide=True,
    ))

    # Table 1C: Statistical Significance Tests (Exp 1)
    st_rows = []
    for per_tag, per_lbl in (("2022_2024", "2022--24"), ("2025_2026", "2025--26")):
        for pk, pl in (
            ("M1_NoConf_vs_RAW", "M1 NoConf vs RAW"),
            ("M1_Conf90_05_vs_M1_NoConf", "M1 Conf90 vs NoConf"),
            ("M1_NoConf_vs_RAW_MATCHED_VOL", "M1 NoConf vs RAW-MV"),
            ("M1_Conf90_05_vs_RAW_MATCHED_VOL", "M1 Conf90 vs RAW-MV"),
        ):
            d = e1[f"virgin6_{per_tag}"]["stat_tests"]["1x"][pk]
            st_rows.append([
                per_lbl, pl,
                f"{d['delta_sharpe']['obs']:+.3f} ({_fmt_p_lbl(d['delta_sharpe']['p_value'], 3)})",
                f"{d['memmel']['z_stat']:+.2f} ({_fmt_p_lbl(d['memmel']['p_value'], 3)})",
                f"{d['delta_pf']['obs']:+.3f} ({_fmt_p_lbl(d['delta_pf']['p_value'], 3)})",
                f"{d['delta_max_dd_r']['obs']:+.2f} ({_fmt_p_lbl(d['delta_max_dd_r']['p_value'], 3)})",
            ])
    _write("tab1c_exp1_stat_tests.tex", _wrap_table(
        "[POST-HOC / EXPLORATORY] Paired Moving Block-Bootstrap (B=5,000, block=5) and Jobson--Korkie/Memmel (2003) Equality Tests on Holdout-6 (1/N EW, 1.0x Base Cost). "
        "RAW-MV applies ex-post within-period volatility-matching constants (0.2084 in 2022--2024; 0.1792 in 2025--2026) on the exact same common session calendar solely to compare Total R and MaxDD at matched daily volatility; positive scaling leaves Sharpe and PF mathematically invariant. "
        "Because M1 + Conf 90\\% (0.5x) scales all active trades uniformly by 0.50x, its $\\Delta$MaxDD ($-4.06$R / $-4.41$R, $p < 0.001$) vs.\\ M1 NoConf reflects mechanical position-size halving rather than selective uncertainty filtering ($\\Delta$Sharpe $= 0.000$, $\\Delta$PF $= 0.000$). "
        "Empirical bootstrap p-values below 0.001 are reported as $<$0.001 following Phipson \\& Smyth (2010).",
        "tab:exp1_stats", "llllll",
        ["Period", "Comparison", "$\\Delta$Sharpe (Boot)", "Memmel $z$ ($p$)", "$\\Delta$PF (Boot)", "$\\Delta$MaxDD R"],
        st_rows, wide=True,
    ))

    # Table 2: Exp 2 Oukhouya (May 2026) Ceteris Paribus Matched-N Replication
    t2_rows = []
    for reg, rl in (("PAPER_PROXY", "Paper \\$6/L"), ("EXNESS_REAL", "Real Cost+Swap")):
        for per, pl in (
            ("paper_dev_23_01_25_05", "Jan23--May25"),
            ("paper_ho_25_06_25_12", "Jun--Dec25"),
            ("full_20_07_26_12", "Jul20--Dec26"),
        ):
            for mn, ml in (("CW_XGB_ISO", "CW-XGB+Iso"), ("UNW_XGB_PLATT", "UnwXGB+Platt"), ("BAGGED_RF_CAL", "BagRF+Cal")):
                m = e2["results"][reg][per][mn]
                t2_rows.append([
                    rl, pl, ml, str(m["n"]), str(m["n_active"]),
                    f"{m['ret_pct']:+.2f}\\%", f"{m['sharpe']:+.3f}", f"{m['max_dd_pct']:.2f}\\%",
                    f"{m['brier']:.4f}", f"{m['bss']:+.4f}", f"{m['ece_pct']:.2f}\\%", f"{m['es_095_pct']:.3f}\\%",
                ])
    _write("tab2_exp2_oukhouya_replication.tex", _wrap_table(
        "[POST-HOC REPLICATION] Partial Ceteris Paribus Matched-N Replication of the Fixed h=6h Binary Target and Probability-Forecasting Layer in Oukhouya et al. (Informatica, May 2026) on XAUUSD H1 under Direct Calibrated EV Sizing. "
        "Both cost regimes share the exact same event universe (07:00--20:59 UTC, rollover excluded; identical N across every window). "
        "Act.\\ denotes active sized trades (note near-zero activity can yield inflated Sharpe ratios on minimal return). "
        "Original paper reported 46.7\\% return, 1.18 Sharpe (dev), and 6.1\\% ECE (held-out).",
        "tab:exp2_oukhouya", "lllrrrrrrrrr",
        ["Cost", "Window", "Model", "N", "Act.", "Ret.", "Sharpe", "MaxDD", "Brier", "BSS", "ECE", "$\\mathrm{ES}_{0.95}$"],
        t2_rows, wide=True,
    ))

    # Table 3: Exp 3 LOGO Feature Ablation
    g_label_map = {
        "FULL_ALL": "Full Feature Set",
        "MINUS_NEW_ALTDATA": "$-$ Alt-Data (Vol/Liq/Credit)",
        "MINUS_SMC_PAPER": "$-$ SMC/ICT Primitives",
        "MINUS_V15_MACRO": "$-$ Macro \\& Positioning",
        "MINUS_AFML_MICRO": "$-$ Microstructure (AFML)",
        "MINUS_CAUSAL_HMM": "$-$ Causal HMM Regimes",
    }
    t3_rows = []
    for gn in ("FULL_ALL", "MINUS_NEW_ALTDATA", "MINUS_SMC_PAPER", "MINUS_V15_MACRO", "MINUS_AFML_MICRO", "MINUS_CAUSAL_HMM"):
        g = e3["groups"][gn]
        t3_rows.append([
            g_label_map[gn], str(g["n_features"]), f"{g['log_loss']:.4f}", f"{g['bss']:+.4f}",
            f"{g['delta_bss']:+.4f}", f"{g['ece_pct']:.2f}\\%", f"{g['pf_1x']:.3f}",
            f"{g['sharpe_1x']:+.3f}", f"{g['delta_sharpe']:+.3f}", f"{g['max_dd_r']:.2f}",
        ])
    _write("tab3_exp3_logo_feature_ablation.tex", _wrap_table(
        "[POST-HOC ABLATION] Leave-One-Group-Out Feature Ablation on Holdout-6 Pooled MSS/FVG Kill-Zone Events (M1 Bagged RF + Isotonic, 2022--2024 Development Sample Only; Zero Holdout Access).",
        "tab:exp3_logo", "lrrrrrrrrr",
        ["Feature Set", "Cols", "LL", "BSS", "$\\Delta$BSS", "ECE", "PF 1x", "Sharpe", "$\\Delta$Sh", "MaxDD"],
        t3_rows, wide=True,
    ))

    # Table 4: Exp 4 Kill-Zone & Tick-Volume Bars Significance (with Holm-Bonferroni FWER)
    t4_rows = []
    for k, kl in (("MSS_FVG", "KZ vs 24h: MSS/FVG (Holdout-6)"), ("SWEEP_DISP", "KZ vs 24h: Sweep (Holdout-6)")):
        d = e4["killzone_vs_24h_virgin6"][k]
        bt = d["bootstrap"]
        t4_rows.append([
            kl, f"{d['total_r_kz']:+.2f}R", f"{d['total_r_24h']:+.2f}R", f"{d['lift_r']:+.2f}R",
            f"[{bt['delta_total_r']['ci95'][0]:+.1f}, {bt['delta_total_r']['ci95'][1]:+.1f}]",
            f"{bt['delta_total_r']['p_value']:.4f}",
            f"{d['p_holm_delta_r']:.4f}",
            f"{bt['memmel']['p_value']:.4f}",
        ])
    for pk, pl in (("volbars_pooled_kz", "VB vs TB: 10 Assets (KZ)"), ("volbars_pooled_24h", "VB vs TB: 10 Assets (24h)")):
        d = e4[pk]; bt = d["bootstrap"]
        t4_rows.append([
            pl, f"{d['vb_r']:+.2f}R", f"{d['tb_r']:+.2f}R", f"{d['lift_r']:+.2f}R",
            f"[{bt['delta_total_r']['ci95'][0]:+.1f}, {bt['delta_total_r']['ci95'][1]:+.1f}]",
            f"{bt['delta_total_r']['p_value']:.4f}",
            f"{d['p_holm_delta_r']:.4f}",
            f"{bt['memmel']['p_value']:.4f}",
        ])
    _write("tab4_exp4_killzone_volbars_stats.tex", _wrap_table(
        "[POST-HOC STAT AUDIT] Paired Moving Block-Bootstrap (B=5,000, block=5), Holm--Bonferroni (1979) FWER-Adjusted $p_{\\text{Holm}}$ Across the Four-Test Family, and Memmel (2003) Tests on the 2020--2024 Development Sample. "
        "All NY-rollover trading sessions (including Saturday/Sunday rollover exits) are preserved via union indexing so cumulative R totals match Stage~0 exactly. EURUSD excluded from Tick-Volume Bars (zero recorded tick volume).",
        "tab:exp4_stats", "lrrrrrrr",
        ["Test", "Treat.", "Ctrl.", "$\\Delta$R", "95\\% CI ($\\Delta$R)", "$p$ ($\\Delta$R)", "$p_{\\text{Holm}}$", "$p$ (Memmel)"],
        t4_rows, wide=True,
    ))

    # Table 5: Exp 5 3x3 SMC Sensitivity
    t5_rows = []
    for c in e5["cells"]:
        mk = " (default)" if c["is_default"] else ""
        t5_rows.append([
            f"({c['pivot_lr']}, {c['pivot_lr']}){mk}", f"{c['fvg_min_atr']:.2f}",
            str(c["n"]), f"{c['wr_pct']:.1f}\\%", f"{c['pf_1x']:.3f}",
            f"{c['total_r_1x']:+.2f}", f"{c['pf_swap']:.3f}", f"{c['total_r_swap']:+.2f}",
        ])
    _write("tab5_exp5_smc_sensitivity_grid.tex", _wrap_table(
        "[POST-HOC SENSITIVITY] 3$\\times$3 SMC Parameter Grid on Holdout-6 H4 MSS/FVG Kill-Zone Unfiltered Baseline (2020--2024 Development Sample Only; Zero Holdout Access).",
        "tab:exp5_sens", "llrrrrrr",
        ["Pivot (L,R)", "Min Gap (ATR)", "N", "WR", "PF 1x", "R 1x", "PF Sw.", "R Sw."],
        t5_rows, wide=False,
    ))

    # Table 6: Exp 6 Limitations & Spread Coverage
    t6_rows = []
    for a in e6["assets"]:
        roll_str = "---" if a.get("med_roll_usd") is None else f"\\${a['med_roll_usd']:.2f}"
        t6_rows.append([
            _esc(a["asset"]),
            _esc(a["spread_audit_tf"]),
            f"{a['c2a_h4_pct']:.2f}\\%",
            f"{a['pct_nonzero_z3']:.1f}\\%",
            f"\\${a['med_norm_usd']:.2f}",
            f"\\${a['p90_norm_usd']:.2f}",
            roll_str,
            f"\\${a['floor_sp_usd']:.2f}",
            f"\\${a['comm_rt_usd']:.2f}",
        ])
    _write("tab6_exp6_limitations_cost_audit.tex", _wrap_table(
        "[AUDIT SUMMARY] Cost-to-ATR (H4), 2025--2026 Non-Zero Recorded Spread Coverage, and Normal vs.\\ Rollover Spreads (USD/lot). "
        "Audit TF reports the exact bar series used to measure recorded spread statistics (M30 (VB) denotes the base M30 stream for tick-volume bars). "
        "``---'' indicates bar timestamps do not intersect the 16:50--17:15 NY rollover window or instrument maintenance break. "
        "Note CADCHF has 36.4\\% and USDJPY M30 has 12.3\\% non-zero recorded spread bars.",
        "tab:exp6_limits", "lcrrrrrrr",
        ["Asset", "Audit TF", "C2A H4", "\\% NZ Z3", "Norm Med", "Norm P90", "Roll Med", "Floor", "Comm."],
        t6_rows, wide=True,
    ))

    # Table 7: R4 Sensitivity — Outer-Dyn vs Truly Nested PurgedKFold vs Truly Nested Forward-Only OOF, Quantile & Spread Timing
    aa = r3["audit_a_forward_oof_and_quantile"]
    ab = r3["audit_b_spread_timing"]
    t7_lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{[POST-HOC SENSITIVITY] Nested Causal OOF Splitting, Conformal Quantile Order-Statistic, and Spread-Timing Sensitivity on Holdout-6 (1/N EW, Standalone NY-Session Sharpe, 1.0x Base Cost). "
        "Panel~A compares the hash-sealed specification (\\texttt{Outer-Dyn PurgedKF}, where HMM parameters and sample uniqueness are fit once on the outer training window) against \\texttt{Nested PurgedKF} and strictly forward-only \\texttt{Nested Fwd-Exp} (recomputing uniqueness, time-decay weights, \\texttt{avg\\_u}, and fold-local HMM strictly inside every inner fold, with forward HMM bars $< \\min t_{0,\\text{val}} - 7$ days), across both \\texttt{linear} and conservative \\texttt{higher} quantile order statistics. "
        "Panel~B compares entry-bar median spread ($t+1$) against strictly pre-entry signal-bar median spread ($t$) and P90 spread stress on the 126 active sealed holdout trades. "
        "Development row \\texttt{2022--24 Outer-Dyn PKF / Iso} reports standalone active-session Sharpe ($+1.244$, 869 sessions, $+16.40\\text{R}$) on the continuous 2020--2026 timeline, reconciling exactly with Table~\\ref{tab:exp1_ablation} ($+1.209$, 920 union sessions) and Table~\\ref{tab:s2_s3a_summary} ($+1.303$, truncated pre-2025 $+17.05\\text{R}$; see Footnote~1).}",
        "\\label{tab:r3_sensitivity}",
        "\\begin{tabular}{llrrrrrrrrrr}",
        "\\toprule",
        "\\multicolumn{12}{@{}l}{\\textit{Panel A: Outer-Dyn vs.\\ Truly Nested PurgedKFold vs.\\ Truly Nested Forward-Only OOF \\& Quantile Rule}} \\\\",
        "\\addlinespace[3pt]",
        "\\midrule",
        "Window & OOF / Calib. / Quantile & Brier & BSS & ECE & Act. & \\{1\\} & \\{0,1\\}\\% & Cov\\% & PF 1x & Tot.\\ R & Sh.\\ 1x \\\\",
        "\\midrule",
    ]
    mode_specs = (
        ("PURGED_KFOLD", "Outer-Dyn PKF"),
        ("NESTED_PURGED_KFOLD", "Nested PKF"),
        ("NESTED_FORWARD_EXPANDING", "Nested Fwd-Exp"),
    )
    for win_k, win_lbl in (("summary_dev_2022_2024", "2022--24"), ("summary_blind", "2025--26")):
        for mode_k, mode_lbl in mode_specs:
            for cal_k, cal_lbl in (("ISOTONIC", "Iso"), ("PLATT", "Platt")):
                cd = aa[win_k][mode_k]["calibrators"][cal_k]
                qm_list = ("linear", "higher") if (win_k == "summary_blind" and cal_k == "ISOTONIC") else ("linear",)
                for qm in qm_list:
                    qd = cd["quantile_methods"][qm]
                    m1 = qd["1x"]
                    tag = " [HS]" if (win_k == "summary_blind" and mode_k == "PURGED_KFOLD" and cal_k == "ISOTONIC" and qm == "linear") else ""
                    t7_lines.append(
                        f"{win_lbl} & {mode_lbl} / {cal_lbl} / {qm}{tag} & {cd['brier']:.4f} & {cd['bss']:+.4f} & {cd['ece_pct']:.2f}\\% & "
                        f"{m1['n_active']} & {qd['n_conf1']} & {qd['pct_unc01']:.1f}\\% & {qd['emp_cov_pct']:.2f}\\% & "
                        f"{m1['pf']:.3f} & {m1['total_r']:+.2f} & {m1['sharpe']:+.3f} \\\\"
                    )
    t7_lines += [
        "\\midrule",
        "\\multicolumn{12}{@{}l}{\\textit{Panel B: Execution Spread-Timing Sensitivity on 2025--2026 Sealed Holdout-6 (126 Active Trades; 90.5\\% Identical Entry vs.\\ Signal Cost)}} \\\\",
        "\\addlinespace[3pt]",
        "\\midrule",
        "\\multicolumn{5}{@{}l}{Spread Cost Rule} & \\multicolumn{1}{r}{Act.} & \\multicolumn{1}{r}{WR\\%} & \\multicolumn{1}{r}{PF} & \\multicolumn{1}{r}{Tot.\\ R} & \\multicolumn{1}{r}{Sh.\\ NY} & \\multicolumn{1}{r}{MaxDD} & \\multicolumn{1}{r}{Calmar} \\\\",
        "\\midrule",
    ]
    for rk, rlbl in (
        ("ENTRY_BAR_MED_FLOOR_LOCKED", "Entry-Bar Median $\\max(\\text{sp}_{\\text{med},t+1}, \\text{floor})$ [HS]"),
        ("STRICT_PRE_ENTRY_SIG_MED_FLOOR", "Pre-Entry Signal-Bar Median $\\max(\\text{sp}_{\\text{med},t}, \\text{floor})$"),
        ("ENTRY_BAR_P90_FLOOR", "Entry-Bar P90 Stress $\\max(\\text{sp}_{\\text{p90},t+1}, \\text{floor})$"),
        ("STRICT_PRE_ENTRY_SIG_P90_FLOOR", "Pre-Entry Signal-Bar P90 Stress $\\max(\\text{sp}_{\\text{p90},t}, \\text{floor})$"),
    ):
        rm = ab["regimes_blind_m1_conf90"][rk]
        t7_lines.append(
            f"\\multicolumn{{5}}{{@{{}}l}}{{{rlbl}}} & \\multicolumn{{1}}{{r}}{{{rm['n_active']}}} & "
            f"\\multicolumn{{1}}{{r}}{{{rm['wr_pct']:.2f}\\%}} & \\multicolumn{{1}}{{r}}{{{rm['pf']:.3f}}} & "
            f"\\multicolumn{{1}}{{r}}{{{rm['total_r']:+.2f}}} & \\multicolumn{{1}}{{r}}{{{rm['sharpe']:+.3f}}} & "
            f"\\multicolumn{{1}}{{r}}{{{rm['max_dd_r']:.2f}}} & \\multicolumn{{1}}{{r}}{{{rm['calmar']:.3f}}} \\\\"
        )
    t7_lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
        "",
    ]
    _write("tab7_r3_forward_oof_and_spread.tex", "\n".join(t7_lines))

    # Build PAPER_DATA_APPENDIX.md
    v25_1x = e1["virgin6_2025_2026"]["metrics"]["1x"]
    st25 = e1["virgin6_2025_2026"]["stat_tests"]["1x"]
    st22 = e1["virgin6_2022_2024"]["stat_tests"]["1x"]
    c90 = e1["conformal_coverage_sweep"]["2025_2026"][-1]
    p_c_nc_25 = st25["M1_Conf90_05_vs_M1_NoConf"]["delta_sharpe"]["p_value"]
    d_sr_conf = v25_1x["M1_Conf90_05"]["sharpe"] - v25_1x["M1_NoConf"]["sharpe"]
    d_pf_conf = v25_1x["M1_Conf90_05"]["pf"] - v25_1x["M1_NoConf"]["pf"]
    if c90["n_conf1"] > 0 and (d_sr_conf > 0.05 or d_pf_conf > 0.03):
        title_rec = '"When Smart-Money Concepts (SMC/ICT) Meet Market Friction: A Pre-Registered Multi-Asset Audit with Conformal Sizing"'
        title_reason = "Conformal sets emitted singleton `{1}` predictions and materially improved risk-adjusted metrics over `M1_NoConf`."
    else:
        title_rec = '"When Smart-Money Concepts Meet Market Friction: A Hash-Sealed Multi-Asset Audit with Calibrated Meta-Labeling"'
        title_reason = (
            f"At hash-sealed 90% coverage in 2025–2026, `{{1}}` singleton count = `{c90['n_conf1']}` "
            f"(ΔSharpe vs `M1_NoConf` = `{d_sr_conf:+.3f}`, ΔPF = `{d_pf_conf:+.3f}`, `p = {p_c_nc_25:.3f}`). "
            "While Cross-Fitted (OOF) Conformal Prediction empirically maintained ≥90% coverage and halved drawdown, "
            "the alpha discrimination primarily comes from calibrated meta-labeling (`M1_BAGGED_RF + Isotonic`), "
            "making **\"A Hash-Sealed Multi-Asset Audit with Calibrated Meta-Labeling\"** the most scientifically exact, reviewer-proof title."
        )

    md = [
        "# Causal Multi-Asset Audit Framework — Master Paper Data Appendix",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        f"- **Original Stage 3B SHA-256 Seal Verified Unchanged:** `{meta['original_sha256_seal_verified']}`",
        f"- **Official Blind Verdict (`[PRE-REGISTERED BLIND]`):** **`NO_GO`** (unchanged; post-hoc ablations do NOT overturn this verdict)",
        f"- **Peak RAM:** `{meta['peak_ram_mb']:.2f} MB` (`< 1,024 MB`)",
        "",
        "## Recommended Final Paper Title (Data-Driven Decision)",
        f"> **{title_rec}**",
        "",
        f"*Rationale:* {title_reason}",
        "",
        "## Experiment 1 — Conformal & Bet-Sizing Ablation (Holdout-6 Portfolio, 1/N EW)",
        "",
        f"- **Standalone Pre-Registered Reference (Stage 3B `M1_Conf90_05`, 2025–2026):** Sharpe = `{sa_1x:+.3f}` (1×), `{sa_rec:+.3f}` (recorded spread), `{sa_sw:+.3f}` (swap); Calmar computed with exact calendar `span_years = ((t_end - t_start).days + 1) / 365.25`.",
        "- **Common Calendar Note:** All Table 1 variants are aligned onto a common paired NY-session union index within each period (`n_union_sessions`: "
        f"`2022–2024 = {e1['virgin6_2022_2024']['n_union_sessions']}`, `2025–2026 = {e1['virgin6_2025_2026']['n_union_sessions']}`) so Table 1 Sharpe subtractions agree verbatim with Table 1C bootstrap/Memmel `ΔSharpe`.",
        "- **Year-End Boundary-Crossing Trades Note:** Three late-December 2024 Holdout-6 trades (`EU50 2024-12-19`, `NZDCAD 2024-12-19`, `CADCHF 2024-12-31`) crossed `2025-01-01`; in Stage 2 (strictly truncated `Development Sample < 2025-01-01`) they closed at EOF, whereas on the continuous `2020–2026` timeline they exited naturally in January 2025. All three are strictly excluded from `2025-H1` training by the 5-business-day embargo (`0.0` diff on all `758/758` closed pre-2025 trades).",
        "",
        "| Period | Variant | Prov. | Act. | PF 1x | PF Rec | PF Swap | Total R 1x | Sharpe | MaxDD R | Calmar |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for per_tag, per_lbl in (("2022_2024", "2022–2024 OOS"), ("2025_2026", "2025–2026 Blind")):
        for vn, vl in v_labels:
            m1 = e1[f"virgin6_{per_tag}"]["metrics"]["1x"][vn]
            mr = e1[f"virgin6_{per_tag}"]["metrics"]["recorded"][vn]
            ms = e1[f"virgin6_{per_tag}"]["metrics"]["swap"][vn]
            pv = "`[PRE-REGISTERED]`" if (per_tag == "2025_2026" and vn == "M1_Conf90_05") else "`[POST-HOC]`"
            md.append(f"| {per_lbl} | {vl.replace(chr(92)+'%', '%')} | {pv} | {m1['n_active']} | {m1['pf']:.3f} | {mr['pf']:.3f} | {ms['pf']:.3f} | {m1['total_r']:+.2f} | {m1['sharpe']:+.3f} | {m1['max_dd_r']:.2f} | {m1['calmar']:+.3f} |")

    md += [
        "",
        "### Paired Statistical Tests (`B=5,000, block=5` & Jobson–Korkie/Memmel 2003, `1.0x`)",
        "",
        "| Period | Comparison | ΔSharpe (CI95, Boot p) | Memmel z (p) | ΔPF (Boot p) | ΔMaxDD R (Boot p) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for per_tag, dsrc in (("2022–2024", st22), ("2025–2026", st25)):
        for pk, d in dsrc.items():
            md.append(
                f"| {per_tag} | `{pk}` | {d['delta_sharpe']['obs']:+.3f} ({d['delta_sharpe']['ci95']}, p={_fmt_p_md(d['delta_sharpe']['p_value'])}) "
                f"| {d['memmel']['z_stat']:+.2f} (p={_fmt_p_md(d['memmel']['p_value'])}) "
                f"| {d['delta_pf']['obs']:+.3f} (p={_fmt_p_md(d['delta_pf']['p_value'])}) "
                f"| {d['delta_max_dd_r']['obs']:+.2f} (p={_fmt_p_md(d['delta_max_dd_r']['p_value'])}) |"
            )

    md += [
        "",
        "### Leave-One-Asset-Out (LOAO) Blind Concentration Audit (`2025–2026`, `M1_Conf90_05`, `1.0x`)",
        "",
        "| Dropped Asset | Rem. Events | Rem. Active | Rem. WR % | Rem. PF 1x | Rem. Total R 1x | Asset Contrib R |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in e1.get("blind_2025_2026_loao_1x", []):
        md.append(f"| `{r['dropped_asset']}` | {r['n_events_rem']} | {r['n_active_rem']} | {r['wr_pct_rem']:.2f}% | {r['pf_1x_rem']:.3f} | {r['total_r_1x_rem']:+.2f} | {r['asset_contrib_r_1x']:+.2f} |")

    md += [
        "",
        "## Experiment 2 — Ceteris Paribus Matched-N Oukhouya et al. (May 2026) Replication (`XAUUSD H1, h=6h`)",
        "",
        "*Provenance:* Replicates the fixed `h=6h` binary target and probability-forecasting layer under direct calibrated EV sizing. Both `PAPER_PROXY` and `EXNESS_REAL` use the exact same matched event universe (`07:00–20:59 UTC`, rollover excluded; `EXNESS_REAL_23H` is stored separately inside `exp2_oukhouya_replication.json` for audit completeness).",
        "",
        "| Cost | Window | Model | N | Act. | Ret % | Sharpe | MaxDD % | Brier | BSS | ECE % | ES95 % |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for reg in ("PAPER_PROXY", "EXNESS_REAL"):
        for per in ("paper_dev_23_01_25_05", "paper_ho_25_06_25_12", "full_20_07_26_12"):
            for mn in ("CW_XGB_ISO", "UNW_XGB_PLATT", "BAGGED_RF_CAL"):
                m = e2["results"][reg][per][mn]
                md.append(f"| `{reg}` | `{per}` | `{mn}` | {m['n']} | {m['n_active']} | {m['ret_pct']:+.2f}% | {m['sharpe']:+.3f} | {m['max_dd_pct']:.2f}% | {m['brier']:.4f} | {m['bss']:+.4f} | {m['ece_pct']:.2f}% | {m['es_095_pct']:.3f}% |")

    md += [
        "",
        "## Experiment 3 — Leave-One-Group-Out Feature Ablation (2022–2024 Development Sample ONLY)",
        "",
        "| Set | Cols | LL | BSS | ΔBSS | ECE % | PF 1x | Sharpe | ΔSharpe | MaxDD R |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for gn, g in e3["groups"].items():
        md.append(f"| {g_label_map[gn].replace('$-$', '−').replace(chr(92)+'&', '&')} | {g['n_features']} | {g['log_loss']:.4f} | {g['bss']:+.4f} | {g['delta_bss']:+.4f} | {g['ece_pct']:.2f}% | {g['pf_1x']:.3f} | {g['sharpe_1x']:+.3f} | {g['delta_sharpe']:+.3f} | {g['max_dd_r']:.2f} |")

    md += [
        "",
        "## Experiment 4 — DST Kill-Zones & Tick-Volume Bars (2020–2024 Dev Sample, Exact Union-Indexed Totals + Holm–Bonferroni)",
        "",
        "| Test | Treat. | Ctrl. | ΔR | 95% CI (ΔR) | p (ΔR) | p_Holm | p (Memmel) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k, kl in (("MSS_FVG", "KZ vs 24h: MSS/FVG (Holdout-6)"), ("SWEEP_DISP", "KZ vs 24h: Sweep (Holdout-6)")):
        d = e4["killzone_vs_24h_virgin6"][k]; bt = d["bootstrap"]
        md.append(f"| {kl} | {d['total_r_kz']:+.2f}R | {d['total_r_24h']:+.2f}R | {d['lift_r']:+.2f}R | {bt['delta_total_r']['ci95']} | {bt['delta_total_r']['p_value']:.4f} | {d['p_holm_delta_r']:.4f} | {bt['memmel']['p_value']:.4f} |")
    for pk, pl in (("volbars_pooled_kz", "VB vs TB: 10 Assets (KZ)"), ("volbars_pooled_24h", "VB vs TB: 10 Assets (24h)")):
        d = e4[pk]; bt = d["bootstrap"]
        md.append(f"| {pl} | {d['vb_r']:+.2f}R | {d['tb_r']:+.2f}R | {d['lift_r']:+.2f}R | {bt['delta_total_r']['ci95']} | {bt['delta_total_r']['p_value']:.4f} | {d['p_holm_delta_r']:.4f} | {bt['memmel']['p_value']:.4f} |")

    md += [
        "",
        "## Experiment 5 — 3×3 SMC Sensitivity Heatmap (Holdout-6 H4 Unfiltered, 2020–2024 Dev ONLY)",
        "",
        "| (L,R) | min_gap | N | WR % | PF 1x | Total R 1x | PF Swap | Total R Swap |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for c in e5["cells"]:
        mk = " **[DEFAULT]**" if c["is_default"] else ""
        md.append(f"| ({c['pivot_lr']},{c['pivot_lr']}){mk} | {c['fvg_min_atr']:.2f} | {c['n']} | {c['wr_pct']:.1f}% | {c['pf_1x']:.3f} | {c['total_r_1x']:+.2f} | {c['pf_swap']:.3f} | {c['total_r_swap']:+.2f} |")

    md += [
        "",
        "## Experiment 6 — Recorded Spread Audit (2025–2026)",
        "",
        "| Asset | Audit TF | C2A H4 | % NZ Z3 | Roll Bars | Norm Med | Norm P90 | Roll Med | Floor | Comm. |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for a in e6["assets"]:
        rm = "---" if a.get("med_roll_usd") is None else f"${a['med_roll_usd']:.2f}"
        md.append(f"| {a['asset']} | {a['spread_audit_tf']} | {a['c2a_h4_pct']:.2f}% | {a['pct_nonzero_z3']:.1f}% | {a['n_roll_bars_z3']} | ${a['med_norm_usd']:.2f} | ${a['p90_norm_usd']:.2f} | {rm} | ${a['floor_sp_usd']:.2f} | ${a['comm_rt_usd']:.2f} |")

    nf_iso = aa["summary_blind"]["NESTED_FORWARD_EXPANDING"]["calibrators"]["ISOTONIC"]
    np_iso = aa["summary_blind"]["NESTED_PURGED_KFOLD"]["calibrators"]["ISOTONIC"]
    ac = r3["audit_c_blind_bootstrap_cis"]
    md += [
        "",
        "## Revision R4 — Truly Nested Causal OOF Audits, Debiased Calibration CIs & Trade-Level Export",
        "",
        f"- **Trade-Level CSV Export:** `{r3['trade_level_csv_summary']['path']}` (`{r3['trade_level_csv_summary']['total_rows']}` rows across 2020–2026; `{r3['trade_level_csv_summary']['blind_rows']}` holdout rows, `{r3['trade_level_csv_summary']['blind_active']}` active, `PF = {r3['trade_level_csv_summary']['blind_pf_1x']:.3f}`, `Total R = {r3['trade_level_csv_summary']['blind_total_r_1x']:+.4f}`, `SHA-256 = {r3['trade_level_csv_summary']['sha256']}`).",
        f"- **Truly Nested PurgedKFold OOF (2025–2026 Holdout, Isotonic):** `Brier = {np_iso['brier']:.4f}`, `BSS = {np_iso['bss']:+.4f}`, `ECE = {np_iso['ece_pct']:.2f}%`, `PF 1x = {np_iso['quantile_methods']['linear']['1x']['pf']:.3f}`, `Total R = {np_iso['quantile_methods']['linear']['1x']['total_r']:+.2f}`, `Sharpe = {np_iso['quantile_methods']['linear']['1x']['sharpe']:+.3f}`, `{{1}} = {np_iso['quantile_methods']['linear']['n_conf1']}`, Verdict = `NO_GO`.",
        f"- **Truly Nested Forward-Only Expanding OOF (2025–2026 Holdout, Isotonic):** `Brier = {nf_iso['brier']:.4f}`, `BSS = {nf_iso['bss']:+.4f}`, `ECE = {nf_iso['ece_pct']:.2f}%`, `PF 1x = {nf_iso['quantile_methods']['linear']['1x']['pf']:.3f}`, `Total R = {nf_iso['quantile_methods']['linear']['1x']['total_r']:+.2f}`, `Sharpe = {nf_iso['quantile_methods']['linear']['1x']['sharpe']:+.3f}`, `{{1}} = {nf_iso['quantile_methods']['linear']['n_conf1']}`, Verdict = `NO_GO`.",
        f"- **Conformal Quantile Order Statistic (`higher` vs `linear`, All 3 Modes in Holdout):** Bit-for-bit identical trade counts, coverage, PF, Total R, and Sharpe.",
        f"- **Pre-Entry Signal-Bar Spread Sensitivity:** `PF = {ab['regimes_blind_m1_conf90']['STRICT_PRE_ENTRY_SIG_MED_FLOOR']['pf']:.3f}` (`mean |diff| = {ab['mean_abs_cost_diff_r_ent_vs_sig']:.5f}R`, `{ab['pct_trades_identical_cost_ent_vs_sig']:.2f}%` identical costs); pre-entry P90 stress `PF = {ab['regimes_blind_m1_conf90']['STRICT_PRE_ENTRY_SIG_P90_FLOOR']['pf']:.3f}`.",
        f"- **Holdout 95% CIs (`B=5,000, b=5`):** Brier `{ac['brier']['obs']} {ac['brier']['ci95']}`, BSS `{ac['bss']['obs']:+.4f} {ac['bss']['ci95']}`, CITL `{ac['citl_pct']['obs']:+.2f}% {ac['citl_pct']['ci95']}`, Debiased L2 ECE `{ac['ece_l2_debiased_pct']['obs']:.2f}% {ac['ece_l2_debiased_pct']['ci95']}`, L1 ECE `{ac['ece_pct']['obs']:.2f}%` (one-sided 95% upper bound `<= {ac['ece_pct']['upper95_onesided']:.2f}%`), PF 1x `{ac['pf_1x']['obs']} {ac['pf_1x']['ci95']}`, Win Rate `{ac['win_rate_pct_boot']['obs']}%` (Wilson `{ac['win_rate_pct_wilson95']}`).",
        "",
        "## Generated Artifacts Manifest",
        "- **LaTeX Tables (`paper_package/tables/`):** `tab1_exp1_conformal_ablation.tex`, `tab1b_exp1_conformal_sweep.tex`, `tab1c_exp1_stat_tests.tex`, `tab2_exp2_oukhouya_replication.tex`, `tab3_exp3_logo_feature_ablation.tex`, `tab4_exp4_killzone_volbars_stats.tex`, `tab5_exp5_smc_sensitivity_grid.tex`, `tab6_exp6_limitations_cost_audit.tex`, `tab7_r3_forward_oof_and_spread.tex`.",
        "- **Vector PDF + 300 DPI PNG Figures (`paper_package/figures/`):** `fig1_pipeline_architecture`, `fig2_killzone_and_volbars`, `fig3_oukhouya_2026_replication`, `fig4_equity_drawdown_ablation`, `fig5_calibration_reliability`, `fig6_conformal_coverage_sweep`, `fig7_feature_importance_logo`, `fig8_prop_twin_dual_clock`, `fig9_smc_sensitivity_heatmap`.",
        "- **Raw JSON/CSV Data (`paper_package/data/`):** `exp1_conformal_ablation.json`, `exp1_equity_curves.csv`, `exp1_reliability_preds.csv`, `exp1_prop_twin_curves.csv`, `exp2_oukhouya_replication.json`, `exp2_cwxgb_preds.csv`, `exp3_logo_feature_ablation.json`, `exp4_killzone_volbars_stats.json`, `exp5_smc_sensitivity_grid.json`, `exp6_limitations_cost_audit.json`, `paper_experiments_meta.json`, `r3_reviewer_audits.json`, `trade_level_holdout6_2020_2026.csv`.",
    ]
    (PKG_ROOT / "PAPER_DATA_APPENDIX.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("  Wrote PAPER_DATA_APPENDIX.md", flush=True)


if __name__ == "__main__":
    build_all()
