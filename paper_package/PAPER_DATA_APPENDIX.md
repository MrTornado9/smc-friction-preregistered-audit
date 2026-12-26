# Causal Multi-Asset Audit Framework — Master Paper Data Appendix

- **Generated (UTC):** `2026-12-26T21:05:24.535988+00:00`
- **Original Stage 3B SHA-256 Seal Verified Unchanged:** `22869ae3bea4c8ad115fa3013ce62439179eb36c4c5da2e306d8f00c27a2b0a3`
- **Official Blind Verdict (`[PRE-REGISTERED BLIND]`):** **`NO_GO`** (unchanged; post-hoc ablations do NOT overturn this verdict)
- **Peak RAM:** `226.72 MB` (`< 1,024 MB`)

## Recommended Final Paper Title (Data-Driven Decision)
> **"When Smart-Money Concepts Meet Market Friction: A Hash-Sealed Multi-Asset Audit with Calibrated Meta-Labeling"**

*Rationale:* At hash-sealed 90% coverage in 2025–2026, `{1}` singleton count = `0` (ΔSharpe vs `M1_NoConf` = `+0.000`, ΔPF = `+0.000`, `p = 1.000`). While Cross-Fitted (OOF) Conformal Prediction empirically maintained ≥90% coverage and halved drawdown, the alpha discrimination primarily comes from calibrated meta-labeling (`M1_BAGGED_RF + Isotonic`), making **"A Hash-Sealed Multi-Asset Audit with Calibrated Meta-Labeling"** the most scientifically exact, reviewer-proof title.

## Experiment 1 — Conformal & Bet-Sizing Ablation (Holdout-6 Portfolio, 1/N EW)

- **Standalone Pre-Registered Reference (Stage 3B `M1_Conf90_05`, 2025–2026):** Sharpe = `+0.397` (1×), `+0.426` (recorded spread), `+0.173` (swap); Calmar computed with exact calendar `span_years = ((t_end - t_start).days + 1) / 365.25`.
- **Common Calendar Note:** All Table 1 variants are aligned onto a common paired NY-session union index within each period (`n_union_sessions`: `2022–2024 = 920`, `2025–2026 = 590`) so Table 1 Sharpe subtractions agree verbatim with Table 1C bootstrap/Memmel `ΔSharpe`.
- **Year-End Boundary-Crossing Trades Note:** Three late-December 2024 Holdout-6 trades (`EU50 2024-12-19`, `NZDCAD 2024-12-19`, `CADCHF 2024-12-31`) crossed `2025-01-01`; in Stage 2 (strictly truncated `Development Sample < 2025-01-01`) they closed at EOF, whereas on the continuous `2020–2026` timeline they exited naturally in January 2025. All three are strictly excluded from `2025-H1` training by the 5-business-day embargo (`0.0` diff on all `758/758` closed pre-2025 trades).

| Period | Variant | Prov. | Act. | PF 1x | PF Rec | PF Swap | Total R 1x | Sharpe | MaxDD R | Calmar |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 2022–2024 OOS | RAW 1.0x | `[POST-HOC]` | 471 | 1.087 | 1.096 | 1.036 | +26.80 | +0.412 | 33.09 | +0.270 |
| 2022–2024 OOS | RAW Matched-Vol | `[POST-HOC]` | 471 | 1.087 | 1.096 | 1.036 | +5.59 | +0.412 | 6.90 | +0.270 |
| 2022–2024 OOS | M1 No-Conformal | `[POST-HOC]` | 201 | 1.535 | 1.548 | 1.467 | +32.81 | +1.209 | 8.11 | +1.348 |
| 2022–2024 OOS | M1 + Conf 90% (0.5x) | `[POST-HOC]` | 201 | 1.535 | 1.548 | 1.467 | +16.40 | +1.209 | 4.06 | +1.348 |
| 2022–2024 OOS | M1 + Conf 90% (0.0x) | `[POST-HOC]` | 0 | 0.000 | 0.000 | 0.000 | +0.00 | +0.000 | 0.00 | +0.000 |
| 2025–2026 Blind | RAW 1.0x | `[POST-HOC]` | 288 | 0.948 | 0.956 | 0.892 | -10.17 | -0.230 | 36.80 | -0.141 |
| 2025–2026 Blind | RAW Matched-Vol | `[POST-HOC]` | 288 | 0.948 | 0.956 | 0.892 | -1.82 | -0.230 | 6.59 | -0.141 |
| 2025–2026 Blind | M1 No-Conformal | `[POST-HOC]` | 126 | 1.126 | 1.136 | 1.053 | +6.16 | +0.388 | 8.82 | +0.357 |
| 2025–2026 Blind | M1 + Conf 90% (0.5x) | `[PRE-REGISTERED]` | 126 | 1.126 | 1.136 | 1.053 | +3.08 | +0.388 | 4.41 | +0.357 |
| 2025–2026 Blind | M1 + Conf 90% (0.0x) | `[POST-HOC]` | 0 | 0.000 | 0.000 | 0.000 | +0.00 | +0.000 | 0.00 | +0.000 |

### Paired Statistical Tests (`B=5,000, block=5` & Jobson–Korkie/Memmel 2003, `1.0x`)

| Period | Comparison | ΔSharpe (CI95, Boot p) | Memmel z (p) | ΔPF (Boot p) | ΔMaxDD R (Boot p) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 2022–2024 | `M1_NoConf_vs_RAW` | +0.797 ([-0.0562, 1.6166], p=0.0664) | +1.78 (p=0.0752) | +0.448 (p=0.0104) | -24.98 (p=<0.001) |
| 2022–2024 | `M1_Conf90_05_vs_M1_NoConf` | +0.000 ([0.0, 0.0], p=1.0000) | +0.00 (p=1.0000) | +0.000 (p=1.0000) | -4.06 (p=<0.001) |
| 2022–2024 | `M1_NoConf_vs_RAW_MATCHED_VOL` | +0.797 ([-0.0562, 1.6166], p=0.0664) | +1.78 (p=0.0752) | +0.448 (p=0.0104) | +1.21 (p=0.5624) |
| 2022–2024 | `M1_Conf90_05_vs_RAW_MATCHED_VOL` | +0.797 ([-0.0562, 1.6166], p=0.0664) | +1.78 (p=0.0752) | +0.448 (p=0.0104) | -2.84 (p=0.1748) |
| 2025–2026 | `M1_NoConf_vs_RAW` | +0.619 ([-0.5249, 1.6185], p=0.3028) | +1.08 (p=0.2795) | +0.178 (p=0.2964) | -27.98 (p=<0.001) |
| 2025–2026 | `M1_Conf90_05_vs_M1_NoConf` | +0.000 ([0.0, 0.0], p=1.0000) | +0.00 (p=1.0000) | +0.000 (p=1.0000) | -4.41 (p=<0.001) |
| 2025–2026 | `M1_NoConf_vs_RAW_MATCHED_VOL` | +0.619 ([-0.5249, 1.6185], p=0.3028) | +1.08 (p=0.2795) | +0.178 (p=0.2964) | +2.22 (p=0.2664) |
| 2025–2026 | `M1_Conf90_05_vs_RAW_MATCHED_VOL` | +0.619 ([-0.5249, 1.6185], p=0.3028) | +1.08 (p=0.2795) | +0.178 (p=0.2964) | -2.19 (p=0.5112) |

### Leave-One-Asset-Out (LOAO) Blind Concentration Audit (`2025–2026`, `M1_Conf90_05`, `1.0x`)

| Dropped Asset | Rem. Events | Rem. Active | Rem. WR % | Rem. PF 1x | Rem. Total R 1x | Asset Contrib R |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `EU50` | 244 | 105 | 34.29% | 1.001 | +0.03 | +3.05 |
| `AUDNZD` | 243 | 99 | 35.35% | 1.038 | +0.74 | +2.34 |
| `EURCHF` | 247 | 108 | 35.19% | 1.126 | +2.66 | +0.41 |
| `NZDCAD` | 230 | 101 | 37.62% | 1.168 | +3.31 | -0.23 |
| `UK100` | 237 | 108 | 38.89% | 1.195 | +4.04 | -0.96 |
| `CADCHF` | 239 | 109 | 37.61% | 1.225 | +4.61 | -1.54 |

## Experiment 2 — Ceteris Paribus Matched-N Oukhouya et al. (May 2026) Replication (`XAUUSD H1, h=6h`)

*Provenance:* Replicates the fixed `h=6h` binary target and probability-forecasting layer under direct calibrated EV sizing. Both `PAPER_PROXY` and `EXNESS_REAL` use the exact same matched event universe (`07:00–20:59 UTC`, rollover excluded; `EXNESS_REAL_23H` is stored separately inside `exp2_oukhouya_replication.json` for audit completeness).

| Cost | Window | Model | N | Act. | Ret % | Sharpe | MaxDD % | Brier | BSS | ECE % | ES95 % |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PAPER_PROXY` | `paper_dev_23_01_25_05` | `CW_XGB_ISO` | 1023 | 474 | +0.12% | +0.074 | 0.76% | 0.2500 | +0.0007 | 1.60% | 0.106% |
| `PAPER_PROXY` | `paper_dev_23_01_25_05` | `UNW_XGB_PLATT` | 1023 | 386 | -0.15% | -0.158 | 0.40% | 0.2505 | -0.0012 | 2.03% | 0.068% |
| `PAPER_PROXY` | `paper_dev_23_01_25_05` | `BAGGED_RF_CAL` | 1023 | 606 | -0.67% | -0.591 | 0.89% | 0.2500 | +0.0008 | 1.79% | 0.079% |
| `PAPER_PROXY` | `paper_ho_25_06_25_12` | `CW_XGB_ISO` | 238 | 161 | -0.02% | -0.106 | 0.21% | 0.2487 | +0.0029 | 3.11% | 0.057% |
| `PAPER_PROXY` | `paper_ho_25_06_25_12` | `UNW_XGB_PLATT` | 238 | 6 | -0.00% | -0.446 | 0.01% | 0.2497 | -0.0009 | 3.41% | 0.000% |
| `PAPER_PROXY` | `paper_ho_25_06_25_12` | `BAGGED_RF_CAL` | 238 | 17 | -0.49% | -1.309 | 0.51% | 0.2501 | -0.0024 | 4.04% | 0.064% |
| `PAPER_PROXY` | `full_20_07_26_12` | `CW_XGB_ISO` | 2766 | 1345 | -1.78% | -0.311 | 2.48% | 0.2504 | -0.0014 | 0.92% | 0.117% |
| `PAPER_PROXY` | `full_20_07_26_12` | `UNW_XGB_PLATT` | 2766 | 950 | -0.57% | -0.159 | 1.39% | 0.2503 | -0.0013 | 1.59% | 0.081% |
| `PAPER_PROXY` | `full_20_07_26_12` | `BAGGED_RF_CAL` | 2766 | 1211 | -1.89% | -0.473 | 2.15% | 0.2506 | -0.0024 | 1.04% | 0.094% |
| `EXNESS_REAL` | `paper_dev_23_01_25_05` | `CW_XGB_ISO` | 1023 | 210 | -1.45% | -0.964 | 1.51% | 0.2510 | -0.0023 | 2.17% | 0.080% |
| `EXNESS_REAL` | `paper_dev_23_01_25_05` | `UNW_XGB_PLATT` | 1023 | 111 | -0.21% | -0.485 | 0.30% | 0.2506 | -0.0006 | 1.50% | 0.029% |
| `EXNESS_REAL` | `paper_dev_23_01_25_05` | `BAGGED_RF_CAL` | 1023 | 166 | -0.45% | -0.911 | 0.61% | 0.2502 | +0.0008 | 1.77% | 0.031% |
| `EXNESS_REAL` | `paper_ho_25_06_25_12` | `CW_XGB_ISO` | 238 | 143 | -0.01% | -0.187 | 0.06% | 0.2498 | +0.0030 | 4.44% | 0.012% |
| `EXNESS_REAL` | `paper_ho_25_06_25_12` | `UNW_XGB_PLATT` | 238 | 1 | -0.00% | -1.283 | 0.00% | 0.2508 | -0.0011 | 4.74% | 0.000% |
| `EXNESS_REAL` | `paper_ho_25_06_25_12` | `BAGGED_RF_CAL` | 238 | 3 | -0.11% | -0.553 | 0.22% | 0.2511 | -0.0023 | 4.44% | 0.002% |
| `EXNESS_REAL` | `full_20_07_26_12` | `CW_XGB_ISO` | 2766 | 497 | -2.42% | -0.685 | 2.74% | 0.2516 | -0.0054 | 2.65% | 0.080% |
| `EXNESS_REAL` | `full_20_07_26_12` | `UNW_XGB_PLATT` | 2766 | 308 | -0.35% | -0.112 | 1.24% | 0.2504 | -0.0008 | 1.54% | 0.049% |
| `EXNESS_REAL` | `full_20_07_26_12` | `BAGGED_RF_CAL` | 2766 | 374 | -1.53% | -0.565 | 1.91% | 0.2510 | -0.0033 | 2.68% | 0.055% |

## Experiment 3 — Leave-One-Group-Out Feature Ablation (2022–2024 Development Sample ONLY)

| Set | Cols | LL | BSS | ΔBSS | ECE % | PF 1x | Sharpe | ΔSharpe | MaxDD R |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Full Feature Set | 47 | 0.6483 | +0.0132 | +0.0000 | 3.92% | 1.376 | +0.720 | +0.000 | 7.74 |
| − Alt-Data (Vol/Liq/Credit) | 30 | 0.6649 | +0.0100 | -0.0032 | 3.58% | 1.540 | +1.394 | +0.674 | 3.11 |
| − SMC/ICT Primitives | 39 | 0.6727 | -0.0047 | -0.0179 | 3.66% | 1.394 | +0.992 | +0.272 | 7.76 |
| − Macro & Positioning | 38 | 0.6927 | -0.0170 | -0.0301 | 5.64% | 1.399 | +0.775 | +0.055 | 7.07 |
| − Microstructure (AFML) | 37 | 0.6596 | -0.0066 | -0.0198 | 3.56% | 1.139 | +0.325 | -0.395 | 12.35 |
| − Causal HMM Regimes | 44 | 0.6910 | -0.0120 | -0.0252 | 4.02% | 1.320 | +0.641 | -0.079 | 5.47 |

## Experiment 4 — DST Kill-Zones & Tick-Volume Bars (2020–2024 Dev Sample, Exact Union-Indexed Totals + Holm–Bonferroni)

| Test | Treat. | Ctrl. | ΔR | 95% CI (ΔR) | p (ΔR) | p_Holm | p (Memmel) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| KZ vs 24h: MSS/FVG (Holdout-6) | +36.22R | -69.25R | +105.46R | [19.5866, 195.0946] | 0.0156 | 0.0624 | 0.0218 |
| KZ vs 24h: Sweep (Holdout-6) | -139.91R | -279.42R | +139.52R | [16.4364, 257.3175] | 0.0284 | 0.0852 | 0.0780 |
| VB vs TB: 10 Assets (KZ) | -197.17R | -371.07R | +173.90R | [-41.3158, 402.5836] | 0.1056 | 0.1056 | 0.2026 |
| VB vs TB: 10 Assets (24h) | -188.45R | -453.49R | +265.04R | [14.6947, 511.5364] | 0.0396 | 0.0852 | 0.0676 |

## Experiment 5 — 3×3 SMC Sensitivity Heatmap (Holdout-6 H4 Unfiltered, 2020–2024 Dev ONLY)

| (L,R) | min_gap | N | WR % | PF 1x | Total R 1x | PF Swap | Total R Swap |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| (2,2) | 0.15 | 800 | 34.1% | 1.010 | +5.31 | 0.959 | -22.44 |
| (2,2) | 0.25 | 730 | 34.9% | 1.046 | +22.37 | 0.991 | -4.39 |
| (2,2) | 0.40 | 618 | 35.9% | 1.090 | +36.10 | 1.029 | +12.06 |
| (3,3) | 0.15 | 826 | 34.0% | 1.023 | +12.85 | 0.974 | -14.70 |
| (3,3) **[DEFAULT]** | 0.25 | 761 | 35.1% | 1.072 | +36.22 | 1.018 | +9.43 |
| (3,3) | 0.40 | 639 | 36.0% | 1.108 | +44.18 | 1.048 | +20.22 |
| (5,5) | 0.15 | 809 | 34.0% | 1.024 | +12.87 | 0.973 | -14.93 |
| (5,5) | 0.25 | 745 | 35.0% | 1.072 | +35.05 | 1.016 | +8.02 |
| (5,5) | 0.40 | 620 | 35.3% | 1.074 | +29.80 | 1.015 | +6.20 |

## Experiment 6 — Recorded Spread Audit (2025–2026)

| Asset | Audit TF | C2A H4 | % NZ Z3 | Roll Bars | Norm Med | Norm P90 | Roll Med | Floor | Comm. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| UK100 | H4 | 4.91% | 80.8% | 0 | $2.33 | $4.71 | --- | $2.13 | $0.00 |
| EU50 | H4 | 6.60% | 69.0% | 0 | $0.68 | $3.84 | --- | $1.60 | $0.00 |
| AUDNZD | H4 | 8.35% | 78.3% | 0 | $1.07 | $4.55 | --- | $2.14 | $7.00 |
| EURCHF | H4 | 8.44% | 100.0% | 0 | $9.20 | $9.20 | --- | $10.35 | $7.00 |
| NZDCAD | H4 | 6.05% | 80.3% | 0 | $1.39 | $6.93 | --- | $2.77 | $7.00 |
| CADCHF | H4 | 4.29% | 36.4% | 0 | $2.30 | $11.50 | --- | $1.15 | $7.00 |
| USDJPY | M30 (VB) | 3.81% | 12.3% | 508 | $1.24 | $17.30 | $22.87 | $1.00 | $7.00 |
| GBPJPY | M30 (VB) | 3.17% | 100.0% | 505 | $2.47 | $3.71 | $63.04 | $3.09 | $7.00 |
| XAUUSD | H1 | 1.45% | 100.0% | 0 | $3.70 | $10.00 | --- | $6.30 | $7.00 |

## Revision R4 — Truly Nested Causal OOF Audits, Debiased Calibration CIs & Trade-Level Export

- **Trade-Level CSV Export:** `paper_package/data/trade_level_holdout6_2020_2026.csv` (`1049` rows across 2020–2026; `288` holdout rows, `126` active, `PF = 1.126`, `Total R = +3.0777`, `SHA-256 = 41f80d88f6259d0a78bea285522dc2c897df33ad96ef9e8ade8bb91736a8b756`).
- **Truly Nested PurgedKFold OOF (2025–2026 Holdout, Isotonic):** `Brier = 0.2230`, `BSS = +0.0004`, `ECE = 3.99%`, `PF 1x = 1.151`, `Total R = +3.34`, `Sharpe = +0.428`, `{1} = 0`, Verdict = `NO_GO`.
- **Truly Nested Forward-Only Expanding OOF (2025–2026 Holdout, Isotonic):** `Brier = 0.2320`, `BSS = -0.0397`, `ECE = 6.41%`, `PF 1x = 0.883`, `Total R = -5.33`, `Sharpe = -0.500`, `{1} = 2`, Verdict = `NO_GO`.
- **Conformal Quantile Order Statistic (`higher` vs `linear`, All 3 Modes in Holdout):** Bit-for-bit identical trade counts, coverage, PF, Total R, and Sharpe.
- **Pre-Entry Signal-Bar Spread Sensitivity:** `PF = 1.126` (`mean |diff| = 0.00022R`, `90.48%` identical costs); pre-entry P90 stress `PF = 1.122`.
- **Holdout 95% CIs (`B=5,000, b=5`):** Brier `0.2213 [0.2041, 0.2399]`, BSS `+0.0083 [-0.0188, 0.0332]`, CITL `-1.27% [-6.62, 4.45]`, Debiased L2 ECE `0.66% [0.0, 9.02]`, L1 ECE `1.27%` (one-sided 95% upper bound `<= 7.26%`), PF 1x `1.126 [0.724, 1.552]`, Win Rate `36.51%` (Wilson `[28.62, 45.2]`).

## Generated Artifacts Manifest
- **LaTeX Tables (`paper_package/tables/`):** `tab1_exp1_conformal_ablation.tex`, `tab1b_exp1_conformal_sweep.tex`, `tab1c_exp1_stat_tests.tex`, `tab2_exp2_oukhouya_replication.tex`, `tab3_exp3_logo_feature_ablation.tex`, `tab4_exp4_killzone_volbars_stats.tex`, `tab5_exp5_smc_sensitivity_grid.tex`, `tab6_exp6_limitations_cost_audit.tex`, `tab7_r3_forward_oof_and_spread.tex`.
- **Vector PDF + 300 DPI PNG Figures (`paper_package/figures/`):** `fig1_pipeline_architecture`, `fig2_killzone_and_volbars`, `fig3_oukhouya_2026_replication`, `fig4_equity_drawdown_ablation`, `fig5_calibration_reliability`, `fig6_conformal_coverage_sweep`, `fig7_feature_importance_logo`, `fig8_prop_twin_dual_clock`, `fig9_smc_sensitivity_heatmap`.
- **Raw JSON/CSV Data (`paper_package/data/`):** `exp1_conformal_ablation.json`, `exp1_equity_curves.csv`, `exp1_reliability_preds.csv`, `exp1_prop_twin_curves.csv`, `exp2_oukhouya_replication.json`, `exp2_cwxgb_preds.csv`, `exp3_logo_feature_ablation.json`, `exp4_killzone_volbars_stats.json`, `exp5_smc_sensitivity_grid.json`, `exp6_limitations_cost_audit.json`, `paper_experiments_meta.json`, `r3_reviewer_audits.json`, `trade_level_holdout6_2020_2026.csv`.
