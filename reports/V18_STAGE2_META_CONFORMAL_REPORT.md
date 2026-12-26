# Aurion v18 AltData + SMC/ICT AI — Stage 2 Meta-Labeling, Conformal Prediction & Purged CPCV Report

- **Generated (UTC):** `2026-12-25T16:56:50.632685+00:00`
- **Chronological Scope:** Strictly `vault_dev/` (`2020–2024`, `< 2025-01-01`). **ALL `6` `STRICTLY_VIRGIN` assets (`UK100, EU50, AUDNZD, EURCHF, NZDCAD, CADCHF`) remain 100% SEALED in `Zone 3 (2025–2026)`.**
- **Protocol:** Rolling **6-Month Expanding Refits** (`2022-H1 .. 2024-H2`, purge `[t0, t1]` + `5` BDay embargo, fold-local `SimpleImputer + StandardScaler + Causal HMM + FFD d* + OOF Platt/Isotonic + Split Conformal 90%`).
- **Governance:** Zero `.bfill()`, zero `class_weight='balanced'`, zero raw non-stationary levels (`META_FEATURE_FORBIDDEN_RAW_LEVEL`).
- **Trial Ledger:** **`9 / 40`** | **Peak RAM:** **`203.13 MB`** (`< 1,024 MB`)

---

## 1. Track-Level Model Shootout (`RAW` vs `M1 Bagged RF` vs `M2 Bagged ElasticNet` vs `M3 Shallow XGB No-CW`)

| Track (`Group`) | Model | `N` (`Tr/Mo`) | PF `1x / 2x / Swap` | Total R (`1x / Swap`) | Sharpe | MaxDD R | Calmar | LL / Base | `BSS` | `ECE %` | `PBO` | `DSR (9)` |
| :--- | :--- | ---: | :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| `TRACK_V_MSS_FVG_KZ_POOLED` (`VIRGIN`) | `RAW` | 471 (`13.09`) | `1.102/1.034/1.050` | `+31.0/+15.5` | **+0.641** | 32.45 | **+0.319** | - | `-` | - | `0.267` | `0.335` |
| `TRACK_V_MSS_FVG_KZ_POOLED` (`VIRGIN`) | `M1_BAGGED_RF` | 201 (`5.59`) | `1.561/1.459/1.492` | `+34.1/+30.6` | **+1.370** | 7.91 | **+1.438** | 0.6484/0.6558 | `+0.0145` | 4.21% | `0.267` | `0.838` |
| `TRACK_V_MSS_FVG_KZ_POOLED` (`VIRGIN`) | `M2_BAGGED_ELASTICNET` | 191 (`5.31`) | `0.981/0.926/0.943` | `-1.3/-3.9` | **-0.037** | 20.32 | **-0.021** | 0.6676/0.6558 | `-0.0195` | 5.48% | `0.267` | `0.054` |
| `TRACK_V_MSS_FVG_KZ_POOLED` (`VIRGIN`) | `M3_SHALLOW_XGB_NO_CW` | 108 (`3.0`) | `1.331/1.243/1.256` | `+10.7/+8.5` | **+0.742** | 4.64 | **+0.767** | 0.6625/0.6558 | `-0.0123` | 5.55% | `0.267` | `0.399` |
| `TRACK_V_VB_SWEEP_KZ_VIRGIN` (`VIRGIN`) | `RAW` | 771 (`21.43`) | `0.949/0.881/0.912` | `-27.1/-47.4` | **-0.394** | 50.49 | **-0.179** | - | `-` | - | `0.467` | `0.109` |
| `TRACK_V_VB_SWEEP_KZ_VIRGIN` (`VIRGIN`) | `M1_BAGGED_RF` | 118 (`3.28`) | `0.714/0.665/0.690` | `-12.7/-14.0` | **-0.821** | 12.70 | **-0.334** | 0.6464/0.6442 | `-0.0049` | 2.32% | `0.467` | `0.027` |
| `TRACK_V_VB_SWEEP_KZ_VIRGIN` (`VIRGIN`) | `M2_BAGGED_ELASTICNET` | 283 (`7.87`) | `0.801/0.750/0.776` | `-14.5/-16.7` | **-0.831** | 16.92 | **-0.287** | 0.7046/0.6442 | `-0.0474` | 4.10% | `0.467` | `0.024` |
| `TRACK_V_VB_SWEEP_KZ_VIRGIN` (`VIRGIN`) | `M3_SHALLOW_XGB_NO_CW` | 316 (`8.78`) | `0.839/0.785/0.809` | `-16.2/-19.8` | **-0.740** | 16.88 | **-0.321** | 0.6535/0.6442 | `-0.0188` | 4.49% | `0.467` | `0.037` |
| `TRACK_B_XAUUSD_H1_FVG_24H` (`BENCH`) | `RAW` | 457 (`12.7`) | `1.015/0.983/0.978` | `+4.8/-7.0` | **+0.124** | 24.60 | **+0.065** | - | `-` | - | `0.267` | `0.360` |
| `TRACK_B_XAUUSD_H1_FVG_24H` (`BENCH`) | `M1_BAGGED_RF` | 122 (`3.39`) | `0.852/0.833/0.810` | `-5.0/-6.6` | **-0.371** | 10.40 | **-0.161** | 0.6425/0.6327 | `-0.0176` | 6.21% | `0.267` | `0.118` |
| `TRACK_B_XAUUSD_H1_FVG_24H` (`BENCH`) | `M2_BAGGED_ELASTICNET` | 171 (`4.75`) | `0.939/0.919/0.894` | `-3.1/-5.5` | **-0.177** | 14.57 | **-0.071** | 0.6773/0.6327 | `-0.0260` | 6.81% | `0.267` | `0.191` |
| `TRACK_B_XAUUSD_H1_FVG_24H` (`BENCH`) | `M3_SHALLOW_XGB_NO_CW` | 241 (`6.7`) | `0.992/0.960/0.952` | `-0.9/-5.5` | **-0.006** | 14.68 | **-0.021** | 0.6777/0.6327 | `-0.0359` | 7.01% | `0.267` | `0.280` |
| `TRACK_B_XAUUSD_VB_SWEEP_24H` (`BENCH`) | `RAW` | 239 (`6.64`) | `1.062/1.046/1.011` | `+9.5/+1.7` | **+0.220** | 19.04 | **+0.167** | - | `-` | - | `0.400` | `0.577` |
| `TRACK_B_XAUUSD_VB_SWEEP_24H` (`BENCH`) | `M1_BAGGED_RF` | 169 (`4.7`) | `1.094/1.077/1.030` | `+5.0/+1.7` | **+0.225** | 8.47 | **+0.199** | 0.6884/0.6520 | `-0.0160` | 4.20% | `0.400` | `0.582` |
| `TRACK_B_XAUUSD_VB_SWEEP_24H` (`BENCH`) | `M2_BAGGED_ELASTICNET` | 169 (`4.7`) | `1.032/1.015/0.966` | `+1.7/-1.9` | **+0.069** | 7.65 | **+0.074** | 0.6689/0.6520 | `-0.0330` | 6.94% | `0.400` | `0.471` |
| `TRACK_B_XAUUSD_VB_SWEEP_24H` (`BENCH`) | `M3_SHALLOW_XGB_NO_CW` | 239 (`6.64`) | `1.052/1.036/1.000` | `+6.4/-0.1` | **+0.168** | 13.98 | **+0.152** | 0.6520/0.6520 | `+0.0000` | 3.49% | `0.400` | `0.541` |
| `TRACK_B_JPY_VB_SWEEP_KZ` (`BENCH`) | `RAW` | 353 (`9.81`) | `1.041/1.007/1.010` | `+9.4/+2.4` | **+0.113** | 22.75 | **+0.138** | - | `-` | - | `0.000` | `0.199` |
| `TRACK_B_JPY_VB_SWEEP_KZ` (`BENCH`) | `M1_BAGGED_RF` | 237 (`6.59`) | `1.155/1.123/1.117` | `+14.4/+11.1` | **+0.500** | 10.83 | **+0.444** | 0.6811/0.6529 | `-0.0163` | 4.37% | `0.000` | `0.436` |
| `TRACK_B_JPY_VB_SWEEP_KZ` (`BENCH`) | `M2_BAGGED_ELASTICNET` | 231 (`6.42`) | `1.219/1.185/1.181` | `+17.9/+15.0` | **+0.688** | 7.36 | **+0.809** | 0.6471/0.6529 | `+0.0085` | 4.30% | `0.000` | `0.570` |
| `TRACK_B_JPY_VB_SWEEP_KZ` (`BENCH`) | `M3_SHALLOW_XGB_NO_CW` | 233 (`6.48`) | `0.980/0.951/0.949` | `-1.6/-4.2` | **-0.178** | 9.74 | **-0.054** | 0.9861/0.6529 | `-0.1543` | 10.18% | `0.000` | `0.090` |

## 2. Calibration Shootout (`OOF Platt Sigmoid` vs `OOF Isotonic Regression`)

| Track | Model | `PLATT` (`LL / BSS / ECE%`) | `ISOTONIC` (`LL / BSS / ECE%`) |
| :--- | :--- | :--- | :--- |
| `TRACK_V_MSS_FVG_KZ_POOLED` | `M1_BAGGED_RF` | `0.6499 / +0.0117 / 5.63%` | `0.6484 / +0.0145 / 4.21%` |
| `TRACK_V_MSS_FVG_KZ_POOLED` | `M2_BAGGED_ELASTICNET` | `0.6589 / -0.0055 / 4.92%` | `0.6676 / -0.0195 / 5.48%` |
| `TRACK_V_MSS_FVG_KZ_POOLED` | `M3_SHALLOW_XGB_NO_CW` | `0.6629 / -0.0130 / 5.55%` | `0.6718 / -0.0038 / 4.53%` |
| `TRACK_V_VB_SWEEP_KZ_VIRGIN` | `M1_BAGGED_RF` | `0.6439 / +0.0007 / 0.68%` | `0.6461 / -0.0044 / 1.58%` |
| `TRACK_V_VB_SWEEP_KZ_VIRGIN` | `M2_BAGGED_ELASTICNET` | `0.6486 / -0.0084 / 0.92%` | `0.7039 / -0.0460 / 4.25%` |
| `TRACK_V_VB_SWEEP_KZ_VIRGIN` | `M3_SHALLOW_XGB_NO_CW` | `0.6516 / -0.0146 / 3.25%` | `0.6461 / -0.0044 / 1.31%` |
| `TRACK_B_XAUUSD_H1_FVG_24H` | `M1_BAGGED_RF` | `0.6311 / +0.0034 / 4.94%` | `0.6425 / -0.0176 / 6.21%` |
| `TRACK_B_XAUUSD_H1_FVG_24H` | `M2_BAGGED_ELASTICNET` | `0.6322 / +0.0015 / 3.11%` | `0.6773 / -0.0260 / 6.81%` |
| `TRACK_B_XAUUSD_H1_FVG_24H` | `M3_SHALLOW_XGB_NO_CW` | `0.6477 / -0.0305 / 4.54%` | `0.6611 / -0.0022 / 3.72%` |
| `TRACK_B_XAUUSD_VB_SWEEP_24H` | `M1_BAGGED_RF` | `0.6544 / -0.0047 / 3.22%` | `0.6884 / -0.0160 / 4.20%` |
| `TRACK_B_XAUUSD_VB_SWEEP_24H` | `M2_BAGGED_ELASTICNET` | `0.6583 / -0.0134 / 3.17%` | `0.6689 / -0.0330 / 6.94%` |
| `TRACK_B_XAUUSD_VB_SWEEP_24H` | `M3_SHALLOW_XGB_NO_CW` | `0.6520 / +0.0000 / 3.49%` | `0.6520 / -0.0000 / 3.37%` |
| `TRACK_B_JPY_VB_SWEEP_KZ` | `M1_BAGGED_RF` | `0.6507 / +0.0041 / 2.18%` | `0.6811 / -0.0163 / 4.37%` |
| `TRACK_B_JPY_VB_SWEEP_KZ` | `M2_BAGGED_ELASTICNET` | `0.6439 / +0.0177 / 2.22%` | `0.6471 / +0.0085 / 4.30%` |
| `TRACK_B_JPY_VB_SWEEP_KZ` | `M3_SHALLOW_XGB_NO_CW` | `0.6697 / -0.0354 / 5.59%` | `0.9739 / -0.1314 / 7.81%` |

## 3. Beyond-SOTA `Split Conformal Prediction` (90% Nominal Coverage) Lift

| Track | Model | Emp. Cov | `{1}` / `{0,1}` / `{0}` % | `No-Conf` (`PF / Sh / DD / Cal`) | `Conf 0.5x Throttle` (`PF / Sh / DD / Cal`) | `Conf 0.0x Skip` (`PF / Sh / DD / Cal`) |
| :--- | :--- | ---: | :--- | :--- | :--- | :--- |
| `TRACK_V_MSS_FVG_KZ_POOLED` | `M1_BAGGED_RF` | `90.2%` | `0% / 68% / 32%` | `1.56/+1.37/7.9/+1.44` | `1.56/+1.37/4.0/+1.44` | `0.00/+0.00/0.0/+0.00` |
| `TRACK_V_MSS_FVG_KZ_POOLED` | `M2_BAGGED_ELASTICNET` | `93.0%` | `0% / 77% / 23%` | `0.98/-0.04/20.3/-0.02` | `0.99/+0.00/10.9/-0.01` | `1.89/+0.24/1.1/+0.30` |
| `TRACK_V_MSS_FVG_KZ_POOLED` | `M3_SHALLOW_XGB_NO_CW` | `81.5%` | `0% / 50% / 50%` | `1.33/+0.74/4.6/+0.77` | `1.33/+0.74/2.3/+0.77` | `0.00/+0.00/0.0/+0.00` |
| `TRACK_V_VB_SWEEP_KZ_VIRGIN` | `M1_BAGGED_RF` | `95.3%` | `0% / 84% / 15%` | `0.71/-0.82/12.7/-0.33` | `0.74/-0.68/5.9/-0.33` | `1.91/+0.24/1.0/+0.30` |
| `TRACK_V_VB_SWEEP_KZ_VIRGIN` | `M2_BAGGED_ELASTICNET` | `96.0%` | `0% / 90% / 10%` | `0.80/-0.83/16.9/-0.29` | `0.80/-0.80/9.0/-0.29` | `0.64/-0.24/3.1/-0.12` |
| `TRACK_V_VB_SWEEP_KZ_VIRGIN` | `M3_SHALLOW_XGB_NO_CW` | `95.2%` | `0% / 83% / 17%` | `0.84/-0.74/16.9/-0.32` | `0.84/-0.73/8.2/-0.32` | `0.00/+0.00/0.0/+0.00` |
| `TRACK_B_XAUUSD_H1_FVG_24H` | `M1_BAGGED_RF` | `96.5%` | `1% / 91% / 8%` | `0.85/-0.37/10.4/-0.16` | `0.87/-0.28/6.2/-0.12` | `1.24/+0.10/2.0/+0.08` |
| `TRACK_B_XAUUSD_H1_FVG_24H` | `M2_BAGGED_ELASTICNET` | `91.7%` | `2% / 75% / 22%` | `0.94/-0.18/14.6/-0.07` | `0.88/-0.35/8.0/-0.14` | `0.42/-0.70/4.2/-0.28` |
| `TRACK_B_XAUUSD_H1_FVG_24H` | `M3_SHALLOW_XGB_NO_CW` | `88.4%` | `1% / 65% / 34%` | `0.99/-0.01/14.7/-0.02` | `0.99/-0.03/7.3/-0.04` | `0.79/-0.12/3.1/-0.07` |
| `TRACK_B_XAUUSD_VB_SWEEP_24H` | `M1_BAGGED_RF` | `95.4%` | `0% / 89% / 11%` | `1.09/+0.23/8.5/+0.20` | `1.07/+0.17/4.7/+0.14` | `0.00/-0.57/1.0/-0.33` |
| `TRACK_B_XAUUSD_VB_SWEEP_24H` | `M2_BAGGED_ELASTICNET` | `93.7%` | `1% / 83% / 16%` | `1.03/+0.07/7.7/+0.07` | `0.97/-0.12/5.5/-0.05` | `0.00/-0.80/2.0/-0.33` |
| `TRACK_B_XAUUSD_VB_SWEEP_24H` | `M3_SHALLOW_XGB_NO_CW` | `92.9%` | `0% / 74% / 26%` | `1.05/+0.17/14.0/+0.15` | `1.17/+0.49/6.1/+0.42` | `0.00/+0.00/0.0/+0.00` |
| `TRACK_B_JPY_VB_SWEEP_KZ` | `M1_BAGGED_RF` | `96.3%` | `2% / 86% / 12%` | `1.16/+0.50/10.8/+0.44` | `1.18/+0.56/5.4/+0.53` | `1.94/+0.42/2.0/+0.47` |
| `TRACK_B_JPY_VB_SWEEP_KZ` | `M2_BAGGED_ELASTICNET` | `98.9%` | `0% / 94% / 6%` | `1.22/+0.69/7.4/+0.81` | `1.23/+0.72/3.7/+0.84` | `99.90/+0.57/0.0/+1.03` |
| `TRACK_B_JPY_VB_SWEEP_KZ` | `M3_SHALLOW_XGB_NO_CW` | `83.3%` | `8% / 58% / 33%` | `0.98/-0.18/9.7/-0.05` | `0.97/-0.16/7.3/-0.06` | `0.82/-0.27/5.9/-0.21` |

## 4. Surviving Top-8 `VI / ONC / CFI` Features (Alt-Data & SMC Freshness Attribution)

| Track | Category Mix | Surviving Top-8 Features | Verdict |
| :--- | :--- | :--- | :--- |
| `TRACK_V_MSS_FVG_KZ_POOLED` | `AFML_MICRO_HMM:2, NEW_ALTDATA:1, SMC_PAPER:2, V15_MACRO:3` | `cftc_net_oi_z52, sweep_depth_atr, vix9d_vix_ratio, dtwex_lret_10d, in_ote_62_79, bis_rate_chg_60d, hmm_p_trend, spread_ratio` | **`HOLD_NO_PROMOTE`** |
| `TRACK_V_VB_SWEEP_KZ_VIRGIN` | `AFML_MICRO_HMM:4, NEW_ALTDATA:3, V15_MACRO:1` | `baa10y_z120, lz76_entropy, amihud_z60, atr_ratio_5_20, hmm_p_calm, bis_reer_z60, vix9d_vix_ratio, vix3m_vix6m_ratio` | **`HOLD_NO_PROMOTE`** |
| `TRACK_B_XAUUSD_H1_FVG_24H` | `AFML_MICRO_HMM:4, NEW_ALTDATA:1, SMC_PAPER:2, V15_MACRO:1` | `sweep_depth_atr, hmm_p_calm, direction, ffd_close, lz76_entropy, gvz_z60, breakeven_chg_20d, sadf` | **`BENCHMARK_INFO`** |
| `TRACK_B_XAUUSD_VB_SWEEP_24H` | `AFML_MICRO_HMM:2, NEW_ALTDATA:2, SMC_PAPER:4` | `direction, vix3m_vix6m_ratio, vxn_vix_spread_z60, bp_vol, amihud_z60, killzone_id, in_ote_62_79, fvg_freshness_score` | **`BENCHMARK_INFO`** |
| `TRACK_B_JPY_VB_SWEEP_KZ` | `AFML_MICRO_HMM:3, NEW_ALTDATA:1, SMC_PAPER:4` | `sweep_depth_atr, fed_net_liq_chg_13w_pct, spread_ratio, cs_spread, hmm_p_trend, killzone_id, displacement_ratio, ob_freshness_score` | **`PROMOTE_ML_TO_STAGE3 (M2_BAGGED_ELASTICNET + CONF_05)`** |

## 5. Per-Asset Breakdown Inside Pooled Tracks (`2022–2024` OOS)

| Track | Asset | `RAW` (`N/PF/R/Sh`) | `M1 + Conf 0.5x` (`N/PF/R/Sh`) | `M2 + Conf 0.5x` (`N/PF/R/Sh`) |
| :--- | :--- | :--- | :--- | :--- |
| `TRACK_V_MSS_FVG_KZ_POOLED` | `UK100` | `79/0.86/-7.9/-0.26` | `29/1.08/+0.4/+0.18` | `29/0.57/-2.3/-0.57` |
| `TRACK_V_MSS_FVG_KZ_POOLED` | `EU50` | `87/1.01/+0.5/-0.01` | `40/1.06/+0.4/-0.02` | `38/1.08/+0.5/+0.02` |
| `TRACK_V_MSS_FVG_KZ_POOLED` | `AUDNZD` | `63/1.10/+4.1/+0.25` | `29/1.14/+0.6/+0.17` | `22/0.62/-1.6/-0.55` |
| `TRACK_V_MSS_FVG_KZ_POOLED` | `EURCHF` | `72/1.08/+3.9/+0.27` | `27/1.76/+3.0/+0.65` | `33/0.77/-1.4/-0.34` |
| `TRACK_V_MSS_FVG_KZ_POOLED` | `NZDCAD` | `84/1.19/+10.1/+0.40` | `43/1.65/+4.6/+0.76` | `33/1.22/+1.4/+0.23` |
| `TRACK_V_MSS_FVG_KZ_POOLED` | `CADCHF` | `86/1.39/+20.2/+0.85` | `33/3.37/+8.1/+1.44` | `33/1.56/+3.1/+0.59` |
| `TRACK_V_VB_SWEEP_KZ_VIRGIN` | `AUDNZD` | `180/0.72/-37.7/-1.16` | `27/0.45/-3.5/-0.84` | `68/0.73/-2.6/-0.43` |
| `TRACK_V_VB_SWEEP_KZ_VIRGIN` | `EURCHF` | `201/1.40/+47.3/+1.23` | `26/2.23/+4.3/+0.82` | `73/1.27/+2.1/+0.47` |
| `TRACK_V_VB_SWEEP_KZ_VIRGIN` | `NZDCAD` | `186/0.73/-37.2/-1.15` | `37/0.29/-6.1/-1.74` | `67/0.58/-4.5/-1.06` |
| `TRACK_V_VB_SWEEP_KZ_VIRGIN` | `CADCHF` | `204/1.00/+0.6/+0.04` | `28/0.86/-0.6/-0.19` | `75/0.72/-2.8/-0.68` |
| `TRACK_B_JPY_VB_SWEEP_KZ` | `USDJPY` | `169/1.24/+25.2/+0.70` | `117/1.31/+7.2/+0.71` | `118/1.41/+8.2/+0.88` |
| `TRACK_B_JPY_VB_SWEEP_KZ` | `GBPJPY` | `184/0.87/-15.8/-0.55` | `120/1.06/+1.5/+0.07` | `113/1.05/+1.1/+0.11` |

> **STOP GATE:** Stage 2 complete with zero `Zone 3` access on the `6 STRICTLY_VIRGIN` assets. Awaiting explicit approval before **v18 Stage 3 (`CVaR LP × CPPI_100` Portfolio + `SHA-256` Blind `Zone 3`)**.
