# Aurion v18 AltData + SMC/ICT AI — Stage 0 Executive Audit

- **Generated (UTC):** `2026-12-25T15:51:27.659627+00:00`
- **Chronological Scope:** Strictly `vault_dev` (`< 2025-01-01`). **6 `STRICTLY_VIRGIN` assets (`UK100, EU50, AUDNZD, EURCHF, NZDCAD, CADCHF`) remain 100% SEALED in `Zone 3 (2025–2026)`.**
- **Trial Ledger:** **`4 / 40`** (raw deterministic diagnostics only; **ZERO ML fitting** in Stage 0)
- **Peak RAM:** Alt-Data **`98.3 MB`** | SMC Diagnostic **`146.98 MB`** (`< 1,024 MB`)
- **Reference Paper Audit:** `reports/PAPER_AUDIT_OUKHOUYA_2026.md` (*Informatica* Vol. 50, No. 13, 2026)

## 1. Keyless Institutional Alternative Data Vault (`2015/2016–2026`)

| Feed | Dev Rows | Dev Obs Span | Z3 Locked Rows | Lag Violations | Publication Lag Rule |
| :--- | ---: | :--- | ---: | ---: | :--- |
| `cboe_vol_daily` | 2,607 | `2015-01-02 -> 2024-12-30` | 518 | 0 | +1 BDay (available_date = obs_date + 1 BDay) |
| `fed_liquidity_daily` | 2,603 | `2015-01-08 -> 2024-12-30` | 518 | 0 | Weekly H.4.1 (WALCL/WTREGEN/WRESBAL): +2 BDays (Wed->Fri); Daily RRPONTSYD: +1 BDay |
| `nyfed_funding_daily` | 2,607 | `2015-01-02 -> 2024-12-30` | 517 | 0 | +1 BDay (available_date = obs_date + 1 BDay) |
| `fred_credit_daily` | 2,607 | `2015-01-02 -> 2024-12-30` | 517 | 0 | +1 BDay (available_date = obs_date + 1 BDay) |

- **Fed Net Liquidity Unit Check (`WALCL/1000 - WTREGEN/1000 - RRPONTSYD`):** `2016–2024` = **`[3488.23, 7127.76]` Bn USD** | Post-QE `2020-04..2024` = **`[4656.2, 7127.76]` Bn USD** ✅
- **Short-History Coverage Note (`VIX1D`):** first valid obs = `2022-05-13` (`73.65%` missing in full dev span).
- **Optional Stage 4 Adapters (`FinBERT` / `Polymarket`):** `torch=True`, `transformers=True`, `weights_downloaded=False` (placeholder config only).

## 2. Pre-Flight `H1` / `H4` Cost-to-ATR Audit (`16` Assets)

| Asset | Virgin Tag | Source | `C2A H1 %` | `C2A H4 %` | RT Cost `H1` (`$/L`) | Selected TF | Flag |
| :--- | :--- | :---: | ---: | ---: | ---: | :---: | :--- |
| `UK100` | `STRICTLY_VIRGIN` | `v16` | `9.80%` | `4.91%` | `$2.15` | `H4` | `OK_H4_LE_6PCT` |
| `EU50` | `STRICTLY_VIRGIN` | `v16` | `13.36%` | `6.60%` | `$1.60` | `H4` | `HIGH_COST_GT_6PCT` |
| `AUDNZD` | `STRICTLY_VIRGIN` | `v16` | `16.47%` | `8.35%` | `$9.14` | `H4` | `HIGH_COST_GT_6PCT` |
| `EURCHF` | `STRICTLY_VIRGIN` | `v16` | `16.71%` | `8.44%` | `$17.35` | `H4` | `HIGH_COST_GT_6PCT` |
| `NZDCAD` | `STRICTLY_VIRGIN` | `v16` | `12.41%` | `6.05%` | `$9.77` | `H4` | `HIGH_COST_GT_6PCT` |
| `CADCHF` | `STRICTLY_VIRGIN` | `v16` | `8.78%` | `4.29%` | `$8.73` | `H4` | `OK_H4_LE_6PCT` |
| `XAUUSD` | `EXPOSED_BENCHMARK` | `v15` | `2.86%` | `1.45%` | `$13.30` | `H1` | `OK_LE_6PCT` |
| `US500` | `EXPOSED_BENCHMARK` | `v15` | `4.90%` | `2.39%` | `$0.50` | `H1` | `OK_LE_6PCT` |
| `USTEC` | `EXPOSED_BENCHMARK` | `v15` | `3.27%` | `1.62%` | `$1.50` | `H1` | `OK_LE_6PCT` |
| `US30` | `EXPOSED_BENCHMARK` | `v16` | `3.51%` | `1.76%` | `$2.70` | `H1` | `OK_LE_6PCT` |
| `EURGBP` | `EXPOSED_BENCHMARK` | `v15` | `11.23%` | `5.54%` | `$12.11` | `H4` | `OK_H4_LE_6PCT` |
| `USDCHF` | `EXPOSED_BENCHMARK` | `v15` | `8.08%` | `3.98%` | `$10.45` | `H4` | `OK_H4_LE_6PCT` |
| `AUDCAD` | `EXPOSED_BENCHMARK` | `v15` | `13.63%` | `6.86%` | `$11.16` | `H4` | `HIGH_COST_GT_6PCT` |
| `EURUSD` | `EXPOSED_BENCHMARK` | `v14` | `6.27%` | `3.08%` | `$8.00` | `H4` | `OK_H4_LE_6PCT` |
| `USDJPY` | `EXPOSED_BENCHMARK` | `v15` | `7.99%` | `3.81%` | `$8.00` | `H4` | `OK_H4_LE_6PCT` |
| `GBPJPY` | `EXPOSED_BENCHMARK` | `v15` | `6.42%` | `3.17%` | `$10.09` | `H4` | `OK_H4_LE_6PCT` |

## 3. Gap #3 Test — Pooled Raw `SMC/ICT`: `DST Kill-Zones` vs `24h Unfiltered` (`1.0x / 2.0x / Swap`)

| Trial | Scope | `N` | WR % | PF `1x / 2x / Swap` | Total R (`1x / Swap`) | Sharpe `1x` | MaxDD R | Worst Day `NY / Prague` R |
| :--- | :--- | ---: | ---: | :--- | :--- | ---: | ---: | :--- |
| `T1_SMC_SWEEP_DISP_KZ` | `ALL 16` | 8028 | 33.1% | `0.891 / 0.842 / 0.862` | `-598.71 / -774.39` | `-2.176` | 637.31 | `-11.54 / -11.54` |
| `T1_SMC_SWEEP_DISP_KZ` | `VIRGIN 6` | 2040 | 33.5% | `0.901 / 0.834 / 0.860` | `-139.91 / -201.86` | `-1.001` | 173.76 | `-7.26 / -7.26` |
| `T2_SMC_SWEEP_DISP_24H` | `ALL 16` | 10772 | 33.8% | `0.921 / 0.864 / 0.887` | `-582.93 / -843.84` | `-1.813` | 642.74 | `-13.61 / -13.61` |
| `T2_SMC_SWEEP_DISP_24H` | `VIRGIN 6` | 2687 | 32.6% | `0.853 / 0.779 / 0.820` | `-279.42 / -349.64` | `-1.747` | 318.90 | `-5.55 / -5.55` |
| `T3_SMC_MSS_FVG_KZ` | `ALL 16` | 3384 | 31.7% | `0.933 / 0.891 / 0.895` | `-155.22 / -249.86` | `-0.806` | 238.84 | `-7.14 / -7.14` |
| `T3_SMC_MSS_FVG_KZ` | `VIRGIN 6` | 761 | 35.1% | `1.072 / 1.007 / 1.018` | `+36.22 / +9.43` | `+0.389` | 43.31 | `-3.19 / -3.19` |
| `T4_SMC_MSS_FVG_24H` | `ALL 16` | 5822 | 31.8% | `0.963 / 0.911 / 0.921` | `-151.24 / -323.83` | `-0.587` | 277.37 | `-9.53 / -9.53` |
| `T4_SMC_MSS_FVG_24H` | `VIRGIN 6` | 1314 | 31.4% | `0.926 / 0.852 / 0.886` | `-69.25 / -108.62` | `-0.567` | 121.90 | `-4.22 / -4.22` |

## 4. `XAUUSD H1` Replication Benchmark (`2020–2024` Full Dev vs `2023–2024` Paper Overlap)

| Trial | Window | `N` | WR % | PF `1x / 2x / Swap` | Total R (`1x / Swap`) | Sharpe `1x` | MaxDD R | Worst Day `NY / Prague` R |
| :--- | :--- | ---: | ---: | :--- | :--- | ---: | ---: | :--- |
| `T1_SMC_SWEEP_DISP_KZ` | `2020-2024` | 985 | 32.6% | `0.876 / 0.841 / 0.856` | `-82.70 / -97.29` | `-0.877` | 90.31 | `-3.10 / -3.10` |
| `T1_SMC_SWEEP_DISP_KZ` | `2023-2024` | 391 | 32.0% | `0.868 / 0.840 / 0.851` | `-35.46 / -40.50` | `-0.933` | 44.52 | `-2.10 / -2.10` |
| `T2_SMC_SWEEP_DISP_24H` | `2020-2024` | 1329 | 33.9% | `0.934 / 0.895 / 0.906` | `-58.39 / -84.46` | `-0.525` | 69.78 | `-4.07 / -4.07` |
| `T2_SMC_SWEEP_DISP_24H` | `2023-2024` | 535 | 35.0% | `0.980 / 0.946 / 0.951` | `-7.21 / -17.45` | `-0.159` | 30.79 | `-4.07 / -4.07` |
| `T3_SMC_MSS_FVG_KZ` | `2020-2024` | 420 | 32.9% | `1.000 / 0.967 / 0.974` | `+0.13 / -7.55` | `+0.002` | 38.21 | `-2.07 / -2.07` |
| `T3_SMC_MSS_FVG_KZ` | `2023-2024` | 183 | 30.1% | `0.956 / 0.928 / 0.934` | `-5.63 / -8.61` | `-0.192` | 25.71 | `-2.05 / -2.05` |
| `T4_SMC_MSS_FVG_24H` | `2020-2024` | 732 | 34.4% | `1.067 / 1.028 / 1.027` | `+32.55 / +13.54` | `+0.355` | 36.12 | `-2.45 / -2.45` |
| `T4_SMC_MSS_FVG_24H` | `2023-2024` | 300 | 34.3% | `1.136 / 1.101 / 1.095` | `+26.96 / +19.20` | `+0.704` | 22.08 | `-2.11 / -2.11` |

## 5. Per-Asset Raw `SMC/ICT` Breakdown (`1.0x` Base Cost, Swap-Free)

| Asset | Virgin | TF | Flag | `SWP KZ` (`N/PF/R`) | `SWP 24H` (`N/PF/R`) | `FVG KZ` (`N/PF/R`) | `FVG 24H` (`N/PF/R`) |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| `UK100` | `STRICTLY_VIRGIN` | `H4` | `OK_H4_LE_6PCT` | `343/1.00/-0.6` | `421/0.86/-42.3` | `130/0.98/-1.8` | `217/0.92/-12.7` |
| `EU50` | `STRICTLY_VIRGIN` | `H4` | `HIGH_COST_GT_6PCT` | `334/1.02/+4.4` | `459/0.89/-34.4` | `147/0.99/-0.8` | `235/0.81/-32.6` |
| `AUDNZD` | `STRICTLY_VIRGIN` | `H4` | `HIGH_COST_GT_6PCT` | `325/0.79/-50.1` | `472/0.67/-120.3` | `110/1.23/+16.1` | `199/1.09/+11.7` |
| `EURCHF` | `STRICTLY_VIRGIN` | `H4` | `HIGH_COST_GT_6PCT` | `344/0.89/-26.1` | `419/0.96/-11.9` | `105/1.32/+20.1` | `200/0.88/-17.1` |
| `NZDCAD` | `STRICTLY_VIRGIN` | `H4` | `HIGH_COST_GT_6PCT` | `327/0.81/-43.7` | `457/0.89/-35.0` | `125/0.96/-3.5` | `220/0.97/-4.3` |
| `CADCHF` | `STRICTLY_VIRGIN` | `H4` | `OK_H4_LE_6PCT` | `367/0.91/-23.8` | `459/0.89/-35.5` | `144/1.06/+6.1` | `243/0.92/-14.3` |
| `XAUUSD` | `EXPOSED_BENCHMARK` | `H1` | `OK_LE_6PCT` | `985/0.88/-82.7` | `1329/0.93/-58.4` | `420/1.00/+0.1` | `732/1.07/+32.5` |
| `US500` | `EXPOSED_BENCHMARK` | `H1` | `OK_LE_6PCT` | `982/0.93/-47.8` | `1356/0.97/-28.2` | `462/0.84/-52.5` | `811/0.97/-14.4` |
| `USTEC` | `EXPOSED_BENCHMARK` | `H1` | `OK_LE_6PCT` | `1015/0.88/-87.7` | `1375/1.02/+14.9` | `470/0.79/-71.4` | `782/0.93/-36.4` |
| `US30` | `EXPOSED_BENCHMARK` | `H1` | `OK_LE_6PCT` | `991/0.99/-9.5` | `1377/0.98/-19.4` | `475/1.03/+9.4` | `795/1.03/+18.6` |
| `EURGBP` | `EXPOSED_BENCHMARK` | `H4` | `OK_H4_LE_6PCT` | `351/0.94/-15.4` | `425/0.95/-13.7` | `124/0.63/-33.3` | `228/0.78/-37.0` |
| `USDCHF` | `EXPOSED_BENCHMARK` | `H4` | `OK_H4_LE_6PCT` | `359/0.90/-25.1` | `447/0.88/-36.0` | `129/1.00/+0.2` | `217/1.05/+7.8` |
| `AUDCAD` | `EXPOSED_BENCHMARK` | `H4` | `HIGH_COST_GT_6PCT` | `308/0.53/-115.2` | `456/0.73/-90.1` | `114/0.88/-9.0` | `219/0.87/-19.9` |
| `EURUSD` | `EXPOSED_BENCHMARK` | `H4` | `OK_H4_LE_6PCT` | `350/0.75/-63.4` | `432/0.91/-26.9` | `149/0.83/-17.6` | `237/0.85/-25.4` |
| `USDJPY` | `EXPOSED_BENCHMARK` | `H4` | `OK_H4_LE_6PCT` | `296/1.02/+3.3` | `414/0.98/-4.0` | `147/0.86/-13.9` | `242/0.94/-9.7` |
| `GBPJPY` | `EXPOSED_BENCHMARK` | `H4` | `OK_H4_LE_6PCT` | `351/0.94/-15.5` | `474/0.87/-41.8` | `133/0.96/-3.4` | `245/1.01/+1.9` |

## 6. `AFML Ch. 2` Real Adaptive Tick-Volume Bars vs Time Bars (`SMC_SWEEP_DISPLACEMENT`)

> Note: v14 MT5 EURUSD recorded tick_volume=0 and spread=0; excluded from Tick-Volume Bars comparison.

| Asset | Virgin | JB Red % | `VB` Bars | `VB KZ` (`N/PF/R`) | `TB KZ` (`N/PF/R`) | `VB 24H` (`N/PF/R`) | `TB 24H` (`N/PF/R`) |
| :--- | :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| `UK100` | `STRICTLY_VIRGIN` | `+51.4%` | 6,820 | `311/0.85/-32.8` | `343/1.00/-0.6` | `414/1.00/-1.1` | `421/0.86/-42.3` |
| `AUDNZD` | `STRICTLY_VIRGIN` | `+65.4%` | 7,168 | `277/0.77/-48.2` | `325/0.79/-50.1` | `443/0.79/-69.5` | `472/0.67/-120.3` |
| `EURCHF` | `STRICTLY_VIRGIN` | `+54.8%` | 7,123 | `315/1.17/+33.2` | `344/0.89/-26.1` | `393/0.97/-8.3` | `419/0.96/-11.9` |
| `NZDCAD` | `STRICTLY_VIRGIN` | `+52.2%` | 7,169 | `300/0.90/-21.5` | `327/0.81/-43.7` | `418/0.89/-33.1` | `457/0.89/-35.0` |
| `XAUUSD` | `EXPOSED_BENCHMARK` | `+64.9%` | 7,078 | `290/0.96/-7.2` | `985/0.88/-82.7` | `382/1.13/+30.5` | `1329/0.93/-58.4` |
| `EURGBP` | `EXPOSED_BENCHMARK` | `+70.9%` | 7,083 | `335/0.70/-73.2` | `351/0.94/-15.4` | `419/0.80/-59.2` | `425/0.95/-13.7` |
| `USDCHF` | `EXPOSED_BENCHMARK` | `+82.5%` | 7,036 | `346/0.91/-21.3` | `359/0.90/-25.1` | `414/1.01/+2.9` | `447/0.88/-36.0` |
| `AUDCAD` | `EXPOSED_BENCHMARK` | `+80.5%` | 7,142 | `284/0.77/-48.4` | `308/0.53/-115.2` | `402/0.82/-51.9` | `456/0.73/-90.1` |
| `USDJPY` | `EXPOSED_BENCHMARK` | `+82.8%` | 6,974 | `270/1.11/+18.2` | `296/1.02/+3.3` | `399/1.03/+6.9` | `414/0.98/-4.0` |
| `GBPJPY` | `EXPOSED_BENCHMARK` | `+46.6%` | 7,118 | `303/1.02/+4.0` | `351/0.94/-15.5` | `404/0.98/-5.7` | `474/0.87/-41.8` |

> **STOP GATE:** Stage 0 complete with zero ML fitting and zero `Zone 3` access. Awaiting approval before **v18 Stage 2 (`Alt-Data + SMC/ICT + Conformal Prediction + AFML Bagging + CVaR LP x CPPI_100 + Purged CPCV`)**.
