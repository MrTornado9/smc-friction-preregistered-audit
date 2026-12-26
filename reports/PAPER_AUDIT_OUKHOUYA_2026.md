# Paper Audit — Oukhouya, Aboutabit & Hafidi (*Informatica*, May 2026)

- **Audit Source:** Firsthand inspection of official open-access Informatica PDF (`C:\Users\hp\AppData\Local\Temp\oukhouya_2026.pdf`, 14 pages, pp. 167–180)
- **Authors:** Oukhouya Mohamed Hassan, Aboutabit Noureddine, Hafidi Imad *(Laboratory LIPIM, ENSA Khouribga, University Sultan Moulay Slimane, Khouribga, Morocco)* `[VERIFIED_FROM_PAPER]`
- **Title:** *"Risk-Constrained Trade Sizing via Calibrated ML Probabilities and Linear Programming on SMC/ICT-Driven Structural Signals"* `[VERIFIED_FROM_PAPER]`
- **Venue & DOI:** *Informatica*, Vol. 50, No. 13 (2026), pp. 167–180 · `DOI: 10.31449/inf.v50i13.12899` *(Received: 12 February 2026)* `[VERIFIED_FROM_PAPER]`

---

## 1. Dataset, Chronological Splits & Reported Performance (`VERIFIED_FROM_PAPER`, Sec. 4.1–4.4)

| Item | Value in Paper | Badge |
| :--- | :--- | :---: |
| Asset & Timeframe | Single asset: **`XAUUSD` hourly (`H1`) OHLC bars** (no real tick volume, no bid/ask spread series) | `VERIFIED_FROM_PAPER` |
| Development Window | **`Jan 2023 – May 2025`** (29 months; hyperparameter tuning + rolling 3-month refits) | `VERIFIED_FROM_PAPER` |
| Held-Out Validation | **`Jun 2025 – Dec 2025`** (7 months) — **Reports ONLY calibration & tail metrics** (Brier `0.186`, ECE `6.1%`, realized `ES_0.95 = 0.036`, MDD `6.3%`); **does NOT report held-out return or Sharpe** | `VERIFIED_FROM_PAPER` |
| Cost Model (Sec. 4.1) | Proportional turnover penalty `c * |Delta w_t|`, with `c = 0.010` ATR-normalized units (`~$0.06/oz` = **`$6.00/lot`** at `$6/oz` median hourly ATR; stress `2.5x = 0.025`, Table 9 also tests `c x 2` and `c x 3`). **No overnight swap modeled.** | `VERIFIED_FROM_PAPER` |
| Exness Raw Gold Reality (Control) | Real Exness `_Raw_Spread`: **`$6.30/lot`** spread + **`$7.00/lot`** RT comm = **`$13.30/lot`** (> `2.2x` paper's `$6.00/lot`!) plus **`-468.3` pts/night** Long swap (3x Wednesday). | `VERIFIED_EXNESS_SPEC` |

### Paper Development-Period Results (`Jan 2023 – May 2025`, Table 5, `VERIFIED_FROM_PAPER`)
| Method | Return % | Sharpe | Sortino | MDD % | Turnover | Win Rate % | `ES_0.95` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SMC/ICT rules-only | 38.6% | 0.86 | 1.15 | 9.2% | 2.1 | 49.3% | 0.051 |
| ML-only | 34.1% | 0.79 | 1.08 | 10.4% | 2.8 | 50.2% | 0.056 |
| No-LP direct sizing | 36.9% | 0.83 | 1.12 | 9.9% | 2.4 | 50.9% | 0.053 |
| LP-only | 29.9% | 0.74 | 1.02 | 11.0% | 1.6 | 47.9% | 0.059 |
| **Hybrid ML–LP (proposed)** | **46.7%** | **1.18** | **1.67** | **6.8%** | **1.9** | **52.5%** | **0.044** |

### Paper Calibration Comparison (Development Rolling Folds, Table 3, `VERIFIED_FROM_PAPER`)
| Calibrator | Brier (lower) | ECE % (lower) | AUC (unchanged) | Selected |
| :--- | ---: | ---: | ---: | :---: |
| None (raw) | 0.228 | 9.6% | 0.64 | No |
| Platt (logistic) | 0.203 | 7.9% | 0.64 | No |
| **Isotonic regression** | **0.186** | **6.1%** | **0.64** | **Yes** |
| Beta calibration | 0.192 | 6.8% | 0.64 | No |

### Paper Ablation Highlights (Table 7, `VERIFIED_FROM_PAPER`)
- No calibration: `dSharpe = -0.15`, `dSortino = -0.22`, `dMDD = +1.1 pp`, `dES_0.95 = +0.004`.
- No CVaR constraint: `dSharpe = -0.19`, `dSortino = -0.27`, `dMDD = +1.6 pp`, `dES_0.95 = +0.006`.
- No session filter: `dSharpe = -0.12`, `dSortino = -0.18`, `dMDD = +0.9 pp`, `dES_0.95 = +0.003`.
- No LP (direct sizing): `dSharpe = -0.22`, `dSortino = -0.31`, `dMDD = +2.0 pp`, `dES_0.95 = +0.007`.

---

## 2. Exact Mathematical Primitives & Parameter Provenance Table

| Primitive / Parameter | Formula / Rule | Numeric Value | Badge |
| :--- | :--- | :--- | :---: |
| **Confirmed Swings** `S_t^high, S_t^low` | Most recent confirmed swing high/low available strictly at `t` (no look-ahead). | Notation & causal intent only; numeric `L, R` omitted in paper | `VERIFIED_FROM_PAPER` |
| Swing Pivot Window `(L, R)` | Pivot `p` confirmed strictly at bar `t = p + R` using `[p-L .. p+R]`. | **`L = 3, R = 3`** | `CONFIGURABLE_DEFAULT` |
| **Liquidity Sweep** `I_SWP,t` (Sec. 3.2) | Bearish: `I(H_t > S_{t-1}^high & C_t < S_{t-1}^high)`; Bullish: `I(L_t < S_{t-1}^low & C_t > S_{t-1}^low)`. | Exact formula verified | `VERIFIED_FROM_PAPER` |
| Extended Liquidity Pools (`v18`) | Adds completed prior UTC day `PDH/PDL` and completed `Asian 00:00-07:00 UTC` pools (active `hour >= 7 UTC`). | `00:00-07:00 UTC` | `CONFIGURABLE_DEFAULT` |
| Sweep Displacement Gate (`v18`) | `body_t >= 0.60 * range_t OR range_t >= 1.10 * ATR_14,t` on closed bar `t`. | `0.60`, `1.10` | `CONFIGURABLE_DEFAULT` |
| **BOS / CHoCH** `I_BOS,t` (Sec. 3.2) | Body close beyond prior internal swing; BOS (continuation) & CHoCH (reversal) **merged** for modeling; **1-bar confirmation lag** `I_BOS,t+1 <- I_BOS,t`. | Exact lag verified; `v18` emits BOTH separated (`bos_*`, `choch_*`) AND merged (`ms_break_eligible`) | `VERIFIED_FROM_PAPER` |
| **Fair Value Gap (FVG)** (Sec. 3.3) | Bullish: `H_{t-2} < L_t` (`G_t = [H_{t-2}, L_t]`); Bearish: `L_{t-2} > H_t` (`G_t = [H_t, L_{t-2}]`). | Exact 3-bar formula verified | `VERIFIED_FROM_PAPER` |
| **FVG Freshness Score** `f_t^FVG` (Sec. 3.3) | `f_t^FVG = exp(-lambda_a * a_t) * exp(-lambda_d * d_t)`, `a_t` = age in hours, `d_t = |C_t - mid(G)| / ATR_t`. | Equation verified | `VERIFIED_FROM_PAPER` |
| FVG Numeric Hyperparams | Decay rates, min gap size, max active lifetime. | `lambda_a = 1/24` (per hr), `lambda_d = 0.50`, `min_gap = 0.25 * ATR_14`, `A_max = 48` bars *(paper omits numbers)* | `CONFIGURABLE_DEFAULT` |
| **Order Block (OB)** (Sec. 3.4) | Last opposing candle `j` prior to displacement `|C_t - O_t| / ATR_t >= tau`; band `B_j^OB = [min(O_j, C_j), max(O_j, C_j)]`; active until mitigated or `A_max` / distance exceeded. | Equation & body-band verified | `VERIFIED_FROM_PAPER` |
| **OB Freshness Score** `f_t^OB` (Sec. 3.4) | `f_t^OB = exp(-eta_a * a_t) * exp(-eta_d * d_t)`. | Equation verified | `VERIFIED_FROM_PAPER` |
| OB Numeric Hyperparams | Displacement threshold, decay rates, lookback, max age. | `tau = 1.0`, `eta_a = 1/24`, `eta_d = 0.50`, `lookback = 6`, `A_max = 48` bars *(paper omits numbers)* | `CONFIGURABLE_DEFAULT` |
| **Dealing Range & `OTE_t`** (Sec. 3.5) | Midpoint `m = (L + H) / 2`. Bullish discount OTE: `Z^OTE = [H - 0.79(H-L), H - 0.62(H-L)]`; Bearish symmetric premium OTE: `[L + 0.62(H-L), L + 0.79(H-L)]`. | `[0.62, 0.79]` verified | `VERIFIED_FROM_PAPER` |
| **Sessions** (Sec. 3.7) | Static UTC windows: Asian `00:00-06:59`, London `07:00-12:59`, NY `13:00-20:59` (**no DST awareness!**). | Exact UTC windows verified | `VERIFIED_FROM_PAPER` |
| **Forecast Horizon / Labeling** (Sec. 3.6, 4.1) | Binary outcome `y_t in {0, 1}` over fixed horizon `h = 6` hours (not Triple-Barrier). | `h = 6` hours verified | `VERIFIED_FROM_PAPER` |
| **ML & Calibration** (Sec. 4.2) | Random Forest & XGBoost, rolling 3-month refit, **class-weighted loss** (explicit anti-pattern vs AFML Ch. 4 calibration!), Isotonic calibration on rolling folds. | Verified *(v18 Stage 2 forbids class_weight='balanced' and boosting chasing outliers)* | `VERIFIED_FROM_PAPER` |
| **CVaR LP Sizing** (Sec. 3.7, 4.1, 4.8) | `max w_t * pi_hat_t - c * u_t` s.t. `|w_t| <= W_max`, `u_t >= |w_t - w_{t-1}|`, `u_t <= T_max`, Rockafellar–Uryasev `CVaR_alpha(l_t) <= Gamma`, `pi_hat_t = p_hat_t * mu_t^+ - (1 - p_hat_t) * mu_t^-`. | `W_max = 1.0`, `T_max = 0.75`, `alpha = 0.95`, `Gamma = 0.045`, `S = 200` scenarios, HiGHS `1.9 ms` avg | `VERIFIED_FROM_PAPER` |

---

## 3. Critical Scientific Critiques & `v18` Gap-Closure Matrix

| # | Limitation / Gap in Oukhouya et al. (May 2026) | `Aurion_v18_AltData_SMC_AI` Upgrade | Status |
| :---: | :--- | :--- | :---: |
| 1 | **Short 29-month dev window** (`Jan 2023 – May 2025`), no held-out return/Sharpe reported for `Jun–Dec 2025` | **60-month `vault_dev` (`2020–2024`)** (`108m` for `EURUSD`) + strictly sealed `Zone 3 (2025–2026)` | Stage 0 Ready |
| 2 | **Single asset (`XAUUSD H1` only)** — zero cross-asset generalization test | **16 assets across Metals & FX & Indices**: **`6` `STRICTLY_VIRGIN`** (`UK100, EU50, AUDNZD, EURCHF, NZDCAD, CADCHF`) + `10` `EXPOSED_BENCHMARK` controls (incl. `XAUUSD, EURUSD, USDJPY, GBPJPY`) | Stage 0 Ready |
| 3 | **Stylized OHLC cost proxy (`$6/lot`)**, no real bid/ask spreads, no rollover widening, no overnight swap, no intrabar `SL-First` | **Real Exness `_Raw_Spread` tick-archived bars & spreads** + conservative floors (`EURUSD $8/lot` floor) + `$7/lot` RT comm + full MT5 swap (`3x Wed/Fri`) + `SL-First` + `16:50-17:15 NY` rollover blackout | Stage 0 Ready |
| 4 | **Static UTC sessions (`07:00-12:59`, `13:00-20:59`)** — ignores DST shifts and ICT Kill-Zones (Gap #3) | **DST-aware `ZoneInfo("America/New_York")` & `Europe/London` Kill-Zones** (`London Open 02:00-05:00 NY`, `NY AM 07:00-11:00 NY`, `Overlap 08:00-11:00 NY`) + **`Europe/Prague` FTMO Swing midnight reset** | Stage 0 Ready |
| 5 | **Zero macro / alt-data / microstructure context** — pure OHLC only | **100% Keyless Institutional Alt-Data Vault**: CBOE vol curve (`VIX1D/9D/VIX/3M/6M, VVIX, SKEW, VXN, GVZ`) + Fed Net Liquidity (`WALCL-WTREGEN-RRPONTSYD`, `WRESBAL`) + NY Fed (`SOFR/EFFR/SRF`) + FRED Credit (`BAA10Y/AAA10Y`) + `v15` Macro (`DFII10, DGS2/10, BIS, CFTC`) + Real Exness `tick_volume` (`AFML Ch. 2` bars vs time bars) | Stage 0 Ready |
| 6 | **Class-weighted XGBoost + fixed `h=6h` binary target** — distorts baseline probability calibration & chases noisy financial outliers | **Stage 2 plan:** Strictly **zero `class_weight="balanced"`**, **AFML Ch. 6 Bagging (`RF` + `ElasticNet`)** with `max_samples=avgU`, **Triple-Barrier labeling**, **Conformal Prediction** uncertainty sets, and **Out-of-Fold Platt/Isotonic calibration** audited by BSS & Log-Loss | Stage 2 Pending |
| 7 | **Cites `DSR` and `PBO` in Sec. 2.4 but NEVER computes them** — no multiple-testing budget ledger | **Formal `trial_ledger.json` (`0/40 -> 4/40` in Stage 0)** + Stage 2 **Purged CPCV, PBO, DSR** & `SHA-256` pre-registration before touching virgin `Zone 3` | Stage 0/2 Ready |
| 8 | **Standalone `CVaR LP` with no prop-firm drawdown barrier** | **Stage 2/3 plan:** **`CVaR LP × CPPI_100`** with `SOD HWM = max(balance, equity)` and both `17:00 NY` & `00:00 Europe/Prague` daily DD compatibility | Stage 2/3 Pending |
| 9 | **OHLC ambiguity & possible bar-indexing fragility** | **Automated Causal Truncation Invariance test (`<= 1e-12` at `2023-06-15`)** across every SMC primitive and every Alt-Data stationary transform | Stage 0 Ready |
