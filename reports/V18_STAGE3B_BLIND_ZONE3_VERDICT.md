# Aurion v18 Stage 3B — ONE-SHOT Blind Zone 3 (`2025–2026`) Verdict

- **VERDICT:** **`NO_GO`**
- **SHA-256 Seal:** `22869ae3bea4c8ad115fa3013ce62439179eb36c4c5da2e306d8f00c27a2b0a3` (verified prior to reading `vault_zone3_locked/`)
- **Sealed Timestamp (UTC):** `2026-12-25T17:52:50.127453+00:00`
- **Executed Timestamp (UTC):** `2026-12-25T18:04:20.885100+00:00`
- **Peak RAM:** `238.46 MB` (`< 1,024 MB`)
- **Trial Ledger:** `14 / 40`
- **Pre-Unseal Override Log:** Explicit user-authorized override prior to touching Zone 3: TRACK_V_MSS_FVG_KZ_POOLED M1_BAGGED_RF+Isotonic+Conformal_0.5x had CPCV PBO=0.267 (4/15 splits) vs strict 0.250 threshold (1 split), while delivering 6/6 profitable virgin assets, PF=1.561, Sh=+1.370, BSS=+0.0145.

## 1. Objective `GO / NO_GO` Gates (`P_VIRGIN6_M1_CONF + EW` ONLY)

| Gate | Requirement | Observed | Status |
| :--- | :--- | :--- | :---: |
| `GATE_1_ALPHA` | PF_1x>=1.15, PF_rec>=1.15, PF_swap>=1.05, TotalR_1x>0, TotalR_rec>0 | PF_1x=1.126, PF_rec=1.136, PF_swap=1.053, R_1x=+3.08, R_rec=+3.31 | **FAIL** |
| `GATE_2_SHARPE` | Sharpe_1x>=0.70, Sharpe_rec>=0.70 | Sh_1x=+0.397, Sh_rec=+0.426 | **FAIL** |
| `GATE_3_PROP_SURVIVAL` | 0.00% breach across ALL 24 Dual-Clock x 4-Regime x Dual-Sizing cells | 0/24 breached | **PASS** |

## 2. Primary `STRICTLY_VIRGIN` (`P_VIRGIN6_M1_CONF + EW`) vs `RAW` — 4 Cost Regimes (`2025–2026`)

| Regime | Variant | N (Act) | Tr/Mo | WR% | PF | Total R | Sharpe (NY) | MaxDD R | Calmar |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1x` | `M1_CONF` | 288 (126) | 5.37 | 36.51% | **1.126** | +3.08 | +0.397 | 4.41 | +0.357 |
| `1x` | `RAW` | 288 (288) | 12.28 | 33.33% | **0.948** | -10.17 | -0.230 | 36.80 | -0.141 |
| `2x` | `M1_CONF` | 288 (126) | 5.37 | 36.51% | **1.053** | +1.36 | +0.175 | 4.87 | +0.143 |
| `2x` | `RAW` | 288 (288) | 12.28 | 33.33% | **0.888** | -22.94 | -0.517 | 45.53 | -0.258 |
| `swap` | `M1_CONF` | 288 (126) | 5.37 | 36.51% | **1.053** | +1.34 | +0.173 | 4.76 | +0.144 |
| `swap` | `RAW` | 288 (288) | 12.28 | 33.33% | **0.892** | -21.68 | -0.490 | 44.65 | -0.248 |
| `recorded` | `M1_CONF` | 288 (126) | 5.37 | 36.51% | **1.136** | +3.31 | +0.426 | 4.29 | +0.395 |
| `recorded` | `RAW` | 288 (288) | 12.28 | 33.33% | **0.956** | -8.50 | -0.192 | 36.40 | -0.119 |

## 3. `2025` vs `2026` Yearly Split (`1x` / `recorded` / `swap`)

| Portfolio | Variant | Year | N (Act) | PF 1x | Total R 1x | PF Rec | Total R Rec | PF Swap | Sh 1x |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `P_VIRGIN6` | `M1_CONF` | `2025` | 156 (66) | 1.008 | +0.11 | 1.014 | +0.18 | 0.93 | +0.028 |
| `P_VIRGIN6` | `M1_CONF` | `2026` | 132 (60) | 1.256 | +2.97 | 1.271 | +3.12 | 1.191 | +0.771 |
| `P_VIRGIN6` | `RAW` | `2025` | 156 (156) | 0.836 | -17.93 | 0.841 | -17.32 | 0.784 | -0.821 |
| `P_VIRGIN6` | `RAW` | `2026` | 132 (132) | 1.09 | +7.75 | 1.104 | +8.82 | 1.031 | +0.347 |
| `P_BENCH_JPY` | `M2_CONF` | `2025` | 112 (84) | 0.889 | -1.23 | 0.89 | -1.22 | 0.855 | -0.544 |
| `P_BENCH_JPY` | `M2_CONF` | `2026` | 111 (10) | 1.21 | +0.15 | 1.211 | +0.15 | 1.142 | +0.666 |
| `P_BENCH_JPY` | `RAW` | `2025` | 112 (112) | 0.877 | -9.52 | 0.879 | -9.42 | 0.841 | -0.575 |
| `P_BENCH_JPY` | `RAW` | `2026` | 111 (111) | 0.961 | -2.92 | 0.963 | -2.75 | 0.913 | -0.169 |

## 4. `6 STRICTLY_VIRGIN` Per-Asset Breakdown (`2025–2026`)

| Asset | N (Act) | M1_CONF WR% | M1_CONF PF 1x | M1_CONF PF Rec | M1_CONF PF Swap | M1_CONF R 1x | M1_CONF R Rec | RAW PF 1x | RAW R 1x | % NZ Rec Sp Bars |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `UK100` | 51 (18) | 22.22% | 0.741 | 0.745 | 0.703 | -0.96 | -0.94 | 1.124 | +4.17 | 80.8% |
| `EU50` | 44 (21) | 47.62% | 1.849 | 1.878 | 1.804 | +3.05 | +3.12 | 1.666 | +16.40 | 69.0% |
| `AUDNZD` | 45 (27) | 40.74% | 1.449 | 1.462 | 1.372 | +2.34 | +2.40 | 0.779 | -6.88 | 78.3% |
| `EURCHF` | 41 (18) | 44.44% | 1.128 | 1.143 | 0.933 | +0.41 | +0.46 | 1.159 | +4.02 | 100.0% |
| `NZDCAD` | 58 (25) | 32.0% | 0.952 | 0.959 | 0.918 | -0.23 | -0.19 | 0.548 | -20.20 | 80.3% |
| `CADCHF` | 49 (17) | 29.41% | 0.605 | 0.605 | 0.547 | -1.54 | -1.54 | 0.786 | -7.69 | 36.4% |

## 5. Calibration & Split Conformal Coverage (`2025–2026`)

| Portfolio | BSS | ECE% | Emp Coverage | Nominal | `{1}` (n / WR% / meanR) | `{0,1}` (n / WR% / meanR) | `{0}` (n / WR% / meanR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `P_VIRGIN6_M1_CONF` | +0.0083 | 1.27% | **94.79%** | 90.0% | 0 / 0.0% / +0.00 | 245 / 33.06% / -0.06 | 43 / 34.88% / +0.09 |
| `P_BENCH_JPY_M2_CONF` | -0.0127 | 2.64% | **91.93%** | 90.0% | 0 / 0.0% / +0.00 | 174 / 31.03% / -0.09 | 49 / 36.73% / +0.07 |

## 6. Secondary `EXPOSED_BENCHMARK` (`P_BENCH_JPY_M2_CONF + DENOISED_HRP` — Excluded from Gate)

| Regime | Variant | N (Act) | Tr/Mo | WR% | PF | Total R | Sharpe (NY) | MaxDD R |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1x` | `M2_CONF` | 223 (94) | 3.99 | 34.04% | 0.923 | -0.90 | -0.238 | 2.86 |
| `1x` | `RAW` | 223 (223) | 9.47 | 32.29% | 0.924 | -11.67 | -0.375 | 25.42 |
| `2x` | `M2_CONF` | 223 (94) | 3.99 | 34.04% | 0.899 | -1.22 | -0.320 | 3.02 |
| `2x` | `RAW` | 223 (223) | 9.47 | 32.29% | 0.891 | -16.96 | -0.546 | 28.30 |
| `swap` | `M2_CONF` | 223 (94) | 3.99 | 34.04% | 0.887 | -1.37 | -0.360 | 3.20 |
| `swap` | `RAW` | 223 (223) | 9.47 | 32.29% | 0.882 | -18.69 | -0.600 | 30.05 |
| `recorded` | `M2_CONF` | 223 (94) | 3.99 | 34.04% | 0.924 | -0.89 | -0.235 | 2.86 |
| `recorded` | `RAW` | 223 (223) | 9.47 | 32.29% | 0.925 | -11.44 | -0.368 | 25.40 |

## 7. Dual-Clock Prop-Firm Digital Twin (`P_VIRGIN6_M1_CONF + EW`, Conservative & Normalized `CPPI_100`)

| Sizing Mode | Account (Clock/Lev) | Regime | Status | Breach | P1/P2 Days | Payouts ($) | MaxDayDD | MaxStatDD | EndBal ($) | Skips | MC Pass% (95% CI) | MC Breach% | MC EV ($) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CONSERVATIVE_S3A` | `FTMO_SWING_10K` (`PRAGUE_0000/30x`) | `1x` | `PHASE_1` | NO | None/None | $0.00 | 1.08% | 1.96% | $10317.04 | 0 | — | — | — |
| `CONSERVATIVE_S3A` | `FTMO_SWING_10K` (`PRAGUE_0000/30x`) | `2x` | `PHASE_1` | NO | None/None | $0.00 | 1.16% | 2.59% | $10123.89 | 0 | — | — | — |
| `CONSERVATIVE_S3A` | `FTMO_SWING_10K` (`PRAGUE_0000/30x`) | `swap` | `PHASE_1` | NO | None/None | $0.00 | 1.1% | 2.65% | $10127.96 | 0 | 0.1% [0.03-0.36] | 0.0% | $-155.00 |
| `CONSERVATIVE_S3A` | `FTMO_SWING_10K` (`PRAGUE_0000/30x`) | `recorded` | `PHASE_1` | NO | None/None | $0.00 | 1.08% | 1.9% | $10339.92 | 0 | 0.2% [0.08-0.51] | 0.0% | $-155.00 |
| `CONSERVATIVE_S3A` | `PROP_SWAPFREE_10K` (`NY_1700/100x`) | `1x` | `PHASE_1` | NO | None/None | $0.00 | 1.08% | 1.96% | $10317.04 | 0 | 0.45% [0.24-0.85] | 0.0% | $-59.00 |
| `CONSERVATIVE_S3A` | `PROP_SWAPFREE_10K` (`NY_1700/100x`) | `2x` | `PHASE_1` | NO | None/None | $0.00 | 1.16% | 2.59% | $10123.89 | 0 | — | — | — |
| `CONSERVATIVE_S3A` | `PROP_SWAPFREE_10K` (`NY_1700/100x`) | `swap` | `PHASE_1` | NO | None/None | $0.00 | 1.1% | 2.65% | $10127.96 | 0 | — | — | — |
| `CONSERVATIVE_S3A` | `PROP_SWAPFREE_10K` (`NY_1700/100x`) | `recorded` | `PHASE_1` | NO | None/None | $0.00 | 1.08% | 1.9% | $10339.92 | 0 | 0.5% [0.27-0.92] | 0.0% | $-59.00 |
| `CONSERVATIVE_S3A` | `PROP_SWAPFREE_5K` (`NY_1700/100x`) | `1x` | `PHASE_1` | NO | None/None | $0.00 | 1.07% | 1.58% | $5179.27 | 1 | — | — | — |
| `CONSERVATIVE_S3A` | `PROP_SWAPFREE_5K` (`NY_1700/100x`) | `2x` | `PHASE_1` | NO | None/None | $0.00 | 1.15% | 2.16% | $5078.48 | 1 | — | — | — |
| `CONSERVATIVE_S3A` | `PROP_SWAPFREE_5K` (`NY_1700/100x`) | `swap` | `PHASE_1` | NO | None/None | $0.00 | 1.09% | 2.19% | $5079.40 | 1 | — | — | — |
| `CONSERVATIVE_S3A` | `PROP_SWAPFREE_5K` (`NY_1700/100x`) | `recorded` | `PHASE_1` | NO | None/None | $0.00 | 1.07% | 1.52% | $5190.51 | 1 | — | — | — |
| `NORMALIZED_CPPI_100` | `FTMO_SWING_10K` (`PRAGUE_0000/30x`) | `1x` | `PHASE_1` | NO | None/None | $0.00 | 1.58% | 2.57% | $10376.05 | 0 | — | — | — |
| `NORMALIZED_CPPI_100` | `FTMO_SWING_10K` (`PRAGUE_0000/30x`) | `2x` | `PHASE_1` | NO | None/None | $0.00 | 1.59% | 3.73% | $10083.34 | 0 | — | — | — |
| `NORMALIZED_CPPI_100` | `FTMO_SWING_10K` (`PRAGUE_0000/30x`) | `swap` | `PHASE_1` | NO | None/None | $0.00 | 1.62% | 3.76% | $10109.47 | 0 | 2.45% [1.86-3.22] | 0.0% | $-154.92 |
| `NORMALIZED_CPPI_100` | `FTMO_SWING_10K` (`PRAGUE_0000/30x`) | `recorded` | `PHASE_1` | NO | None/None | $0.00 | 1.58% | 2.47% | $10427.92 | 0 | 3.85% [3.09-4.79] | 0.0% | $-154.78 |
| `NORMALIZED_CPPI_100` | `PROP_SWAPFREE_10K` (`NY_1700/100x`) | `1x` | `PHASE_1` | NO | None/None | $0.00 | 1.58% | 2.57% | $10764.32 | 0 | 6.7% [5.69-7.88] | 0.0% | $-58.79 |
| `NORMALIZED_CPPI_100` | `PROP_SWAPFREE_10K` (`NY_1700/100x`) | `2x` | `PHASE_1` | NO | None/None | $0.00 | 1.59% | 3.73% | $10083.34 | 0 | — | — | — |
| `NORMALIZED_CPPI_100` | `PROP_SWAPFREE_10K` (`NY_1700/100x`) | `swap` | `PHASE_1` | NO | None/None | $0.00 | 1.62% | 3.76% | $10109.47 | 0 | — | — | — |
| `NORMALIZED_CPPI_100` | `PROP_SWAPFREE_10K` (`NY_1700/100x`) | `recorded` | `PHASE_1` | NO | None/None | $0.00 | 1.58% | 2.47% | $10780.64 | 3 | 7.35% [6.29-8.58] | 0.0% | $-58.78 |
| `NORMALIZED_CPPI_100` | `PROP_SWAPFREE_5K` (`NY_1700/100x`) | `1x` | `PHASE_1` | NO | None/None | $0.00 | 1.57% | 2.36% | $5372.84 | 3 | — | — | — |
| `NORMALIZED_CPPI_100` | `PROP_SWAPFREE_5K` (`NY_1700/100x`) | `2x` | `PHASE_1` | NO | None/None | $0.00 | 1.54% | 3.41% | $5066.50 | 0 | — | — | — |
| `NORMALIZED_CPPI_100` | `PROP_SWAPFREE_5K` (`NY_1700/100x`) | `swap` | `PHASE_1` | NO | None/None | $0.00 | 1.56% | 3.41% | $5072.81 | 0 | — | — | — |
| `NORMALIZED_CPPI_100` | `PROP_SWAPFREE_5K` (`NY_1700/100x`) | `recorded` | `PHASE_1` | NO | None/None | $0.00 | 1.53% | 2.26% | $5394.78 | 28 | — | — | — |
