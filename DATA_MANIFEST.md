# Data Manifest & Publication-Lag Governance

Raw broker tick archives and multi-gigabyte intermediate OHLCV Parquet vaults (`vault_dev/` and `vault_zone3_locked/`) are **not redistributed** in this repository due to file-size limits and upstream data terms. Every external market, volatility, liquidity, funding, credit, and macroeconomic series used in this study originates from **100% keyless, publicly accessible institutional sources** listed below, together with exact date spans and strict causal publication-lag rules (`available_date > obs_date`; zero `.bfill()` anywhere).

## 1. Historical Market Price & Tick-Spread Archives (16 Instruments, 2020–2026)

| Source | Instruments | Span | Resolution & Fields | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Exness Official Public Tick Archive** (`https://ticks.ex2archive.com`) | **Holdout-6:** `UK100`, `EU50`, `AUDNZD`, `EURCHF`, `NZDCAD`, `CADCHF`<br>**Benchmark Controls (9):** `XAUUSD`, `US500`, `USTEC`, `US30`, `EURGBP`, `USDCHF`, `AUDCAD`, `USDJPY`, `GBPJPY` | `2019-10` to `2026-12-18` (2019 warmup; Dev `< 2025-01-01`; Blind Holdout `2025-01-01` to `2026-12-18`) | Monthly `_Raw_Spread` Bid/Ask tick ZIPs streamed into `M30`, `H1`, `H4` OHLC + real `tick_volume` + `spread_median` / `spread_p90` | Streamed 1 symbol / 1 month at a time; zero raw ticks redistributed. Overnight swap points are point-in-time audited from live Exness MT5 Raw specifications and applied as static per-instrument schedules across 2020–2026 ($3\times$ Wed FX/gold, $3\times$ Fri indices) rather than a daily time-varying historical swap series. |
| **MetaTrader 5 Historical Bar Archive** | `EURUSD` (Benchmark Control) | `2020-01` to `2024-12` (Dev) | `H1`/`H4` OHLC (`tick_volume = 0`, `spread = 0`) | Conservative `$8.00/lot` floor applied in time-bar diagnostics; **explicitly excluded** from all real tick-volume bar experiments. |

## 2. Keyless Institutional Alternative-Data & Macro Feeds (2015–2026)

All raw non-stationary levels are tagged `META_FEATURE_FORBIDDEN_RAW_LEVEL` in `vault_dev/altdata/altdata_schema_governance.json` and programmatically blocked from entering any classifier. Only stationary transforms (differences, log-returns, ratios, rolling $z$-scores, or fold-local FFD) carry `STATIONARY_ML_ALLOWED`.

| Feed Family | Endpoint / Source | Exact Series | Date Span | Causal Publication Lag (`available_date`) |
| :--- | :--- | :--- | :--- | :--- |
| **CBOE Implied Volatility Surface & Tail Skew** | Direct keyless CBOE CDN historical CSVs (`cdn.cboe.com`) | `VIX1D`*, `VIX9D`, `VIX`, `VIX3M`, `VIX6M`, `VVIX`, `SKEW`, `VXN`, `GVZ` | `2015-01-01` – `2026-12` | **`+1` Business Day** (end-of-day close available next session). *`VIX1D` launched May 2022 (73.65% missing in dev) and is excluded from core features rather than backfilled.* |
| **Federal Reserve H.4.1 Net Liquidity & Reserves** | FRED keyless CSV (`fred.stlouisfed.org/graph/fredgraph.csv`) | `WALCL` (Total Assets, Mn USD), `WTREGEN` (TGA, Mn USD), `WRESBAL` (Reserves, Mn USD), `RRPONTSYD` (ON RRP, Bn USD) | `2015-01-01` – `2026-12` | Weekly H.4.1 (`WALCL`, `WTREGEN`, `WRESBAL`): **`+2` Business Days** (Wednesday balance-sheet date released Thursday evening, available Friday). Daily `RRPONTSYD`: **`+1` Business Day**. Net Liquidity verified in Bn USD: `WALCL/1000 - WTREGEN/1000 - RRPONTSYD`. |
| **NY Fed Money-Market Funding Rates** | NY Fed Markets Data API (`markets.newyorkfed.org/api/rates/...`) | `SOFR`, `EFFR`, `SRF` (Standing Repo Facility accepted volume) | `2015-01-01` – `2026-12` | **`+1` Business Day** (published 08:00 ET following business day). |
| **Corporate Credit Spreads** | FRED keyless CSV | `BAA10Y`, `AAA10Y` (plus derived `credit_spread_baa_aaa`) | `2015-01-01` – `2026-12` | **`+1` Business Day**. |
| **Baseline Macro Rates, FX & Positioning** | FRED, BIS (`data.bis.org`), & CFTC COT/TFF public archives | FRED: `DFII10`, `DGS10`, `T10Y2Y`, `DTWEXBGS` (plus breakeven yields); BIS: central-bank policy rates & REER; CFTC: net speculative open interest | `2015-01-01` – `2026-12` | FRED daily: **`+1` BDay**; CFTC Tuesday positions released Friday 15:30 ET: **`+4` calendar days / next Monday session**; BIS monthly/policy updates lagged past official release date. |

## 3. Verification Artifacts Included Directly in This Repository

To enable full auditability without re-downloading multi-gigabyte tick archives, this package directly includes:
- Immutable pre-registration contract (`reports/v18_stage3b_preregistration_sealed.json`) and its `SHA-256` digest (`reports/v18_stage3b_preregistration.sha256`).
- Complete 14-trial cumulative ledger (`trial_ledger.json`).
- Stage 0, 2, 3A, and 3B machine-readable JSON reports and narrative summaries (`reports/`), plus Stage 2 walk-forward OOS event streams (`reports/stage2_v18_oos_streams.parquet`, ~640 KB).
- All 6 paper ablation/replication datasets (`paper_package/data/*.json`, `*.csv`), LaTeX `booktabs` tables (`paper_package/tables/*.tex`), 9 vector PDF + 300 DPI PNG figures (`paper_package/figures/`), and manuscript LaTeX sources (`paper_package/manuscript/`).
