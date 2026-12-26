# When Smart-Money Concepts Meet Market Friction: A Hash-Sealed Multi-Asset Audit with Calibrated Meta-Labeling

**Author:** Kareem Said Ahmed Esa  
Department of Bioinformatics, Faculty of Artificial Intelligence, Delta University for Science and Technology, Egypt  
**Contact:** `ahuesa7@gmail.com`  
**Release:** `v1.1.0` (December 2026 — Revision R3)

---

## Official Hash-Sealed Holdout Verdict: **`NO-GO`**

Before unsealing any post-2024 market bar for our six temporally isolated instruments (**Holdout-6:** `UK100`, `EU50`, `AUDNZD`, `EURCHF`, `NZDCAD`, `CADCHF`; holdout window `2025-01-01` to `2026-12-18`, 23.5 months / 1.955 years), we locked all features, estimators, semi-annual expanding refit rules, cross-fitted (OOF) conformal sizing thresholds, equal-weight allocation, risk-twin parameters, and objective deployment gates into `reports/v18_stage3b_preregistration_sealed.json`.

| Metric / Gate | Locked Contract Requirement | Observed Holdout Outcome (`Holdout-6`, `1/N EW`, `M1+Conf90`) | Gate Verdict |
| :--- | :--- | :--- | :---: |
| **Gate 1 — Alpha & Friction** | `PF_1x >= 1.15`, `PF_rec >= 1.15`, `PF_swap >= 1.05`, `R > 0` | `PF 1.126` (95% CI `[0.724, 1.552]`, `+3.08R`), `1.136` recorded (`+3.31R`), `1.053` full swap (`+1.34R`), `1.053` stressed `2×` (`+1.36R`) | **FAIL** |
| **Gate 2 — Risk-Adjusted Quality** | Standalone annualized `Sharpe_1x >= 0.70`, `Sharpe_rec >= 0.70` | Standalone `Sharpe +0.397` (95% CI `[-0.974, +1.604]`) base / `+0.426` recorded / `+0.173` swap (MaxDD `4.41R`; vs. `RAW Matched-Vol` `p = 0.266–0.511`) | **FAIL** |
| **Gate 3 — Dual-Clock Survival** | `0/24` simulated policy breaches across 24 historical-bar scenarios | `0/24` simulated policy breaches (`0/24` Phase 1 passes; `0/2,000` MC breaches, one-sided 95% Rule-of-Three upper bound `<= 0.15%`) | **PASS** |
| **Forward-Only OOF Sensitivity** | `[Post-Hoc Sensitivity]` Strictly forward-only 5-block expanding OOF | Calibration fails (`BSS = -0.0159`, `ECE = 5.88%`) and holdout turns negative (`PF = 0.957`, `-2.20R`, `Sharpe = -0.179`, `0` `{1}` singletons) | Reinforces **`NO-GO`** |
| **Overall Holdout Decision** | All three gates must pass simultaneously | Official verdict remains **`NO-GO`** (post-hoc ablations do not overturn this decision) | **`NO-GO`** |

---

## Cryptographic `SHA-256` Verification

Expected digest of `reports/v18_stage3b_preregistration_sealed.json`:

```text
22869ae3bea4c8ad115fa3013ce62439179eb36c4c5da2e306d8f00c27a2b0a3
```

### Verify on Linux / macOS
```bash
cd reports
sha256sum -c v18_stage3b_preregistration.sha256
```

### Verify on Windows (PowerShell)
```powershell
(Get-FileHash -Algorithm SHA256 .\reports\v18_stage3b_preregistration_sealed.json).Hash.ToLower()
Get-Content .\reports\v18_stage3b_preregistration.sha256
```

> **Honest Timestamping Note:** The GitHub commit timestamp anchors the public release of this repository going forward and certifies bit-for-bit integrity of the archived files from commit time onward. It does **not** retroactively prove local pre-unseal file creation timestamps prior to publication on GitHub (as disclosed explicitly in Section 7 of the manuscript).

---

## Environment & Reproducibility

- **Reference Runtime:** Python `3.10.0` (Windows x64)
- **Core Scientific Dependencies:** Pinned in [`requirements.txt`](requirements.txt) (`numpy==2.2.6`, `pandas==2.2.3`, `scipy==1.15.2`, `scikit-learn==1.6.1`, `xgboost==3.0.0`, `statsmodels==0.14.6`, `matplotlib==3.10.1`, `pyarrow==24.0.0`, `tzdata==2025.2`, `requests==2.32.3`, `psutil==7.0.0`).
- **Verification Log:** All `23/23` automated governance, zero-leakage AST, causal-truncation, dual-clock telescoping, R3 sensitivity, and trade-level CSV regression tests passed in the reference workspace; the full captured output is archived in [`tests/unittest_run_log.txt`](tests/unittest_run_log.txt).
- **One-Command Table/Figure/Test Reproduction:** Run `python paper_package/scripts/reproduce_all.py` to regenerate all 9 `booktabs` LaTeX tables, all 9 vector PDF/PNG figures, the Overleaf bundle audit, and the complete `23/23` unit-test suite from the archived JSON/CSV data (pass `--full` when local Exness Parquet vaults are present).
- **Trade-Level Replication Export:** Every candidate and active Holdout-6 event across 2020–2026 (`1,049` events; `288` holdout signals / `126` active trades reproducing `PF = 1.126` and `+3.08R` verbatim) is exported in [`paper_package/data/trade_level_holdout6_2020_2026.csv`](paper_package/data/trade_level_holdout6_2020_2026.csv).
- **Important Path Note for Full Raw-Tick Reproduction:** Path constants in `v18_config.py` (`LAB_ROOT`, `V14_ROOT`, `V15_ROOT`, `V16_ROOT`) reference the author's original local Windows research directories and must be updated if re-running the full pipeline from freshly downloaded Exness tick archives (see [`DATA_MANIFEST.md`](DATA_MANIFEST.md)). All locked contracts, JSON experiment outputs, trade-level CSV records, statistical test artifacts, LaTeX tables, publication figures, and manuscript sources are directly inspectable and verifiable out of the box without re-downloading raw tick data.

---

## Repository Structure

```text
.
├── v18_config.py                          # Central constants, chronological lock, universe & specs
├── stage0_v18_altdata_vault.py            # Keyless CBOE/FRED/NY Fed/BIS/CFTC ETL with publication lags
├── stage0_v18_smc_engine.py               # Zero-repaint closed-bar SMC/ICT primitives (t = p + R)
├── stage0_v18_smc_diagnostic.py           # Stage 0 friction & DST Kill-Zone / tick-volume bar audit
├── stage2_v18_features.py                 # 47 strictly stationary features + fold-local HMM & FFD
├── stage2_v18_meta_conformal_cpcv.py      # PurgedKFold OOF calibration, cross-fitted conformal & CPCV
├── stage3a_v18_cvar_lp_twin.py            # 4-allocator shootout (EW, InvVol, MP-HRP, CVaR LP) & Twin
├── stage3b_v18_preregister.py             # SHA-256 contract sealer
├── stage3b_v18_blind_zone3.py             # One-shot blind 2025–2026 holdout runner (semi-annual refits)
├── trial_ledger.json                      # Immutable 14-row cumulative trial ledger (14/40 budget)
├── vault_dev/altdata/
│   └── altdata_schema_governance.json     # Programmatic raw-level ban schema (no raw parquet dumps)
├── reports/                               # Sealed contract, SHA-256 hash, Stage 0–3B JSON/MD & OOS parquet
├── tests/                                 # 23-test verification suite + captured unittest_run_log.txt
├── paper_package/
│   ├── scripts/                           # Ablation, R3 sensitivity, table/figure & reproduce_all.py
│   ├── data/                              # Experiment 1–6 + R3 JSONs & trade_level_holdout6_2020_2026.csv
│   ├── tables/                            # 9 publication-ready booktabs .tex tables
│   ├── figures/                           # 9 vector PDF + 300 DPI PNG figures
│   ├── PAPER_DATA_APPENDIX.md             # Consolidated numeric data appendix
│   └── manuscript/                        # Overleaf-ready main.tex, references.bib (43 refs), main.pdf (41 pp.)
├── DATA_MANIFEST.md                       # Complete keyless data provenance & publication lag manifest
├── requirements.txt                       # Exact pinned core scientific libraries
├── CITATION.cff                           # Machine-readable citation metadata
├── LICENSE                                # MIT (code) + CC-BY-4.0 note (manuscript & figures)
└── .gitattributes                         # Binary / -text rules preserving SHA-256 across OSes
```
