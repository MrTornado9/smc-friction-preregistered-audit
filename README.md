# When Smart-Money Concepts Meet Market Friction: A Hash-Sealed Multi-Asset Audit with Calibrated Meta-Labeling

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25670326.svg)](https://doi.org/10.5281/zenodo.25670326)

**Author:** Kareem Said Ahmed Esa  
Department of Bioinformatics, Faculty of Artificial Intelligence, Delta University for Science and Technology, Egypt  
**Contact:** `ai4231569@deltauniv.edu.eg`  
**Release:** `v1.2.2` (December 2026 — Final Preprint Archival Release)  
**Archival Concept DOI (Always Latest):** [`10.5281/zenodo.25670326`](https://doi.org/10.5281/zenodo.25670326) (v1.2.1 DOI: [`10.5281/zenodo.25670327`](https://doi.org/10.5281/zenodo.25670327))

---

## Official Hash-Sealed Holdout Verdict: **`NO-GO`**

Before unsealing any post-2024 market bar for our six temporally isolated instruments (**Holdout-6:** `UK100`, `EU50`, `AUDNZD`, `EURCHF`, `NZDCAD`, `CADCHF`; holdout window `2025-01-01` to `2026-12-18`, 23.5 months / 1.955 years), we locked all features, estimators, semi-annual expanding refit rules, cross-fitted (OOF) conformal sizing thresholds, equal-weight allocation, risk-twin parameters, and objective deployment gates into `reports/v18_stage3b_preregistration_sealed.json`.

| Metric / Gate | Locked Contract Requirement | Observed Holdout Outcome (`Holdout-6`, `1/N EW`, `M1+Conf90`) | Gate Verdict |
| :--- | :--- | :--- | :---: |
| **Gate 1 — Alpha & Friction** | `PF_1x >= 1.15`, `PF_rec >= 1.15`, `PF_swap >= 1.05`, `R > 0` | `PF 1.126` (95% CI `[0.724, 1.552]`, `+3.08R`), `1.136` recorded (`+3.31R`), `1.053` full swap (`+1.34R`), `1.053` stressed `2×` (`+1.36R`) | **FAIL** |
| **Gate 2 — Risk-Adjusted Quality** | Standalone annualized `Sharpe_1x >= 0.70`, `Sharpe_rec >= 0.70` | Standalone `Sharpe +0.397` (95% CI `[-0.974, +1.604]`) base / `+0.426` recorded / `+0.173` swap (MaxDD `4.41R`; vs. `RAW Matched-Vol` `p = 0.266–0.511`) | **FAIL** |
| **Gate 3 — Dual-Clock Survival** | `0/24` simulated policy breaches across 24 historical-bar scenarios | `0/24` simulated policy breaches (`0/24` Phase 1 passes; `0/2,000` MC breaches, one-sided 95% Rule-of-Three upper bound `<= 0.15%`) | **PASS** |
| **Calibration Uncertainty (R4)** | Unbiased calibration-in-the-large & debiased L2 error | `CITL = -1.27%` (95% CI `[-6.62%, +4.45%]`), Debiased L2 ECE (Kumar et al., 2019) `0.66%` (95% CI `[0.00%, 9.02%]`), L1 ECE `1.27%` (one-sided 95% upper bound `<= 7.26%`) | Unbiased UQ |
| **Truly Nested OOF Audit (R4)** | `[Post-Hoc Sensitivity]` Inner-fold-only HMM, uniqueness & weights | **Nested PurgedKFold:** `Iso PF 1.151` (`Sh +0.428`, `BSS +0.0004`, `0/288` `{1}`); `Platt PF 1.064` (`Sh +0.222`). **Nested Forward-Only Expanding:** `Iso PF 0.883` (`-5.33R`, `Sh -0.500`, `BSS -0.0397`); `Platt PF 0.974` (`-1.35R`, `Sh -0.111`, `BSS -0.0125`) | Reinforces **`NO-GO`** |
| **Overall Holdout Decision** | All three gates must pass simultaneously | Official verdict remains **`NO-GO`** (post-hoc ablations do not overturn this decision) | **`NO-GO`** |

---

## Cryptographic `SHA-256` Verification (`SHA256SUMS.txt` + Sealed Contract)

Expected digest of `reports/v18_stage3b_preregistration_sealed.json`:

```text
22869ae3bea4c8ad115fa3013ce62439179eb36c4c5da2e306d8f00c27a2b0a3
```

### Verify Sealed Specification JSON & Full Script/Data Manifest (`SHA256SUMS.txt`)
- **Linux / macOS:**
```bash
(cd reports && sha256sum -c v18_stage3b_preregistration.sha256)
sha256sum -c SHA256SUMS.txt
```
- **Windows (PowerShell):**
```powershell
(Get-FileHash -Algorithm SHA256 .\reports\v18_stage3b_preregistration_sealed.json).Hash.ToLower()
Get-Content .\reports\v18_stage3b_preregistration.sha256
```

> **Exact Hash Scope, Legacy Slug & Honest Timestamping Note:** The legacy repository slug `smc-friction-preregistered-audit` refers to this **locally hash-sealed retrospective holdout audit** (not an externally timestamped prospective pre-registration). `reports/v18_stage3b_preregistration.sha256` certifies bit-for-bit integrity of the locked JSON specification (`reports/v18_stage3b_preregistration_sealed.json`) only; it does not hash the execution script prior to runtime. Releases `v1.2.0+` add [`SHA256SUMS.txt`](SHA256SUMS.txt) hashing all core Python scripts, paper-package scripts, trade-level CSV exports, compiled PDF, and sealed JSON artifacts for archival provenance. The GitHub commit timestamp and Zenodo DOI ([`10.5281/zenodo.25670327`](https://doi.org/10.5281/zenodo.25670327)) anchor the public archive going forward and do **not** retroactively prove local pre-unseal file creation timestamps prior to publication (disclosed explicitly in Section 7.6 of the manuscript).

---

## Environment & Clean-Clone Reproducibility

- **Reference Runtime:** Python `3.10.0` (Windows x64)
- **Core Scientific Dependencies:** Pinned in [`requirements.txt`](requirements.txt) (`numpy==2.2.6`, `pandas==2.2.3`, `scipy==1.15.2`, `scikit-learn==1.6.1`, `xgboost==3.0.0`, `statsmodels==0.14.6`, `matplotlib==3.10.1`, `pyarrow==24.0.0`, `tzdata==2025.2`, `requests==2.32.3`, `psutil==7.0.0`).
- **Zero Hardcoded Paths in `paper_package/` (Verified on Clean Clone):** All `paper_package/scripts/*.py`, `paper_package/manuscript/build_and_audit_overleaf.py`, and `tests/test_v18_paper_package.py` resolve the repository root dynamically via `Path(__file__).resolve()` (with optional `AURION_V18_ROOT` override).
- **One-Command Clean-Clone Reproduction:** Run `python paper_package/scripts/reproduce_all.py` directly inside a fresh clone of this repository (without raw Parquet vaults) to verify the `SHA-256` seal, regenerate all 9 `booktabs` LaTeX tables, all 9 vector PDF/PNG figures, run the static manuscript/BibTeX/figure/table audit (`45/45` BibTeX entries, `0` undefined refs), and execute the paper-package verification tests (`tests/clean_clone_reproduce_log.txt`).
- **Full Reference Workspace Verification Log:** All `23/23` automated governance, zero-leakage AST, causal-truncation, dual-clock telescoping, nested OOF, and trade-level CSV regression tests passed in the full local workspace with raw vaults present; captured output is archived in [`tests/unittest_run_log.txt`](tests/unittest_run_log.txt).
- **Trade-Level Replication Export:** Every candidate and active Holdout-6 event across 2020–2026 (`1,049` events; `288` holdout signals / `126` active trades reproducing `PF = 1.126` and `+3.08R` verbatim) is exported in [`paper_package/data/trade_level_holdout6_2020_2026.csv`](paper_package/data/trade_level_holdout6_2020_2026.csv).
- **Note for Full Raw-Tick Pipeline Re-Execution (`--full`):** Path constants in the archived original `v18_config.py` (`LAB_ROOT`, `V14_ROOT`, `V15_ROOT`, `V16_ROOT`) remain untouched to preserve bit-for-bit archival parity with the original Stage 0–3B scripts; update them only if re-running the full raw-tick ETL from freshly downloaded Exness tick archives (see [`DATA_MANIFEST.md`](DATA_MANIFEST.md)).

---

## Repository Structure

```text
.
├── SHA256SUMS.txt                         # SHA-256 manifest of all core scripts, paper scripts, CSV & sealed JSON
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
├── tests/                                 # 23-test suite + unittest_run_log.txt + clean_clone_reproduce_log.txt
├── paper_package/
│   ├── scripts/                           # Ablations, nested OOF audits, table/figure & reproduce_all.py
│   ├── data/                              # Experiment 1–6 + R3/R4 JSONs & trade_level_holdout6_2020_2026.csv
│   ├── tables/                            # 9 publication-ready booktabs .tex tables
│   ├── figures/                           # 9 vector PDF + 300 DPI PNG figures
│   ├── PAPER_DATA_APPENDIX.md             # Consolidated numeric data appendix
│   └── manuscript/                        # Overleaf-ready main.tex, references.bib (45 refs), main.pdf (44 pp.), audit script
├── DATA_MANIFEST.md                       # Complete keyless data provenance & publication lag manifest
├── requirements.txt                       # Exact pinned core scientific libraries
├── CITATION.cff                           # Machine-readable citation metadata (v1.2.2)
├── LICENSE                                # MIT (code) + CC-BY-4.0 note (manuscript & figures)
└── .gitattributes                         # Binary / -text rules preserving SHA-256 across OSes
```
