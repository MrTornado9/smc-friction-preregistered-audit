"""
Aurion v18 Stage 0 Mandatory Verification Suite.

Checks:
1. AST zero-leakage & governance across all .py modules in Aurion_v18_AltData_SMC_AI.
2. Alt-Data publication-lag strictness (available_date > obs_date), Fed Net Liquidity unit scaling,
   dev Zone 3 hard lock, and schema governance tags.
3. Causal truncation invariance (<= 1e-12) at 2023-06-15 for ALL SMC primitives (XAUUSD H1 & US500 H1)
   AND ALL Alt-Data stationary transforms (CBOE, Fed Net Liq, NY Fed, Credit).
4. DST-aware America/New_York Kill-Zones/rollover blackout & Europe/Prague FTMO Swing midnight reset.
5. Exact 6 STRICTLY_VIRGIN / 10 EXPOSED_BENCHMARK tagging, EURUSD volbars exclusion, trial budget, RAM, reports.
"""

from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from stage0_v18_altdata_vault import (
    CBOE_RAW_COLS,
    CREDIT_RAW_COLS,
    NYFED_RAW_COLS,
    compute_cboe_stationary_features,
    compute_credit_stationary_features,
    compute_fed_liq_stationary_features,
    compute_nyfed_stationary_features,
)
from stage0_v18_smc_engine import extract_smc_primitives
from v18_config import (
    LAB_ROOT,
    REPORTS_DIR,
    TRIAL_LEDGER_PATH,
    V18_UNIVERSE,
    VAULT_DEV_ALTDATA_DIR,
    VAULT_DEV_MACRO_DIR,
    ZONE3_LOCK_UTC,
    get_ny_trading_day,
    get_prague_trading_day,
    load_dev_ohlc,
    load_dev_volbars,
)

CUTOFF = pd.Timestamp("2023-06-15 23:59:59")
CUTOFF_DATE = pd.Timestamp("2023-06-15")


def _max_abs_diff(a: pd.Series, b: pd.Series) -> float:
    x = a.to_numpy(dtype=np.float64)
    y = b.to_numpy(dtype=np.float64)
    na_x = np.isnan(x)
    na_y = np.isnan(y)
    if not np.array_equal(na_x, na_y):
        return float("inf")
    mask = ~na_x
    if not mask.any():
        return 0.0
    return float(np.max(np.abs(x[mask] - y[mask])))


class TestV18Stage0Integrity(unittest.TestCase):
    def test_01_ast_zero_leakage_and_governance(self) -> None:
        forbidden_imports = {"sklearn", "xgboost", "lightgbm", "catboost"}
        for py in sorted(LAB_ROOT.glob("*.py")):
            if py.name.startswith(("stage2_", "stage3")):
                continue
            src = py.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute):
                    self.assertNotEqual(node.attr, "bfill", f"Forbidden .bfill() in {py.name}")
                if isinstance(node, ast.keyword) and node.arg == "method":
                    if isinstance(node.value, ast.Constant) and node.value.value == "bfill":
                        self.fail(f"Forbidden method='bfill' in {py.name}")
                if isinstance(node, ast.keyword) and node.arg == "class_weight":
                    if isinstance(node.value, ast.Constant) and node.value.value == "balanced":
                        self.fail(f"Forbidden class_weight='balanced' in {py.name}")
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root = alias.name.split(".")[0]
                        self.assertNotIn(root, forbidden_imports, f"Forbidden ML import {root} in Stage 0 {py.name}")
                if isinstance(node, ast.ImportFrom) and node.module:
                    root = node.module.split(".")[0]
                    self.assertNotIn(root, forbidden_imports, f"Forbidden ML import {root} in Stage 0 {py.name}")
            if py.name in ("stage0_v18_smc_engine.py", "stage0_v18_smc_diagnostic.py"):
                self.assertNotIn("vault_zone3_locked", src, f"SMC module must NEVER reference vault_zone3_locked: {py.name}")
            for bad_tok in ("mt5.login(", "password=", "api_key=", "TELEGRAM_BOT_TOKEN"):
                self.assertNotIn(bad_tok, src, f"Potential secret literal {bad_tok} in {py.name}")

    def test_02_altdata_publication_lag_and_unit_scaling(self) -> None:
        feeds = ("cboe_vol_daily", "fed_liquidity_daily", "nyfed_funding_daily", "fred_credit_daily")
        for fname in feeds:
            df = pd.read_parquet(VAULT_DEV_ALTDATA_DIR / f"{fname}.parquet")
            obs = pd.to_datetime(df["obs_date"])
            av = pd.to_datetime(df["available_date"])
            self.assertGreater(len(df), 500, f"Too few rows in {fname}")
            self.assertTrue((av > obs).all(), f"Publication lag violation in {fname}")
            self.assertTrue((obs < ZONE3_LOCK_UTC).all(), f"Zone 3 leakage in {fname}.obs_date")
            self.assertTrue((av < ZONE3_LOCK_UTC).all(), f"Zone 3 leakage in {fname}.available_date")

        fl = pd.read_parquet(VAULT_DEV_ALTDATA_DIR / "fed_liquidity_daily.parquet")
        nl = fl["fed_net_liquidity_bn"].dropna()
        self.assertTrue(((nl > 3000.0) & (nl < 9000.0)).all(), f"Fed Net Liq range violation: {nl.min()}..{nl.max()}")
        pqe = fl[pd.to_datetime(fl["obs_date"]) >= pd.Timestamp("2020-04-01")]["fed_net_liquidity_bn"].dropna()
        self.assertTrue(((pqe > 4000.0) & (pqe < 9000.0)).all(), f"Post-QE Fed Net Liq violation: {pqe.min()}..{pqe.max()}")

        # Copied v15 macro vault checks
        for p in sorted(VAULT_DEV_MACRO_DIR.glob("*.parquet")):
            mdf = pd.read_parquet(p)
            self.assertTrue((pd.to_datetime(mdf["available_date"]) > pd.to_datetime(mdf["obs_date"])).all(), p.name)
            self.assertTrue((pd.to_datetime(mdf["available_date"]) < ZONE3_LOCK_UTC).all(), p.name)

        gov = json.loads((VAULT_DEV_ALTDATA_DIR / "altdata_schema_governance.json").read_text(encoding="utf-8"))
        for c in CBOE_RAW_COLS:
            self.assertEqual(gov["datasets"]["cboe_vol_daily"][c], "META_FEATURE_FORBIDDEN_RAW_LEVEL")
        self.assertEqual(gov["datasets"]["fed_liquidity_daily"]["fed_net_liquidity_bn"], "META_FEATURE_FORBIDDEN_RAW_LEVEL")
        self.assertEqual(gov["datasets"]["fed_liquidity_daily"]["fed_net_liq_chg_4w_pct"], "STATIONARY_ML_ALLOWED")

    def test_03_causal_truncation_invariance(self) -> None:
        # A) SMC primitives on XAUUSD H1 & US500 H1
        smc_cols = [
            "atr14", "disp_ratio", "paper_disp_flag", "has_displacement",
            "conf_swing_high", "conf_swing_low", "pivot_high_event", "pivot_low_event",
            "pdh", "pdl", "asian_high", "asian_low",
            "swp_swing_bull", "swp_swing_bear", "bull_sweep", "bear_sweep",
            "bos_bull_eligible", "bos_bear_eligible", "choch_bull_eligible", "choch_bear_eligible",
            "ms_break_eligible", "ms_dir",
            "f_fvg_bull", "f_fvg_bear", "fvg_bull_retest", "fvg_bear_retest",
            "f_ob_bull", "f_ob_bear", "ote_bull", "ote_bear", "premium_discount_pos",
            "kz_london_open", "kz_ny_am", "kz_overlap", "in_killzone", "is_ny_rollover_blackout",
        ]
        for sym in ("XAUUSD", "US500"):
            raw = load_dev_ohlc(sym, "H1")
            raw = raw[raw["time"] >= pd.Timestamp("2022-01-01")].reset_index(drop=True)
            full_f = extract_smc_primitives(raw)
            trunc_raw = raw[raw["time"] <= CUTOFF].copy().reset_index(drop=True)
            trunc_f = extract_smc_primitives(trunc_raw)
            m = len(trunc_f)
            self.assertGreater(m, 1000)
            for col in smc_cols:
                diff = _max_abs_diff(full_f[col].iloc[:m], trunc_f[col])
                self.assertLessEqual(diff, 1e-12, f"{sym} H1 SMC truncation mismatch on {col}: {diff}")

        # B) Alt-Data stationary transforms
        cboe = pd.read_parquet(VAULT_DEV_ALTDATA_DIR / "cboe_vol_daily.parquet")
        cboe_raw = cboe[["obs_date"] + CBOE_RAW_COLS]
        cboe_t = compute_cboe_stationary_features(cboe_raw[pd.to_datetime(cboe_raw["obs_date"]) <= CUTOFF_DATE])
        cboe_full_sub = cboe[pd.to_datetime(cboe["obs_date"]) <= CUTOFF_DATE].reset_index(drop=True)
        for col in ("vix9d_vix_ratio", "vix_vix3m_ratio", "vvix_z60", "skew_z60", "gvz_z60"):
            self.assertLessEqual(_max_abs_diff(cboe_full_sub[col], cboe_t[col]), 1e-12, f"CBOE {col}")

        cred = pd.read_parquet(VAULT_DEV_ALTDATA_DIR / "fred_credit_daily.parquet")
        cred_t = compute_credit_stationary_features(cred[["obs_date"] + ["baa10y", "aaa10y"]][pd.to_datetime(cred["obs_date"]) <= CUTOFF_DATE])
        cred_sub = cred[pd.to_datetime(cred["obs_date"]) <= CUTOFF_DATE].reset_index(drop=True)
        for col in ("credit_spread_baa_aaa", "baa10y_chg_20d", "baa10y_z120"):
            self.assertLessEqual(_max_abs_diff(cred_sub[col], cred_t[col]), 1e-12, f"CREDIT {col}")

        nyf = pd.read_parquet(VAULT_DEV_ALTDATA_DIR / "nyfed_funding_daily.parquet")
        nyf_t = compute_nyfed_stationary_features(nyf[["obs_date"] + NYFED_RAW_COLS][pd.to_datetime(nyf["obs_date"]) <= CUTOFF_DATE])
        nyf_sub = nyf[pd.to_datetime(nyf["obs_date"]) <= CUTOFF_DATE].reset_index(drop=True)
        for col in ("sofr_effr_spread_bp", "sofr_effr_spread_z60"):
            self.assertLessEqual(_max_abs_diff(nyf_sub[col], nyf_t[col]), 1e-12, f"NYFED {col}")

        fl = pd.read_parquet(VAULT_DEV_ALTDATA_DIR / "fed_liquidity_daily.parquet")
        # Construct component series strictly observed <= CUTOFF_DATE - 3 days to simulate real-time cutoff
        fl_raw_full = {
            "WALCL": pd.Series(fl["walcl_bn"].to_numpy() * 1000.0, index=pd.to_datetime(fl["available_date"]) - pd.offsets.BDay(2)),
            "WTREGEN": pd.Series(fl["wtregen_bn"].to_numpy() * 1000.0, index=pd.to_datetime(fl["available_date"]) - pd.offsets.BDay(2)),
            "WRESBAL": pd.Series(fl["wresbal_bn"].to_numpy() * 1000.0, index=pd.to_datetime(fl["available_date"]) - pd.offsets.BDay(2)),
            "RRPONTSYD": pd.Series(fl["rrp_bn"].to_numpy(), index=pd.to_datetime(fl["available_date"]) - pd.offsets.BDay(1)),
        }
        fl_re_full = compute_fed_liq_stationary_features(fl_raw_full)
        fl_raw_cut = {
            "WALCL": fl_raw_full["WALCL"][(fl_raw_full["WALCL"].index + pd.offsets.BDay(2)) <= CUTOFF_DATE],
            "WTREGEN": fl_raw_full["WTREGEN"][(fl_raw_full["WTREGEN"].index + pd.offsets.BDay(2)) <= CUTOFF_DATE],
            "WRESBAL": fl_raw_full["WRESBAL"][(fl_raw_full["WRESBAL"].index + pd.offsets.BDay(2)) <= CUTOFF_DATE],
            "RRPONTSYD": fl_raw_full["RRPONTSYD"][(fl_raw_full["RRPONTSYD"].index + pd.offsets.BDay(1)) <= CUTOFF_DATE],
        }
        fl_re_cut = compute_fed_liq_stationary_features(fl_raw_cut)
        cut_avail = pd.Timestamp(fl_re_cut["available_date"].max())
        self.assertLessEqual(cut_avail, CUTOFF_DATE)
        fl_full_sub = fl_re_full[pd.to_datetime(fl_re_full["available_date"]) <= cut_avail].reset_index(drop=True)
        for col in ("fed_net_liquidity_bn", "fed_net_liq_chg_4w_pct", "fed_net_liq_z52w"):
            self.assertLessEqual(_max_abs_diff(fl_full_sub[col], fl_re_cut[col]), 1e-12, f"FED_LIQ {col}")

    def test_04_dst_killzones_and_ftmo_prague_reset(self) -> None:
        # Winter (EST UTC-5, CET UTC+1) vs Summer (EDT UTC-4, CEST UTC+2)
        rows = [
            {"time": "2024-01-15 13:00:00", "open": 100, "high": 101, "low": 99, "close": 100.5},  # 08:00 EST -> NY AM + Overlap
            {"time": "2024-01-15 22:00:00", "open": 100, "high": 101, "low": 99, "close": 100.5},  # 17:00 EST -> Rollover blackout + next NY day
            {"time": "2024-01-15 23:30:00", "open": 100, "high": 101, "low": 99, "close": 100.5},  # 00:30 CET next Prague day!
            {"time": "2024-07-15 12:00:00", "open": 100, "high": 101, "low": 99, "close": 100.5},  # 08:00 EDT -> NY AM + Overlap
            {"time": "2024-07-15 21:00:00", "open": 100, "high": 101, "low": 99, "close": 100.5},  # 17:00 EDT -> Rollover blackout
            {"time": "2024-07-15 22:30:00", "open": 100, "high": 101, "low": 99, "close": 100.5},  # 00:30 CEST next Prague day!
        ]
        df = pd.DataFrame(rows)
        feat = extract_smc_primitives(df)
        self.assertEqual(int(feat.loc[0, "kz_overlap"]), 1)
        self.assertEqual(int(feat.loc[1, "is_ny_rollover_blackout"]), 1)
        self.assertEqual(feat.loc[1, "ny_trading_day"], "2024-01-16")
        self.assertEqual(feat.loc[0, "prague_trading_day"], "2024-01-15")
        self.assertEqual(feat.loc[2, "prague_trading_day"], "2024-01-16")
        self.assertEqual(int(feat.loc[3, "kz_overlap"]), 1)
        self.assertEqual(int(feat.loc[4, "is_ny_rollover_blackout"]), 1)
        self.assertEqual(feat.loc[4, "ny_trading_day"], "2024-07-16")
        self.assertEqual(feat.loc[3, "prague_trading_day"], "2024-07-15")
        self.assertEqual(feat.loc[5, "prague_trading_day"], "2024-07-16")

    def test_05_virgin_tagging_eurusd_exclusion_and_reports(self) -> None:
        vir = [u["canonical"] for u in V18_UNIVERSE if u["virgin_status"] == "STRICTLY_VIRGIN"]
        exp = [u["canonical"] for u in V18_UNIVERSE if u["virgin_status"] == "EXPOSED_BENCHMARK"]
        self.assertEqual(sorted(vir), sorted(["UK100", "EU50", "AUDNZD", "EURCHF", "NZDCAD", "CADCHF"]))
        self.assertEqual(len(exp), 10)
        with self.assertRaises(ValueError):
            load_dev_volbars("EURUSD")

        ledger = json.loads(TRIAL_LEDGER_PATH.read_text(encoding="utf-8"))
        stage0_trials = [t for t in ledger.get("trials", []) if t.get("stage") == "v18_stage0_raw_smc_diagnostic"]
        self.assertLessEqual(len(stage0_trials), 4)
        self.assertEqual(int(ledger["max_trial_budget"]), 40)

        alt_rep = json.loads((REPORTS_DIR / "stage0_v18_altdata_audit.json").read_text(encoding="utf-8"))
        smc_rep = json.loads((REPORTS_DIR / "stage0_v18_smc_diagnostic.json").read_text(encoding="utf-8"))
        self.assertLess(float(alt_rep["peak_ram_mb"]), 1024.0)
        self.assertLess(float(smc_rep["peak_ram_mb"]), 1024.0)
        self.assertNotIn("EURUSD", smc_rep["volbar_vs_timebar"])
        self.assertEqual(len(smc_rep["volbar_vs_timebar"]), 10)

        for md in ("PAPER_AUDIT_OUKHOUYA_2026.md", "V18_STAGE0_ALTDATA_SMC_AUDIT.md"):
            p = REPORTS_DIR / md
            self.assertTrue(p.exists() and p.stat().st_size > 1000, f"Missing or empty report: {md}")


if __name__ == "__main__":
    unittest.main()
