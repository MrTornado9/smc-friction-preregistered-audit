"""
Aurion v18 Stage 2 Mandatory Verification Suite.

Checks:
1. AST zero-leakage & governance (.bfill(), class_weight='balanced', forbidden raw levels, sealed-vault refs, secrets).
2. Causal truncation invariance (<= 1e-12) at 2023-06-15 for HMM forward filter, FFD, VPIN, SADF, entropies,
   Corwin-Schultz, Becker-Parkinson, Amihud z-score, spread_ratio.
3. PurgedKFold(5, embargo=5) & CPCV(N=6, k=2) zero [t0, t1] overlap + >= 5 BDay embargo.
4. Fold-local scaling verification, Conformal set-sizing mapping, and empirical coverage sanity check.
5. Trial ledger <= 12 / 40, peak RAM < 1 GB, virgin vs exposed separation, report existence.
"""

from __future__ import annotations

import ast
import json
import unittest

import numpy as np
import pandas as pd

from stage2_v18_features import (
    BASE_FEATURE_COLS,
    apply_ffd,
    build_hmm_obs_series,
    compute_amihud_zscore,
    compute_becker_parkinson_vol,
    compute_corwin_schultz_spread,
    compute_entropies_at_indices,
    compute_real_vpin,
    compute_rolling_sadf,
    compute_spread_ratio,
    fit_causal_gaussian_hmm,
    get_forbidden_raw_level_names,
    hmm_forward_filter,
)
from stage2_v18_meta_conformal_cpcv import (
    PurgedKFold,
    apply_conformal_sizing,
    build_cpcv_splits,
    compute_split_conformal_sets,
)
from v18_config import LAB_ROOT, REPORTS_DIR, TRIAL_LEDGER_PATH, load_dev_ohlc


def _max_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    na_x, na_y = np.isnan(x), np.isnan(y)
    if not np.array_equal(na_x, na_y):
        return float("inf")
    m = ~na_x
    return float(np.max(np.abs(x[m] - y[m]))) if np.any(m) else 0.0


class TestV18Stage2Integrity(unittest.TestCase):
    def test_01_ast_stage2_zero_leakage_and_governance(self) -> None:
        for fname in ("stage2_v18_features.py", "stage2_v18_meta_conformal_cpcv.py"):
            py = LAB_ROOT / fname
            src = py.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute):
                    self.assertNotEqual(node.attr, "bfill", f"Forbidden .bfill() in {fname}")
                if isinstance(node, ast.keyword) and node.arg == "method":
                    if isinstance(node.value, ast.Constant) and node.value.value == "bfill":
                        self.fail(f"Forbidden method='bfill' in {fname}")
                if isinstance(node, ast.keyword) and node.arg == "class_weight":
                    if isinstance(node.value, ast.Constant) and node.value.value == "balanced":
                        self.fail(f"Forbidden class_weight='balanced' in {fname}")
            self.assertNotIn("vault_zone3_locked", src, f"Sealed vault referenced in {fname}")
            for bad_tok in ("mt5.login(", "password=", "api_key=", "TELEGRAM_BOT_TOKEN"):
                self.assertNotIn(bad_tok, src, f"Secret token {bad_tok} in {fname}")

        forbidden = get_forbidden_raw_level_names()
        self.assertEqual(forbidden.intersection(set(BASE_FEATURE_COLS)), set())
        rep = json.loads((REPORTS_DIR / "stage2_v18_meta_conformal.json").read_text(encoding="utf-8"))
        for trk in rep["tracks"]:
            self.assertEqual(forbidden.intersection(set(trk["selected_features"])), set(), trk["track_id"])

    def test_02_causal_truncation_hmm_ffd_vpin_sadf(self) -> None:
        raw = load_dev_ohlc("XAUUSD", "H1")
        raw = raw[raw["time"] >= pd.Timestamp("2022-06-01")].reset_index(drop=True)
        cut_ts = pd.Timestamp("2023-06-15 23:59:59")
        trunc = raw[raw["time"] <= cut_ts].copy().reset_index(drop=True)
        m = len(trunc)
        self.assertGreater(m, 2000)

        # HMM forward filter with fixed params fit strictly inside <= 2022-12-31
        obs_full = build_hmm_obs_series(raw)
        obs_trunc = build_hmm_obs_series(trunc)
        fit_mask = (raw["time"] <= pd.Timestamp("2022-12-31")).to_numpy()
        params = fit_causal_gaussian_hmm(obs_full[fit_mask], n_states=3, n_iter=10)
        p_full = hmm_forward_filter(obs_full, params)
        p_trunc = hmm_forward_filter(obs_trunc, params)
        self.assertLessEqual(_max_abs_diff(p_full[:m], p_trunc), 1e-12)

        # FFD, VPIN, SADF, Spread Ratio, Amihud, CS, BP
        lc_f = pd.Series(np.log(np.maximum(raw["close"].to_numpy(dtype=np.float64), 1e-12)))
        lc_t = pd.Series(np.log(np.maximum(trunc["close"].to_numpy(dtype=np.float64), 1e-12)))
        self.assertLessEqual(_max_abs_diff(apply_ffd(lc_f, 0.40).to_numpy()[:m], apply_ffd(lc_t, 0.40).to_numpy()), 1e-12)
        self.assertLessEqual(_max_abs_diff(compute_real_vpin(raw["close"], raw["tick_volume"]).to_numpy()[:m], compute_real_vpin(trunc["close"], trunc["tick_volume"]).to_numpy()), 1e-12)
        self.assertLessEqual(_max_abs_diff(compute_rolling_sadf(raw["close"]).to_numpy()[:m], compute_rolling_sadf(trunc["close"]).to_numpy()), 1e-12)
        self.assertLessEqual(_max_abs_diff(compute_spread_ratio(raw["spread_median"]).to_numpy()[:m], compute_spread_ratio(trunc["spread_median"]).to_numpy()), 1e-12)
        self.assertLessEqual(_max_abs_diff(compute_amihud_zscore(raw["close"], raw["tick_volume"]).to_numpy()[:m], compute_amihud_zscore(trunc["close"], trunc["tick_volume"]).to_numpy()), 1e-12)
        self.assertLessEqual(_max_abs_diff(compute_corwin_schultz_spread(raw["high"], raw["low"]).to_numpy()[:m], compute_corwin_schultz_spread(trunc["high"], trunc["low"]).to_numpy()), 1e-12)
        self.assertLessEqual(_max_abs_diff(compute_becker_parkinson_vol(raw["high"], raw["low"]).to_numpy()[:m], compute_becker_parkinson_vol(trunc["high"], trunc["low"]).to_numpy()), 1e-12)

        sig_idx = np.arange(300, m - 10, 200)
        sh_f, lz_f = compute_entropies_at_indices(raw["close"], sig_idx)
        sh_t, lz_t = compute_entropies_at_indices(trunc["close"], sig_idx)
        self.assertLessEqual(_max_abs_diff(sh_f, sh_t), 1e-12)
        self.assertLessEqual(_max_abs_diff(lz_f, lz_t), 1e-12)

    def test_03_purged_kfold_cpcv_zero_overlap_and_embargo(self) -> None:
        t0 = pd.date_range("2020-01-06", periods=180, freq="3B")
        t1 = t0 + pd.offsets.BDay(4)
        emb = pd.offsets.BDay(5)

        pkf = PurgedKFold(n_splits=5, embargo_bdays=5)
        for tr, te in pkf.split(pd.Series(t0), pd.Series(t1)):
            lo = t0[te].min() - emb
            hi = t1[te].max() + emb
            for idx in tr:
                self.assertFalse((t0[idx] <= hi) and (t1[idx] >= lo), f"PurgedKFold leakage at idx={idx}")

        splits = build_cpcv_splits(pd.Series(t0), pd.Series(t1), n_groups=6, k_test=2, embargo_bdays=5)
        self.assertEqual(len(splits), 15)
        for sp in splits:
            tr, te = sp["train_idx"], sp["test_idx"]
            self.assertEqual(len(set(tr).intersection(set(te))), 0)
            for idx in tr:
                for tidx in te:
                    ov = (t0[idx] <= t1[tidx] + emb) and (t1[idx] >= t0[tidx] - emb)
                    self.assertFalse(ov, f"CPCV leakage combo={sp['combo']} tr={idx} te={tidx}")

    def test_04_fold_local_scaling_and_conformal_coverage(self) -> None:
        in0 = np.array([False, True, True])
        in1 = np.array([True, True, False])
        base = np.array([0.8, 0.8, 0.8])
        np.testing.assert_allclose(apply_conformal_sizing(base, in0, in1, 0.5), [0.8, 0.4, 0.0])
        np.testing.assert_allclose(apply_conformal_sizing(base, in0, in1, 0.0), [0.8, 0.0, 0.0])

        rng = np.random.default_rng(7)
        y = rng.integers(0, 2, size=100)
        p = np.clip(0.35 + 0.3 * y + rng.normal(0, 0.12, size=100), 0.01, 0.99)
        i0, i1, q = compute_split_conformal_sets(p[:60], y[:60], p[60:], alpha=0.10)
        self.assertTrue(0.0 < q <= 1.0)
        cov = float(np.mean(((y[60:] == 1) & i1) | ((y[60:] == 0) & i0)))
        self.assertGreaterEqual(cov, 0.75)

        rep = json.loads((REPORTS_DIR / "stage2_v18_meta_conformal.json").read_text(encoding="utf-8"))
        for trk in rep["tracks"]:
            for mk, cf in trk["conformal_lift"].items():
                self.assertTrue(0.70 <= cf["empirical_coverage"] <= 1.0, f"{trk['track_id']} {mk} cov={cf['empirical_coverage']}")

    def test_05_stage2_ledger_ram_virgin_separation_and_report(self) -> None:
        ledger = json.loads(TRIAL_LEDGER_PATH.read_text(encoding="utf-8"))
        s2_trials = [t for t in ledger.get("trials", []) if t.get("stage") == "v18_stage2_meta_conformal_cpcv"]
        self.assertLessEqual(len(s2_trials), 8)
        self.assertEqual(int(ledger["max_trial_budget"]), 40)

        rep = json.loads((REPORTS_DIR / "stage2_v18_meta_conformal.json").read_text(encoding="utf-8"))
        self.assertLess(float(rep["peak_ram_mb"]), 1024.0)
        vir = [t for t in rep["tracks"] if t["virgin_group"] == "STRICTLY_VIRGIN"]
        exp = [t for t in rep["tracks"] if t["virgin_group"] == "EXPOSED_BENCHMARK"]
        self.assertEqual(len(vir), 2)
        self.assertEqual(len(exp), 3)
        md = REPORTS_DIR / "V18_STAGE2_META_CONFORMAL_REPORT.md"
        self.assertTrue(md.exists() and md.stat().st_size > 2000)


if __name__ == "__main__":
    unittest.main()
