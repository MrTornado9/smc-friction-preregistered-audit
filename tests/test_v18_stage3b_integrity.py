"""
Aurion v18 Stage 3B Mandatory Integrity & Anti-Leakage Verification Suite.

Checks:
1. SHA-256 bit-for-bit match of sealed contract + AST zero .bfill() / class_weight="balanced" / secrets.
   Also confirms stage3b_v18_preregister.py contains zero vault_zone3_locked references.
2. Rolling 6-Month Causal Refit embargo audit: max_train_t1 < cutoff_ts across ALL 4 blocks & both portfolios,
   plus zero forbidden raw non-stationary levels in locked feature lists.
3. Dual-clock (NY_1700 & PRAGUE_0000) MtM telescoping < 1e-4 across ALL 4 cost regimes & both sizing modes,
   plus < 2025-01-01 Tick-Volume Bar parity <= 1e-12 on USDJPY & GBPJPY.
4. Peak RAM < 1,024 MB, trial_ledger <= 15 / 40, verdict == all(gates), Markdown report exists & complete.
"""

from __future__ import annotations

import ast
import hashlib
import json
import unittest

import pandas as pd

from stage2_v18_features import get_forbidden_raw_level_names
from v18_config import LAB_ROOT, REPORTS_DIR, TRIAL_LEDGER_PATH


class TestV18Stage3BIntegrity(unittest.TestCase):
    def test_01_sha256_seal_match_and_ast_zero_leakage(self) -> None:
        sealed_path = REPORTS_DIR / "v18_stage3b_preregistration_sealed.json"
        sha_path = REPORTS_DIR / "v18_stage3b_preregistration.sha256"
        self.assertTrue(sealed_path.exists())
        self.assertTrue(sha_path.exists())
        actual = hashlib.sha256(sealed_path.read_bytes()).hexdigest().lower()
        expected = sha_path.read_text(encoding="utf-8").strip().split()[0].lower()
        self.assertEqual(actual, expected)

        for fname in ("stage3b_v18_preregister.py", "stage3b_v18_blind_zone3.py"):
            py = LAB_ROOT / fname
            src = py.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute):
                    self.assertNotEqual(node.attr, "bfill", f"Forbidden .bfill in {fname}")
                if isinstance(node, ast.keyword) and node.arg == "method":
                    if isinstance(node.value, ast.Constant) and node.value.value == "bfill":
                        self.fail(f"Forbidden method='bfill' in {fname}")
                if isinstance(node, ast.keyword) and node.arg == "class_weight":
                    if isinstance(node.value, ast.Constant) and node.value.value == "balanced":
                        self.fail(f"Forbidden class_weight='balanced' in {fname}")
            for bad_tok in ("mt5.login(", "password=", "api_key=", "TELEGRAM_BOT_TOKEN"):
                self.assertNotIn(bad_tok, src, f"Forbidden secret token {bad_tok} in {fname}")
            if fname == "stage3b_v18_preregister.py":
                doc_node = tree.body[0].value if (tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant)) else None
                for node in ast.walk(tree):
                    if node is doc_node:
                        continue
                    if isinstance(node, ast.Constant) and isinstance(node.value, str):
                        self.assertNotIn("vault_zone3_locked", node.value)

    def test_02_rolling_refit_zero_future_leakage_and_no_raw_levels(self) -> None:
        sealed = json.loads((REPORTS_DIR / "v18_stage3b_preregistration_sealed.json").read_text(encoding="utf-8"))
        forbidden = get_forbidden_raw_level_names()
        for sec_k in ("primary_strictly_virgin", "secondary_exposed_benchmark"):
            feats = set(sealed[sec_k]["locked_top8_features"])
            self.assertEqual(len(feats.intersection(forbidden)), 0, f"Forbidden raw level in {sec_k}")

        rep = json.loads((REPORTS_DIR / "stage3b_v18_blind_zone3.json").read_text(encoding="utf-8"))
        for pid in ("P_VIRGIN6_M1_CONF", "P_BENCH_JPY_M2_CONF"):
            audits = rep["portfolios"][pid]["refit_audit"]
            self.assertEqual(len(audits), 4, f"Expected 4 rolling 6M blocks for {pid}")
            for blk in audits:
                self.assertGreaterEqual(int(blk["n_train"]), 100, f"Small train set in {pid} {blk['block']}")
                if blk["max_train_t1"] is not None:
                    self.assertLess(
                        pd.Timestamp(blk["max_train_t1"]),
                        pd.Timestamp(blk["cutoff_ts"]),
                        f"Embargo leak in {pid} {blk['block']}",
                    )

    def test_03_dual_clock_mtm_telescoping_and_volbar_parity(self) -> None:
        rep = json.loads((REPORTS_DIR / "stage3b_v18_blind_zone3.json").read_text(encoding="utf-8"))
        for pid in ("P_VIRGIN6_M1_CONF", "P_BENCH_JPY_M2_CONF"):
            errs = rep["portfolios"][pid]["mtm_telescoping_errors"]
            self.assertGreaterEqual(len(errs), 16)
            for k, v in errs.items():
                self.assertLess(float(v), 1e-4, f"MtM telescoping error {pid} {k}: {v}")
        for sym in ("USDJPY", "GBPJPY"):
            vp = rep["volbar_parity_pre2025"][sym]
            self.assertEqual(vp["pre25_bars"], vp["ref_bars"])
            self.assertLessEqual(float(vp["max_close_diff"]), 1e-12)
        for pid, pp in rep["pre2025_panel_parity"].items():
            self.assertEqual(pp["n_pre25"], pp["n_s2_ref"], pid)
            self.assertLessEqual(float(pp["max_net_r_1x_diff"]), 1e-10, pid)

    def test_04_stage3b_ram_ledger_gates_and_verdict_report(self) -> None:
        ledger = json.loads(TRIAL_LEDGER_PATH.read_text(encoding="utf-8"))
        self.assertLessEqual(int(ledger["trials_used"]), 15)
        self.assertEqual(int(ledger["max_trial_budget"]), 40)

        rep = json.loads((REPORTS_DIR / "stage3b_v18_blind_zone3.json").read_text(encoding="utf-8"))
        self.assertLess(float(rep["peak_ram_mb"]), 1024.0)
        g = rep["gates"]
        expected_v = "GO" if (g["GATE_1_ALPHA"] and g["GATE_2_SHARPE"] and g["GATE_3_PROP_SURVIVAL"]) else "NO_GO"
        self.assertEqual(rep["verdict"], expected_v)

        md = REPORTS_DIR / "V18_STAGE3B_BLIND_ZONE3_VERDICT.md"
        self.assertTrue(md.exists() and md.stat().st_size > 2000)


if __name__ == "__main__":
    unittest.main()
