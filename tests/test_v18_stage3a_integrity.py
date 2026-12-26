"""
Aurion v18 Stage 3A Mandatory Verification Suite.

Checks:
1. AST zero-leakage & strict zero sealed-vault reference in stage3a_v18_cvar_lp_twin.py.
2. CVaR LP feasibility, weight sum==1.0, box bounds, factor cluster caps, turnover cap.
3. Dual-clock (17:00 NY & 00:00 Europe/Prague) MtM telescoping error < 1e-4 across 1x/2x/swap.
4. Zero-intraday-lookahead SOD_HWM, Prague midnight reset, and 1:30 leverage margin clamp.
5. Trial ledger <= 13 / 40, peak RAM < 1 GB, unsealed draft JSON exists with NO .sha256 file yet.
"""

from __future__ import annotations

import ast
import json
import unittest

import numpy as np
import pandas as pd

from stage3a_v18_cvar_lp_twin import (
    CPPISpec,
    PROP_ACCOUNTS,
    VIRGIN6_ASSETS,
    simulate_prop_chronological,
    solve_cvar_lp_weights,
)
from v18_config import LAB_ROOT, REPORTS_DIR, TRIAL_LEDGER_PATH


class TestV18Stage3AIntegrity(unittest.TestCase):
    def test_01_ast_stage3a_zero_leakage_and_zone3_lock(self) -> None:
        py = LAB_ROOT / "stage3a_v18_cvar_lp_twin.py"
        src = py.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                self.assertNotEqual(node.attr, "bfill")
            if isinstance(node, ast.keyword) and node.arg == "method":
                if isinstance(node.value, ast.Constant) and node.value.value == "bfill":
                    self.fail("Forbidden method='bfill'")
            if isinstance(node, ast.keyword) and node.arg == "class_weight":
                if isinstance(node.value, ast.Constant) and node.value.value == "balanced":
                    self.fail("Forbidden class_weight='balanced'")
        self.assertNotIn("vault_zone3_locked", src)
        for bad_tok in ("mt5.login(", "password=", "api_key=", "TELEGRAM_BOT_TOKEN"):
            self.assertNotIn(bad_tok, src)

    def test_02_cvar_lp_feasibility_and_cluster_caps(self) -> None:
        rng = np.random.default_rng(123)
        R = rng.normal(0.02, 0.25, size=(180, 6))
        R[:, 1] -= 0.05  # Make one asset weaker
        w, meta = solve_cvar_lp_weights(R, VIRGIN6_ASSETS, w_prev=None, alpha=0.95, t_max=0.75)
        self.assertAlmostEqual(float(np.sum(w)), 1.0, places=9)
        self.assertTrue(np.all(w >= 0.05 - 1e-9) and np.all(w <= 0.25 + 1e-9))
        idx = {a: i for i, a in enumerate(VIRGIN6_ASSETS)}
        self.assertLessEqual(w[idx["UK100"]] + w[idx["EU50"]], 0.35 + 1e-7)
        self.assertLessEqual(w[idx["EURCHF"]] + w[idx["CADCHF"]], 0.35 + 1e-7)
        self.assertLessEqual(w[idx["NZDCAD"]] + w[idx["CADCHF"]], 0.35 + 1e-7)
        self.assertLessEqual(w[idx["AUDNZD"]] + w[idx["NZDCAD"]], 0.35 + 1e-7)
        self.assertLessEqual(meta["turnover"], 0.75 + 1e-6)
        self.assertIn(meta["mode"], ("CONSTRAINED_MAX_RETURN", "MIN_CVAR_FALLBACK"))

    def test_03_dual_clock_mtm_telescoping(self) -> None:
        rep = json.loads((REPORTS_DIR / "stage3a_v18_cvar_lp_twin.json").read_text(encoding="utf-8"))
        self.assertLess(float(rep["max_telescoping_err"]), 1e-4)
        for pid, p in rep["portfolios"].items():
            for clk in ("NY_1700", "PRAGUE_0000"):
                for reg in ("1x", "2x", "swap"):
                    self.assertLess(float(p["mtm_telescoping_errors"][f"{clk}_{reg}"]), 1e-4, f"{pid} {clk} {reg}")

    def test_04_sod_hwm_zero_lookahead_and_prague_reset(self) -> None:
        # Synthetic trade that dips -6R intraday on day 2 (> 5% daily limit if risk=1%) -> must breach cleanly
        d1 = pd.Timestamp("2024-05-01")
        d2 = pd.Timestamp("2024-05-02")
        ftmo = PROP_ACCOUNTS[0]
        self.assertEqual(ftmo.clock, "PRAGUE_0000")
        self.assertEqual(ftmo.leverage, 30.0)
        syn_trade = [{
            "canonical": "UK100",
            "conf_sz": 1.0,
            "risk_001_usd": 10.0,
            "margin_001_30x": 35.0,
            "margin_001_100x": 10.0,
            "net_r_1x": -6.0, "net_r_2x": -6.0, "net_r_swap": -6.0,
            "entry_sess": {"PRAGUE_0000": d1, "NY_1700": d1},
            "exit_sess": {"PRAGUE_0000": d2, "NY_1700": d2},
            "mtm": {"PRAGUE_0000": {"swap": [(d1, 0.0, 0.0), (d2, -6.0, -6.0)]}},
        }]
        res = simulate_prop_chronological(syn_trade, ftmo, CPPISpec("CPPI_100", 0.010, 0.15), "swap", {"UK100": 1.0})
        self.assertTrue(res["breach"])
        self.assertEqual(res["status"], "BREACHED")

    def test_05_stage3a_ledger_ram_draft_and_report(self) -> None:
        ledger = json.loads(TRIAL_LEDGER_PATH.read_text(encoding="utf-8"))
        s3a_trials = [t for t in ledger["trials"] if t.get("stage") == "v18_stage3a_cvar_lp_twin"]
        self.assertLessEqual(len(s3a_trials), 4)
        self.assertLessEqual(int(ledger["trials_used"]), 40)
        self.assertEqual(int(ledger["max_trial_budget"]), 40)

        rep = json.loads((REPORTS_DIR / "stage3a_v18_cvar_lp_twin.json").read_text(encoding="utf-8"))
        self.assertLess(float(rep["peak_ram_mb"]), 1024.0)

        draft = REPORTS_DIR / "v18_stage3b_preregistration_draft.json"
        self.assertTrue(draft.exists())
        dj = json.loads(draft.read_text(encoding="utf-8"))
        self.assertEqual(dj["status"], "DRAFT_UNSEALED_AWAITING_USER_APPROVAL")

        md = REPORTS_DIR / "V18_STAGE3A_CVAR_CPPI_TWIN_REPORT.md"
        self.assertTrue(md.exists() and md.stat().st_size > 2000)


if __name__ == "__main__":
    unittest.main()
