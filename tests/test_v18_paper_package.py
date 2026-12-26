"""
Causal Multi-Asset Audit Framework — Paper Package Integrity & Regression Verification Suite.

Checks:
1. Original Stage 3B SHA-256 seal & sealed JSON are 100% unchanged (zero tampering!).
2. AST zero .bfill(), zero method='bfill', zero class_weight='balanced', zero hardcoded secrets
   across all paper_package/scripts/*.py.
3. Exp 1: M1_Conf90_05 (2025-2026) standalone & union-aligned metrics match frozen stage3b
   (n_active, PF, Total R, MaxDD, Calmar <= 0.002, sharpe_standalone_s3b <= 0.002);
   Table 1 Sharpe diff (M1_NoConf - RAW) matches Table 1C delta_sharpe (<= 0.002);
   RAW_MATCHED_VOL daily_vol matches M1_Conf90_05 daily_vol (<= 1e-4).
4. Exp 2: PAPER_PROXY and EXNESS_REAL have 100% identical n across all 3 windows (Ceteris Paribus).
5. Exp 4: Holdout-6 total_r_kz and total_r_24h match Stage 0 pooled_summary within <= 0.02R.
6. Exp 5: Default center cell (3,3)/0.25 matches Stage 0 T3 (N=761, PF=1.072).
7. Exp 6: Zero $0.00 / non-None rollover spread entries when n_roll_bars_z3 == 0.
8. All 9 PNG + 9 PDF figures exist & non-empty; all 8 booktabs .tex tables exist with balanced
   environments & zero unescaped % or _ outside math/labels; PAPER_DATA_APPENDIX.md exists;
   Peak RAM < 1,024 MB.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import unittest
from pathlib import Path

LAB_ROOT = Path(os.environ.get("AURION_V18_ROOT", str(Path(__file__).resolve().parents[1])))
REPORTS_DIR = LAB_ROOT / "reports"
PKG_ROOT = LAB_ROOT / "paper_package"
EXPECTED_SHA256 = "22869ae3bea4c8ad115fa3013ce62439179eb36c4c5da2e306d8f00c27a2b0a3"

EXPECTED_FIGS = (
    "fig1_pipeline_architecture",
    "fig2_killzone_and_volbars",
    "fig3_oukhouya_2026_replication",
    "fig4_equity_drawdown_ablation",
    "fig5_calibration_reliability",
    "fig6_conformal_coverage_sweep",
    "fig7_feature_importance_logo",
    "fig8_prop_twin_dual_clock",
    "fig9_smc_sensitivity_heatmap",
)

EXPECTED_TABLES = (
    "tab1_exp1_conformal_ablation.tex",
    "tab1b_exp1_conformal_sweep.tex",
    "tab1c_exp1_stat_tests.tex",
    "tab2_exp2_oukhouya_replication.tex",
    "tab3_exp3_logo_feature_ablation.tex",
    "tab4_exp4_killzone_volbars_stats.tex",
    "tab5_exp5_smc_sensitivity_grid.tex",
    "tab6_exp6_limitations_cost_audit.tex",
    "tab7_r3_forward_oof_and_spread.tex",
)


class TestV18PaperPackage(unittest.TestCase):
    def test_01_original_seal_intact_and_ast_clean(self) -> None:
        sealed_p = REPORTS_DIR / "v18_stage3b_preregistration_sealed.json"
        sha_p = REPORTS_DIR / "v18_stage3b_preregistration.sha256"
        self.assertEqual(hashlib.sha256(sealed_p.read_bytes()).hexdigest().lower(), EXPECTED_SHA256)
        self.assertEqual(sha_p.read_text(encoding="utf-8").strip().split()[0].lower(), EXPECTED_SHA256)

        scripts = sorted((PKG_ROOT / "scripts").glob("*.py"))
        self.assertEqual(len(scripts), 5)
        for py in scripts:
            src = py.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute):
                    self.assertNotEqual(node.attr, "bfill", f"Forbidden .bfill in {py.name}")
                if isinstance(node, ast.keyword) and node.arg == "method":
                    if isinstance(node.value, ast.Constant) and node.value.value == "bfill":
                        self.fail(f"Forbidden method='bfill' in {py.name}")
                if isinstance(node, ast.keyword) and node.arg == "class_weight":
                    if isinstance(node.value, ast.Constant) and node.value.value == "balanced":
                        self.fail(f"Forbidden class_weight='balanced' in {py.name}")
            for bad_tok in ("mt5.login(", "password=", "api_key=", "TELEGRAM_BOT_TOKEN"):
                self.assertNotIn(bad_tok, src, f"Forbidden secret token {bad_tok} in {py.name}")
            # Enforce zero hardcoded host Windows paths across all portable paper_package scripts!
            self.assertNotIn("C:\\Users\\", src, f"Hardcoded host path found in {py.name}")
        audit_py = PKG_ROOT / "manuscript" / "build_and_audit_overleaf.py"
        if audit_py.exists():
            self.assertNotIn("C:\\Users\\", audit_py.read_text(encoding="utf-8"), "Hardcoded host path in build_and_audit_overleaf.py")

    def test_02_parity_ram_and_exp_outputs(self) -> None:
        meta = json.loads((PKG_ROOT / "data" / "paper_experiments_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["original_sha256_seal_verified"], EXPECTED_SHA256)
        self.assertLess(float(meta["peak_ram_mb"]), 1024.0)

        # Exp 1 vs frozen Stage 3B + arithmetic subtraction + RAW_MATCHED_VOL + Calmar
        s3b = json.loads((REPORTS_DIR / "stage3b_v18_blind_zone3.json").read_text(encoding="utf-8"))
        e1 = json.loads((PKG_ROOT / "data" / "exp1_conformal_ablation.json").read_text(encoding="utf-8"))
        for reg in ("1x", "recorded", "swap"):
            obs = e1["virgin6_2025_2026"]["metrics"][reg]["M1_Conf90_05"]
            sa = e1["virgin6_2025_2026"]["standalone_s3b"][reg]
            ref = s3b["portfolios"]["P_VIRGIN6_M1_CONF"]["regime_metrics"]["M1_CONF"][reg]
            self.assertEqual(obs["n_active"], ref["n_active"])
            self.assertAlmostEqual(obs["pf"], ref["pf"], delta=1e-3)
            self.assertAlmostEqual(obs["total_r"], ref["total_r"], delta=1e-2)
            self.assertAlmostEqual(obs["max_dd_r"], ref["max_dd_r"], delta=1e-2)
            self.assertAlmostEqual(obs["calmar"], ref["calmar"], delta=0.002)
            self.assertAlmostEqual(obs["sharpe_standalone_s3b"], ref["sharpe"], delta=0.002)
            self.assertAlmostEqual(sa["sharpe"], ref["sharpe"], delta=0.002)
            for per in ("2022_2024", "2025_2026"):
                mv = e1[f"virgin6_{per}"]["metrics"][reg]["RAW_MATCHED_VOL"]
                c90 = e1[f"virgin6_{per}"]["metrics"][reg]["M1_Conf90_05"]
                self.assertAlmostEqual(mv["daily_vol"], c90["daily_vol"], delta=1e-4)

        for per in ("2022_2024", "2025_2026"):
            m1x = e1[f"virgin6_{per}"]["metrics"]["1x"]
            st1x = e1[f"virgin6_{per}"]["stat_tests"]["1x"]
            self.assertAlmostEqual(
                m1x["M1_NoConf"]["sharpe"] - m1x["RAW"]["sharpe"],
                st1x["M1_NoConf_vs_RAW"]["delta_sharpe"]["obs"],
                delta=0.002,
            )

        # Exp 1 R1 additions: block sensitivity & LOAO concentration audit
        for per in ("2022_2024", "2025_2026"):
            bs = e1[f"virgin6_{per}"]["block_sensitivity_1x"]
            for pair in ("M1_NoConf_vs_RAW_MATCHED_VOL", "M1_NoConf_vs_RAW"):
                for blk in ("block_5", "block_10", "block_20"):
                    self.assertIn(blk, bs[pair])
        loao = e1["blind_2025_2026_loao_1x"]
        self.assertEqual(len(loao), 6)
        self.assertEqual({r["dropped_asset"] for r in loao}, {"EU50", "AUDNZD", "EURCHF", "NZDCAD", "UK100", "CADCHF"})

        # Exp 2 strict Ceteris Paribus N-matching
        e2 = json.loads((PKG_ROOT / "data" / "exp2_oukhouya_replication.json").read_text(encoding="utf-8"))
        for win in ("paper_dev_23_01_25_05", "paper_ho_25_06_25_12", "full_20_07_26_12"):
            for mdl in ("CW_XGB_ISO", "UNW_XGB_PLATT", "BAGGED_RF_CAL"):
                self.assertEqual(
                    e2["results"]["PAPER_PROXY"][win][mdl]["n"],
                    e2["results"]["EXNESS_REAL"][win][mdl]["n"],
                    f"Exp 2 N mismatch for {win} / {mdl}",
                )

        # Exp 4 exact Stage 0 parity (zero dropped weekend rollover trades!)
        s0_ps = json.loads((REPORTS_DIR / "stage0_v18_smc_diagnostic.json").read_text(encoding="utf-8"))["pooled_summary"]
        e4 = json.loads((PKG_ROOT / "data" / "exp4_killzone_volbars_stats.json").read_text(encoding="utf-8"))
        for strat, tid_kz, tid_24 in (
            ("MSS_FVG", "T3_SMC_MSS_FVG_KZ", "T4_SMC_MSS_FVG_24H"),
            ("SWEEP_DISP", "T1_SMC_SWEEP_DISP_KZ", "T2_SMC_SWEEP_DISP_24H"),
        ):
            self.assertAlmostEqual(
                e4["killzone_vs_24h_virgin6"][strat]["total_r_kz"],
                s0_ps[tid_kz]["virgin_6"]["1x"]["total_r"],
                delta=0.02,
            )
            self.assertAlmostEqual(
                e4["killzone_vs_24h_virgin6"][strat]["total_r_24h"],
                s0_ps[tid_24]["virgin_6"]["1x"]["total_r"],
                delta=0.02,
            )
        # Exp 4 R1 additions: Holm-Bonferroni FWER & block sensitivity
        self.assertEqual(len(e4["holm_bonferroni_4test_delta_r"]), 4)
        for k_h, pv_h in e4["holm_bonferroni_4test_delta_r"].items():
            self.assertGreaterEqual(pv_h, 0.0)
            self.assertLessEqual(pv_h, 1.0)
        for lbl in ("MSS_FVG_KZ_vs_24H", "VB_vs_TB_24H"):
            for blk in ("block_5", "block_10", "block_20"):
                self.assertIn(blk, e4["block_sensitivity"][lbl])

        # Exp 5 default center cell matches Stage 0 T3
        e5 = json.loads((PKG_ROOT / "data" / "exp5_smc_sensitivity_grid.json").read_text(encoding="utf-8"))
        center = [c for c in e5["cells"] if c["is_default"]][0]
        self.assertEqual(center["n"], 761)
        self.assertAlmostEqual(center["pf_1x"], 1.072, delta=1e-3)

        # Exp 6 rollover spread honesty (None when zero rollover bars intersect window)
        e6 = json.loads((PKG_ROOT / "data" / "exp6_limitations_cost_audit.json").read_text(encoding="utf-8"))
        for a in e6["assets"]:
            self.assertIn("spread_audit_tf", a)
            if a["n_roll_bars_z3"] == 0:
                self.assertIsNone(a["med_roll_usd"], f"{a['asset']} should have med_roll_usd=None")
                self.assertIsNone(a["p90_roll_usd"], f"{a['asset']} should have p90_roll_usd=None")
            else:
                self.assertIsNotNone(a["med_roll_usd"])

    def test_03_all_9_figures_8_tables_and_appendix(self) -> None:
        for fn in EXPECTED_FIGS:
            png = PKG_ROOT / "figures" / f"{fn}.png"
            pdf = PKG_ROOT / "figures" / f"{fn}.pdf"
            self.assertTrue(png.exists() and png.stat().st_size > 15_000, f"Missing/tiny {png}")
            self.assertTrue(pdf.exists() and pdf.stat().st_size > 5_000, f"Missing/tiny {pdf}")

        for tf in EXPECTED_TABLES:
            tp = PKG_ROOT / "tables" / tf
            self.assertTrue(tp.exists() and tp.stat().st_size > 200, f"Missing {tf}")
            txt = tp.read_text(encoding="utf-8")
            self.assertIn("\\toprule", txt, tf)
            self.assertIn("\\bottomrule", txt, tf)
            self.assertIn("\\label{", txt, tf)
            n_beg = len(re.findall(r"\\begin\{table\*?\}", txt))
            n_end = len(re.findall(r"\\end\{table\*?\}", txt))
            self.assertEqual(n_beg, n_end, f"Unbalanced table env in {tf}")
            for line in txt.splitlines():
                stripped = re.sub(r"\\label\{[^}]*\}", "", line)
                stripped = re.sub(r"\\ref\{[^}]*\}", "", stripped)
                stripped = re.sub(r"\$[^$]*\$", "", stripped)
                self.assertIsNone(re.search(r"(?<!\\)%", stripped), f"Unescaped % in {tf}: {line}")
                self.assertIsNone(re.search(r"(?<!\\)_", stripped), f"Unescaped _ in {tf}: {line}")

        # Verify Table 1C never prints literal p=0.000 (Phipson & Smyth 2010) and Table 4 has Holm column
        t1c = (PKG_ROOT / "tables" / "tab1c_exp1_stat_tests.tex").read_text(encoding="utf-8")
        self.assertNotIn("p=0.000", t1c)
        self.assertIn("$<$0.001", t1c)
        t4 = (PKG_ROOT / "tables" / "tab4_exp4_killzone_volbars_stats.tex").read_text(encoding="utf-8")
        self.assertIn("p_{\\text{Holm}}", t4)

        # Verify Table 6 has M30 (VB) for JPY and '---' (never \$0.00) in Roll Med when zero rollover bars
        e6 = json.loads((PKG_ROOT / "data" / "exp6_limitations_cost_audit.json").read_text(encoding="utf-8"))
        t6 = (PKG_ROOT / "tables" / "tab6_exp6_limitations_cost_audit.tex").read_text(encoding="utf-8")
        self.assertIn("M30 (VB)", t6)
        roll_by_asset = {a["asset"]: a["n_roll_bars_z3"] for a in e6["assets"]}
        for line in t6.splitlines():
            if "&" in line and line.strip().endswith("\\\\") and not line.strip().startswith("Asset"):
                cols = [c.strip() for c in line.strip()[:-2].split("&")]
                if cols[0] in roll_by_asset and roll_by_asset[cols[0]] == 0:
                    self.assertEqual(cols[6], "---", f"{cols[0]} Roll Med should be '---', got {cols[6]}")

        app = PKG_ROOT / "PAPER_DATA_APPENDIX.md"
        self.assertTrue(app.exists() and app.stat().st_size > 2000)

    def test_04_r3_forward_oof_spread_cis_and_trade_csv(self) -> None:
        r3_p = PKG_ROOT / "data" / "r3_reviewer_audits.json"
        csv_p = PKG_ROOT / "data" / "trade_level_holdout6_2020_2026.csv"
        self.assertTrue(r3_p.exists() and csv_p.exists())
        r3 = json.loads(r3_p.read_text(encoding="utf-8"))
        self.assertEqual(r3["original_sha256_seal_verified"], EXPECTED_SHA256)
        self.assertLess(float(r3["peak_ram_mb"]), 1024.0)

        # Verify sealed baseline parity & exact linear == higher invariance across all 3 modes in 2025-2026
        sb = r3["audit_a_forward_oof_and_quantile"]["summary_blind"]
        for mk in ("PURGED_KFOLD", "NESTED_PURGED_KFOLD", "NESTED_FORWARD_EXPANDING"):
            lin = sb[mk]["calibrators"]["ISOTONIC"]["quantile_methods"]["linear"]
            hi = sb[mk]["calibrators"]["ISOTONIC"]["quantile_methods"]["higher"]
            self.assertEqual(lin["1x"], hi["1x"], f"linear vs higher mismatch in {mk}")
            self.assertEqual(lin["verdict"], "NO_GO")
        lin_hs = sb["PURGED_KFOLD"]["calibrators"]["ISOTONIC"]["quantile_methods"]["linear"]
        self.assertEqual(lin_hs["1x"]["n_active"], 126)
        self.assertAlmostEqual(lin_hs["1x"]["pf"], 1.126, delta=1e-3)
        self.assertEqual(lin_hs["n_conf1"], 0)

        # Verify truly nested forward-only expanding OOF verified all 4 inner folds per block & realistic ECE
        nf = sb["NESTED_FORWARD_EXPANDING"]
        self.assertLess(nf["calibrators"]["ISOTONIC"]["ece_pct"], 25.0)
        for blk in nf["blocks"]:
            self.assertEqual(blk["n_inner_folds_verified"], 4)

        # Verify pre-entry signal-bar spread matches locked PF within 0.002
        ab = r3["audit_b_spread_timing"]["regimes_blind_m1_conf90"]
        self.assertAlmostEqual(
            ab["ENTRY_BAR_MED_FLOOR_LOCKED"]["pf"],
            ab["STRICT_PRE_ENTRY_SIG_MED_FLOOR"]["pf"],
            delta=0.002,
        )

        # Verify blind 95% CIs (CITL & Debiased L2 ECE properly cover their own point estimates!)
        ac = r3["audit_c_blind_bootstrap_cis"]
        self.assertLessEqual(ac["citl_pct"]["ci95"][0], ac["citl_pct"]["obs"])
        self.assertGreaterEqual(ac["citl_pct"]["ci95"][1], ac["citl_pct"]["obs"])
        self.assertLessEqual(ac["ece_l2_debiased_pct"]["ci95"][0], ac["ece_l2_debiased_pct"]["obs"])
        self.assertGreaterEqual(ac["ece_l2_debiased_pct"]["ci95"][1], ac["ece_l2_debiased_pct"]["obs"])
        self.assertLess(ac["ece_pct"]["obs"], 10.0)
        self.assertLess(ac["ece_pct"]["upper95_onesided"], 25.0)
        self.assertEqual(len(r3["audit_d_fold_pbe_reconciliation"]), 4)
        self.assertEqual(len(r3["audit_e_contract_specs_16"]), 16)

        csv_meta = r3["trade_level_csv_summary"]
        self.assertEqual(csv_meta["total_rows"], 1049)
        self.assertEqual(csv_meta["blind_rows"], 288)
        self.assertEqual(csv_meta["blind_active"], 126)
        self.assertEqual(hashlib.sha256(csv_p.read_bytes()).hexdigest().lower(), csv_meta["sha256"])


if __name__ == "__main__":
    unittest.main()
