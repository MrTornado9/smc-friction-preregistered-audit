"""
One-Command Master Reproducibility Runner for the Causal Multi-Asset Audit Paper Package.

Usage:
    # Fast mode: regenerate all 9 booktabs LaTeX tables, 9 vector PDF/PNG figures,
    # Overleaf ZIP bundle, and run the complete unit-test verification suite from cached JSON/CSVs:
    python paper_package/scripts/reproduce_all.py

    # Full mode (requires local Exness raw Parquet vaults): re-run all Experiments 1-6 and
    # R3 sensitivity audits from scratch before regenerating tables, figures, and tests:
    python paper_package/scripts/reproduce_all.py --full
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

LAB_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = LAB_ROOT / "paper_package"
EXPECTED_SHA256 = "22869ae3bea4c8ad115fa3013ce62439179eb36c4c5da2e306d8f00c27a2b0a3"


def _verify_seal() -> None:
    sp = LAB_ROOT / "reports" / "v18_stage3b_preregistration_sealed.json"
    hp = LAB_ROOT / "reports" / "v18_stage3b_preregistration.sha256"
    actual = hashlib.sha256(sp.read_bytes()).hexdigest().lower()
    stored = hp.read_text(encoding="utf-8").strip().split()[0].lower()
    if actual != EXPECTED_SHA256 or stored != EXPECTED_SHA256:
        raise RuntimeError(f"SHA-256 seal verification failed: actual={actual} stored={stored}")
    print(f"[OK] Verified local SHA-256 contract intact: {actual}", flush=True)


def _run_step(label: str, cmd: list[str]) -> None:
    print(f"\n=== STEP: {label} ===", flush=True)
    proc = subprocess.run(cmd, cwd=str(LAB_ROOT), check=False)
    if proc.returncode != 0:
        raise SystemExit(f"Step failed ({proc.returncode}): {label}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce all tables, figures, Overleaf bundle, and tests.")
    parser.add_argument("--full", action="store_true", help="Re-run heavy experiments from local Parquet vaults first.")
    args = parser.parse_args()

    _verify_seal()
    py = sys.executable

    if args.full:
        _run_step("Experiments 1-6 (Ablations & Replication)", [py, "-u", str(PKG_ROOT / "scripts" / "run_paper_ablations.py")])
        _run_step("Revision R3 Reviewer Sensitivity Audits & Trade CSV", [py, "-u", str(PKG_ROOT / "scripts" / "run_r3_reviewer_audits.py")])

    _run_step("Export 9 Booktabs LaTeX Tables & Appendix", [py, "-u", str(PKG_ROOT / "scripts" / "export_latex_tables.py")])
    _run_step("Generate 9 Vector PDF + 300 DPI PNG Figures", [py, "-u", str(PKG_ROOT / "scripts" / "generate_paper_figures.py")])
    _run_step("Assemble & Audit Overleaf Bundle", [py, "-u", str(PKG_ROOT / "manuscript" / "build_and_audit_overleaf.py")])

    # On a clean repository clone (no raw Parquet vaults), run the self-contained paper_package
    # regression & integrity suite; when full local vaults exist, run the entire 23-test suite!
    has_raw_vaults = (LAB_ROOT / "vault_dev" / "altdata" / "cboe_vol_daily.parquet").exists()
    if has_raw_vaults:
        _run_step("Run Full 23-Test Workspace Verification Suite", [py, "-m", "unittest", "discover", "-s", "tests", "-v"])
    else:
        _run_step("Run Clean-Clone Paper Package Verification Suite", [py, "-m", "unittest", "discover", "-s", "tests", "-p", "test_v18_paper_package.py", "-v"])
    _verify_seal()
    print("\n=== ALL REPRODUCIBILITY STEPS PASSED ===", flush=True)


if __name__ == "__main__":
    main()
