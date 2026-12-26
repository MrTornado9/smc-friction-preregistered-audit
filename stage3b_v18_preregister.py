"""
Aurion v18 AltData + SMC/ICT AI Lab — Stage 3B Step 1:
Cryptographic SHA-256 Pre-Registration Seal.

STRICT GOVERNANCE:
- MUST execute BEFORE reading ANY file inside vault_zone3_locked/.
- Contains ZERO references to sealed Zone 3 market data vaults.
- Reads reports/v18_stage3b_preregistration_draft.json and locks:
  * P_VIRGIN6_M1_CONF + EW (primary STRICTLY_VIRGIN GO/NO_GO candidate)
  * P_BENCH_JPY_M2_CONF + DENOISED_HRP (secondary EXPOSED_BENCHMARK control)
  * Mandatory 4-block Rolling 6-Month Causal Refit schedule (2025-H1..2026-H2, embargo=5 BDays)
  * Both Conservative (exact Stage 3A) and Normalized CPPI_100 (1.0% / 0.5% / 0.0%) Digital Twin specs
  * Locked objective GO/NO_GO gates (evaluated strictly on P_VIRGIN6_M1_CONF + EW)
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any

from stage3a_v18_cvar_lp_twin import (
    DAILY_DD_LIMIT_PCT,
    FINISH_LINE_CAP_MULT,
    FUNDED_EV_HORIZON_DAYS,
    HARD_DAILY_DD_PCT,
    MAX_LOSSES_PER_ASSET_DAY,
    MAX_MARGIN_PCT,
    MAX_TOTAL_CUSHION_MULT,
    MAX_TOTAL_OPEN_RISK_PCT,
    MC_BLOCK_SIZE,
    MC_PATHS,
    PAYOUT_CYCLE_DAYS,
    PROFIT_SPLIT,
    PROP_ACCOUNTS,
    RETAINED_BUFFER_PCT,
    SOFT_DAILY_DD_PCT,
    STATIC_DD_LIMIT_PCT,
    STATIC_GUARD_PCT,
)
from v18_config import REPORTS_DIR, ensure_v18_dirs


DRAFT_PATH = REPORTS_DIR / "v18_stage3b_preregistration_draft.json"
SEALED_PATH = REPORTS_DIR / "v18_stage3b_preregistration_sealed.json"
SHA256_PATH = REPORTS_DIR / "v18_stage3b_preregistration.sha256"


def build_sealed_contract(draft: dict[str, Any]) -> dict[str, Any]:
    now_utc = datetime.now(timezone.utc).isoformat()
    accounts_spec = [
        {
            "account_id": a.account_id,
            "start_balance": a.start_balance,
            "p1_target": a.p1_target,
            "p2_target": a.p2_target,
            "static_floor": a.static_floor,
            "floor_guard": a.floor_guard,
            "retained_buffer": a.retained_buffer,
            "min_trading_days": a.min_trading_days,
            "leverage": a.leverage,
            "clock": a.clock,
            "fee_usd": a.fee_usd,
            "default_regime": a.default_regime,
        }
        for a in PROP_ACCOUNTS
    ]

    p_prim = dict(draft["primary_strictly_virgin"])
    p_prim.update({
        "model_hyperparams": {
            "estimator": "RandomForestClassifier",
            "n_estimators": 200,
            "max_depth": 3,
            "min_weight_fraction_leaf": 0.05,
            "max_features": "sqrt",
            "max_samples": "avgU_clipped_0.25_0.999",
            "class_weight": None,
            "n_jobs": 1,
            "random_state": 42,
        },
        "calibrator_spec": {
            "method": "ISOTONIC",
            "inner_cv": "PurgedKFold(n_splits=4, embargo_bdays=5)",
            "out_of_bounds": "clip",
        },
        "conformal_alpha": 0.10,
        "conformal_sizing_rule": {
            "confident_pos_set_1": 1.0,
            "uncertain_set_01": 0.5,
            "confident_neg_set_0": 0.0,
        },
        "frozen_weights": {a: round(1.0 / len(p_prim["assets"]), 10) for a in p_prim["assets"]},
    })

    p_sec = dict(draft["secondary_exposed_benchmark"])
    p_sec.update({
        "model_hyperparams": {
            "estimator": "BaggingClassifier(LogisticRegression)",
            "n_estimators": 20,
            "penalty": "elasticnet",
            "solver": "saga",
            "l1_ratio": 0.5,
            "C": 0.25,
            "tol": 1e-3,
            "max_iter": 2000,
            "max_samples": "avgU_clipped_0.25_0.999",
            "n_jobs": 1,
            "random_state": 42,
        },
        "calibrator_spec": {
            "method": "PLATT",
            "inner_cv": "PurgedKFold(n_splits=4, embargo_bdays=5)",
            "C": 10.0,
        },
        "conformal_alpha": 0.10,
        "conformal_sizing_rule": {
            "confident_pos_set_1": 1.0,
            "uncertain_set_01": 0.5,
            "confident_neg_set_0": 0.0,
        },
        "allocator_schedule": "Causal expanding semi-annual DENOISED_HRP using strictly < block_start closed daily NY_1700 MtM history",
    })

    return {
        "status": "SEALED_FOR_ONE_SHOT_BLIND_ZONE3",
        "sealed_utc": now_utc,
        "draft_created_utc": draft.get("created_utc"),
        "authorization_note": "User explicitly authorized Stage 3B SHA-256 pre-registration seal and one-shot blind Zone 3 (2025-2026) holdout.",
        "zone3_window": list(draft["zone3_window"]),
        "rolling_6m_causal_refit_schedule": [
            {
                **blk,
                "embargo_bdays": 5,
                "refit_components": [
                    "SimpleImputer(strategy='median')",
                    "StandardScaler",
                    "Causal_3State_Gaussian_HMM (bar_times < test_start - 7 days)",
                    "Locked_Model_Estimator (sample_weight = uniqueness * time_decay(c=0.50))",
                    "Inner_PurgedKFold(4)_OOF_Locked_Calibrator",
                    "Causal_p_be",
                    "Split_Conformal_q_hat (alpha=0.10)",
                ],
                "train_rule": "strictly closed trades with t1 < test_start - 5 BDays",
            }
            for blk in draft["rolling_6m_causal_refit_schedule"]
        ],
        "pre_unseal_override_log": draft["pre_unseal_override_log"],
        "primary_strictly_virgin": p_prim,
        "secondary_exposed_benchmark": p_sec,
        "cost_regimes": ["1x", "2x", "swap", "recorded"],
        "recorded_spread_policy": "raw_sp if raw_sp > 0.0 else floor_px; plus comm_rt_usd_1lot ($7/L FX, $0 indices). Log % non-zero spread bars transparently.",
        "digital_twin_spec": {
            "cppi_primary": {"engine_id": "CPPI_100", "cap_pct": 0.0100, "k": 0.15},
            "retained_buffer_pct": RETAINED_BUFFER_PCT,
            "profit_split": PROFIT_SPLIT,
            "payout_cycle_days": PAYOUT_CYCLE_DAYS,
            "mc_paths": MC_PATHS,
            "mc_block_size": MC_BLOCK_SIZE,
            "funded_ev_horizon_days": FUNDED_EV_HORIZON_DAYS,
            "shield_9_layer": {
                "daily_dd_limit_pct": DAILY_DD_LIMIT_PCT,
                "soft_daily_dd_pct": SOFT_DAILY_DD_PCT,
                "hard_daily_dd_pct": HARD_DAILY_DD_PCT,
                "static_dd_limit_pct": STATIC_DD_LIMIT_PCT,
                "static_guard_pct": STATIC_GUARD_PCT,
                "max_total_open_risk_pct": MAX_TOTAL_OPEN_RISK_PCT,
                "max_total_cushion_mult": MAX_TOTAL_CUSHION_MULT,
                "max_margin_pct": MAX_MARGIN_PCT,
                "max_losses_per_asset_day": MAX_LOSSES_PER_ASSET_DAY,
                "finish_line_cap_mult": FINISH_LINE_CAP_MULT,
            },
            "accounts": accounts_spec,
            "dual_sizing_modes": {
                "CONSERVATIVE_S3A": "Exact Stage 3A sizing: targ_risk * sz_base * conformal_mult (~0.15%-0.25% per trade).",
                "NORMALIZED_CPPI_100": "Normalized CPPI_100 sizing: targ_risk * norm_mult where norm_mult = 1.0 for {1} (if sz_base>0), 0.50 for {0,1} (if sz_base>0), 0.0 for {0} or sz_base==0 (no double-cap).",
            },
        },
        "go_no_go_gates_primary_virgin_only": {
            "GATE_1_ALPHA": {
                "min_pf_1x": 1.15,
                "min_pf_recorded": 1.15,
                "min_pf_swap": 1.05,
                "require_total_r_1x_gt_0": True,
                "require_total_r_recorded_gt_0": True,
            },
            "GATE_2_SHARPE": {
                "min_sharpe_1x": 0.70,
                "min_sharpe_recorded": 0.70,
            },
            "GATE_3_PROP_SURVIVAL": {
                "max_breach_pct": 0.0,
                "required_clocks": ["PRAGUE_0000", "NY_1700"],
                "required_accounts": ["FTMO_SWING_10K", "PROP_SWAPFREE_10K", "PROP_SWAPFREE_5K"],
                "required_cost_regimes": ["1x", "2x", "swap", "recorded"],
                "required_sizing_modes": ["CONSERVATIVE_S3A", "NORMALIZED_CPPI_100"],
            },
        },
    }


def main() -> None:
    ensure_v18_dirs()
    if not DRAFT_PATH.exists():
        raise FileNotFoundError(f"Draft pre-registration not found: {DRAFT_PATH}")
    if SEALED_PATH.exists() or SHA256_PATH.exists():
        raise RuntimeError(
            "Immutable pre-registration seal already exists! Refusing to overwrite sealed contract."
        )
    draft = json.loads(DRAFT_PATH.read_text(encoding="utf-8"))
    sealed = build_sealed_contract(draft)
    payload_bytes = (json.dumps(sealed, indent=2) + "\n").encode("utf-8")
    SEALED_PATH.write_bytes(payload_bytes)
    digest = hashlib.sha256(payload_bytes).hexdigest()
    SHA256_PATH.write_text(f"{digest}  {SEALED_PATH.name}\n", encoding="utf-8")

    print("=== AURION v18 STAGE 3B PRE-REGISTRATION SEALED ===", flush=True)
    print(f"Sealed JSON : {SEALED_PATH}", flush=True)
    print(f"SHA-256 File: {SHA256_PATH}", flush=True)
    print(f"SHA-256     : {digest}", flush=True)
    print(f"Status      : {sealed['status']}", flush=True)
    print(f"Primary     : {sealed['primary_strictly_virgin']['portfolio_id']} + {sealed['primary_strictly_virgin']['allocator']}", flush=True)
    print(f"Secondary   : {sealed['secondary_exposed_benchmark']['portfolio_id']} + {sealed['secondary_exposed_benchmark']['allocator']}", flush=True)
    print(f"Refit Blocks: {[b['block'] for b in sealed['rolling_6m_causal_refit_schedule']]}", flush=True)


if __name__ == "__main__":
    main()
