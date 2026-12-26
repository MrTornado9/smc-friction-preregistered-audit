"""
Causal Multi-Asset Audit Framework — Revision R3 Reviewer #2 Sensitivity Audits & Trade-Level Export.

STRICT INTEGRITY:
- Strictly read-only against ALL core stage scripts, reports/, vault_dev/, vault_zone3_locked/,
  and external workspaces. Verifies SHA-256 seal before and after execution.
- Zero .bfill(), zero method="bfill", zero class_weight="balanced", zero hardcoded secrets,
  n_jobs=1, Peak RAM < 1,024 MB.
- Every output is tagged explicitly as [POST-HOC SENSITIVITY / DIAGNOSTIC] or
  [SEALED REPRODUCIBILITY EXPORT]; NEVER alters the official NO-GO verdict.

Outputs written strictly inside paper_package/data/:
1. r3_reviewer_audits.json:
   - Audit A: Strictly Forward-Only Expanding-Window OOF sensitivity (2022-2024 & 2025-2026)
              + exact conformal quantile method sensitivity ("linear" vs "higher").
   - Audit B: Spread timing sensitivity (entry-bar median vs strictly pre-entry signal-bar median
              and P90 spreads) on Holdout-6.
   - Audit C: 95% moving block-bootstrap & Wilson CIs for blind 2025-2026 Brier, BSS, ECE, PF,
              Win Rate, Sharpe, and Total R.
   - Audit D: Per-fold average win (W_bar), average loss (L_bar), exit-reason mix (TP/SL/TIME),
              and exact p_be reconciliation across all 4 blind refit blocks.
   - Audit E: Complete audited contract/friction specification table across all 16 instruments.
2. trade_level_holdout6_2020_2026.csv:
   - Full trade-by-trade replication record (1,049 Holdout-6 events across 2020-2026) with
     verified exact parity against frozen Stage 3B (288 blind signals, 126 active, +3.08R, PF 1.126).
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.preprocessing import StandardScaler

LAB_ROOT = Path(r"C:\Users\hp\Desktop\Aurion_v18_AltData_SMC_AI")
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from stage0_v18_smc_engine import SMCConfig, extract_smc_primitives
from stage2_v18_features import (
    BASE_FEATURE_COLS,
    DEV_START,
    MAX_HOLD_BARS,
    _compute_bos_choch_age,
    _overnight_nights,
    build_hmm_obs_series,
    compute_amihud_zscore,
    compute_atr_ratio,
    compute_becker_parkinson_vol,
    compute_corwin_schultz_spread,
    compute_entropies_at_indices,
    compute_real_vpin,
    compute_rolling_sadf,
    compute_spread_ratio,
)
from stage2_v18_meta_conformal_cpcv import (
    CONFORMAL_ALPHA,
    EMBARGO_BDAYS,
    RANDOM_SEED,
    ROLLING_6M_BLOCKS,
    PurgedKFold,
    _build_fold_local_dynamic_df,
    _build_model,
    _ece,
    _max_dd,
    _pf,
    apply_conformal_sizing,
    compute_average_uniqueness,
    compute_causal_p_be,
    compute_time_decay_weights,
    map_prob_to_bet_size,
)
from stage3b_v18_blind_zone3 import (
    build_dual_clock_mtm_matrix,
    load_full_altdata_macro_cache,
    load_full_asset_bars,
    merge_full_altdata_macro,
)
from v18_config import (
    REPORTS_DIR,
    V18_UNIVERSE,
    ZONE3_LOCK_UTC,
    get_ny_trading_day,
    get_prague_trading_day,
    get_rss_mb,
    load_asset_specs,
)

warnings.filterwarnings("ignore", category=UserWarning)

PKG_ROOT = LAB_ROOT / "paper_package"
DATA_DIR = PKG_ROOT / "data"
EXPECTED_SHA256 = "22869ae3bea4c8ad115fa3013ce62439179eb36c4c5da2e306d8f00c27a2b0a3"
HOLDOUT6_ASSETS = ("UK100", "EU50", "AUDNZD", "EURCHF", "NZDCAD", "CADCHF")
BLIND_BLOCKS = (
    ("2025-H1", pd.Timestamp("2025-01-01"), pd.Timestamp("2025-07-01")),
    ("2025-H2", pd.Timestamp("2025-07-01"), pd.Timestamp("2026-01-01")),
    ("2026-H1", pd.Timestamp("2026-01-01"), pd.Timestamp("2026-07-01")),
    ("2026-H2", pd.Timestamp("2026-07-01"), pd.Timestamp("2027-01-01")),
)
BOOT_B = 5000
BOOT_BLK = 5


def _check_seal_intact() -> str:
    sp = REPORTS_DIR / "v18_stage3b_preregistration_sealed.json"
    hp = REPORTS_DIR / "v18_stage3b_preregistration.sha256"
    actual = hashlib.sha256(sp.read_bytes()).hexdigest().lower()
    stored = hp.read_text(encoding="utf-8").strip().split()[0].lower()
    if actual != EXPECTED_SHA256 or stored != EXPECTED_SHA256:
        raise RuntimeError(f"SEAL TAMPER DETECTED: actual={actual} stored={stored}")
    return actual


def _conformal_sets_with_method(
    p_cal_oof: np.ndarray,
    y_cal: np.ndarray,
    p_test: np.ndarray,
    alpha: float = CONFORMAL_ALPHA,
    q_method: str = "linear",
) -> tuple[np.ndarray, np.ndarray, float]:
    p_c = np.clip(np.asarray(p_cal_oof, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y_c = np.asarray(y_cal, dtype=int)
    p_t = np.clip(np.asarray(p_test, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    n_c = len(y_c)
    if n_c < 10:
        return np.ones(len(p_t), dtype=bool), np.ones(len(p_t), dtype=bool), 1.0
    scores = np.where(y_c == 1, 1.0 - p_c, p_c)
    level = min(1.0, math.ceil((n_c + 1) * (1.0 - alpha)) / float(n_c))
    q_hat = float(np.quantile(scores, level, method=q_method))
    in_1 = (1.0 - p_t) <= q_hat
    in_0 = p_t <= q_hat
    empty = (~in_0) & (~in_1)
    in_0[empty] = True
    in_1[empty] = True
    return in_0, in_1, q_hat


def _build_holdout6_full_panel_and_trade_details(
    specs: dict[str, dict[str, Any]],
    macro_cache: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], dict[tuple[str, int], dict[str, Any]]]:
    """
    Build exact Holdout-6 H4 MSS/FVG KZ event panel (2020-2026) with full trade prices,
    exit reasons, pre-entry signal-bar spreads, P90 spreads, and NY-1700 daily MtM maps.
    """
    ev_parts: list[pd.DataFrame] = []
    contexts: dict[str, dict[str, Any]] = {}
    mtm_lookup: dict[tuple[str, int], dict[str, Any]] = {}

    for can in HOLDOUT6_ASSETS:
        spec = specs[can]
        raw, _ = load_full_asset_bars(can, "H4")
        feat = extract_smc_primitives(raw, SMCConfig(), enforce_dev_lock=False)
        feat["ny_sess"] = get_ny_trading_day(feat["time"])
        feat["prg_sess"] = get_prague_trading_day(feat["time"])
        n = len(feat)

        # Compute only features needed for locked_top8_features (sadf/entropies unused by locked Top-8)
        sp_rat_s = compute_spread_ratio(feat["spread_median"], window=20).to_numpy(dtype=np.float64)
        bos_age_s = _compute_bos_choch_age(feat["ms_break_eligible"].to_numpy(dtype=np.int8))
        nan_arr = np.full(n, np.nan, dtype=np.float64)
        vpin_s = amihud_s = cs_s = bp_s = atr_r_s = sadf_s = nan_arr

        o = feat["open"].to_numpy(dtype=np.float64)
        h = feat["high"].to_numpy(dtype=np.float64)
        l = feat["low"].to_numpy(dtype=np.float64)
        c = feat["close"].to_numpy(dtype=np.float64)
        atr = feat["atr14"].to_numpy(dtype=np.float64)
        sp_med = feat["spread_median"].to_numpy(dtype=np.float64)
        sp_p90 = feat["spread_p90"].to_numpy(dtype=np.float64) if "spread_p90" in feat.columns else sp_med.copy()
        times = pd.to_datetime(feat["time"])
        ny_arr = feat["ny_sess"].to_numpy()
        prg_arr = feat["prg_sess"].to_numpy()

        in_kz = feat["in_killzone"].to_numpy(dtype=np.int8)
        kz_ldn = feat["kz_london_open"].to_numpy(dtype=np.int8)
        kz_ny = feat["kz_ny_am"].to_numpy(dtype=np.int8)
        kz_ov = feat["kz_overlap"].to_numpy(dtype=np.int8)
        is_roll = feat["is_ny_rollover_blackout"].to_numpy(dtype=np.int8)
        disp_rat = feat["disp_ratio"].to_numpy(dtype=np.float64)
        ms_dir = feat["ms_dir"].to_numpy(dtype=np.int8)
        fvg_ret_b = feat["fvg_bull_retest"].to_numpy(dtype=np.int8)
        fvg_ret_s = feat["fvg_bear_retest"].to_numpy(dtype=np.int8)
        fvg_lo_b = feat["fvg_bull_retest_lo"].to_numpy(dtype=np.float64)
        fvg_hi_s = feat["fvg_bear_retest_hi"].to_numpy(dtype=np.float64)
        f_fvg_b = feat["f_fvg_bull"].to_numpy(dtype=np.float64)
        f_fvg_s = feat["f_fvg_bear"].to_numpy(dtype=np.float64)
        f_ob_b = feat["f_ob_bull"].to_numpy(dtype=np.float64)
        f_ob_s = feat["f_ob_bear"].to_numpy(dtype=np.float64)
        ote_b = feat["ote_bull"].to_numpy(dtype=np.int8)
        ote_s = feat["ote_bear"].to_numpy(dtype=np.int8)

        floor_px = float(spec["floor_sp_px"])
        usd_per_px = float(spec["usd_per_1px_1lot"])
        comm_rt = float(spec["comm_rt_usd_1lot"])
        point = float(spec["point"])
        swap_l_pts = float(spec["swap_long_pts"])
        swap_s_pts = float(spec["swap_short_pts"])
        swap_3x_wd = int(spec["swap_3x_weekday"])
        tp_rr = 2.5

        rows: list[dict[str, Any]] = []
        i = 0
        while i < n - 2:
            ts_sig = times.iloc[i]
            if ts_sig < DEV_START:
                i += 1
                continue
            if is_roll[i] == 1 or is_roll[i + 1] == 1:
                i += 1
                continue
            if in_kz[i] != 1:
                i += 1
                continue
            at = atr[i]
            if not math.isfinite(at) or at <= 0.0:
                i += 1
                continue

            side = 0
            sl_anchor = np.nan
            swp_depth = 0.0
            if ms_dir[i] == 1 and fvg_ret_b[i] == 1 and math.isfinite(fvg_lo_b[i]):
                side = 1
                sl_anchor = fvg_lo_b[i] - 0.25 * at
                swp_depth = max(0.0, (c[i] - fvg_lo_b[i]) / at)
            elif ms_dir[i] == -1 and fvg_ret_s[i] == 1 and math.isfinite(fvg_hi_s[i]):
                side = -1
                sl_anchor = fvg_hi_s[i] + 0.25 * at
                swp_depth = max(0.0, (fvg_hi_s[i] - c[i]) / at)
            if side == 0 or not math.isfinite(sl_anchor):
                i += 1
                continue

            entry_idx = i + 1
            entry_px = o[entry_idx]
            risk_px = (entry_px - sl_anchor) if side == 1 else (sl_anchor - entry_px)
            if not math.isfinite(risk_px) or risk_px < 0.20 * at or risk_px > 6.0 * at:
                i += 1
                continue

            sl_px = sl_anchor
            tp_px = (entry_px + tp_rr * risk_px) if side == 1 else (entry_px - tp_rr * risk_px)
            exit_idx = min(entry_idx + MAX_HOLD_BARS, n - 1)
            exit_px = c[exit_idx]
            exit_reason = "TIME"
            for j in range(entry_idx, min(entry_idx + MAX_HOLD_BARS, n)):
                if side == 1:
                    if l[j] <= sl_px:
                        exit_idx, exit_px, exit_reason = j, sl_px, "SL"
                        break
                    if h[j] >= tp_px:
                        exit_idx, exit_px, exit_reason = j, tp_px, "TP"
                        break
                else:
                    if h[j] >= sl_px:
                        exit_idx, exit_px, exit_reason = j, sl_px, "SL"
                        break
                    if l[j] <= tp_px:
                        exit_idx, exit_px, exit_reason = j, tp_px, "TP"
                        break

            gross_r = ((exit_px - entry_px) * side) / risk_px
            raw_sp_ent = float(sp_med[entry_idx]) if math.isfinite(sp_med[entry_idx]) else 0.0
            raw_sp_sig = float(sp_med[i]) if math.isfinite(sp_med[i]) else 0.0
            raw_sp_ent_p90 = float(sp_p90[entry_idx]) if math.isfinite(sp_p90[entry_idx]) else raw_sp_ent
            raw_sp_sig_p90 = float(sp_p90[i]) if math.isfinite(sp_p90[i]) else raw_sp_sig

            eff_sp_px = max(raw_sp_ent, floor_px)
            rec_sp_px = raw_sp_ent if raw_sp_ent > 0.0 else floor_px
            sig_med_sp_px = max(raw_sp_sig, floor_px)
            ent_p90_sp_px = max(raw_sp_ent_p90, floor_px)
            sig_p90_sp_px = max(raw_sp_sig_p90, floor_px)

            risk_usd_1lot = max(risk_px * usd_per_px, 1e-9)
            cost_1x_r = (eff_sp_px * usd_per_px + comm_rt) / risk_usd_1lot
            cost_2x_r = 2.0 * cost_1x_r
            cost_rec_r = (rec_sp_px * usd_per_px + comm_rt) / risk_usd_1lot
            cost_sig_med_r = (sig_med_sp_px * usd_per_px + comm_rt) / risk_usd_1lot
            cost_ent_p90_r = (ent_p90_sp_px * usd_per_px + comm_rt) / risk_usd_1lot
            cost_sig_p90_r = (sig_p90_sp_px * usd_per_px + comm_rt) / risk_usd_1lot

            nights = _overnight_nights(times.iloc[entry_idx], times.iloc[exit_idx], swap_3x_wd)
            sw_pts = swap_l_pts if side == 1 else swap_s_pts
            swap_r = (max(0.0, -sw_pts) * point * usd_per_px * nights) / risk_usd_1lot

            net_r_1x = float(gross_r - cost_1x_r)
            net_r_2x = float(gross_r - cost_2x_r)
            net_r_swap = float(gross_r - cost_1x_r - swap_r)
            net_r_rec = float(gross_r - cost_rec_r)
            net_r_sig_med = float(gross_r - cost_sig_med_r)
            net_r_ent_p90 = float(gross_r - cost_ent_p90_r)
            net_r_sig_p90 = float(gross_r - cost_sig_p90_r)

            kz_id = 3 if kz_ov[i] == 1 else (2 if kz_ny[i] == 1 else (1 if kz_ldn[i] == 1 else 0))
            t0_ts, t1_ts = times.iloc[entry_idx], times.iloc[exit_idx]

            # Build NY_1700 daily MtM sequence for all trades >= 2022-01-01
            if t0_ts >= pd.Timestamp("2022-01-01"):
                slc = ny_arr[entry_idx : exit_idx + 1]
                uniq_s = pd.unique(slc)
                n_s = len(uniq_s)
                eod_g: list[float] = []
                for s_i, s_val in enumerate(uniq_s):
                    pos = np.where(slc == s_val)[0] + entry_idx
                    if s_i == n_s - 1:
                        eod_g.append(gross_r)
                    else:
                        last_j = int(pos[-1])
                        eod_g.append(float(side * (c[last_j] - entry_px) / risk_px))
                reg_map: dict[str, list[tuple[pd.Timestamp, float, float]]] = {}
                for reg, c_r, sw_t, targ in (
                    ("1x", cost_1x_r, 0.0, net_r_1x),
                    ("2x", cost_2x_r, 0.0, net_r_2x),
                    ("swap", cost_1x_r, swap_r, net_r_swap),
                    ("recorded", cost_rec_r, 0.0, net_r_rec),
                    ("sig_med", cost_sig_med_r, 0.0, net_r_sig_med),
                    ("ent_p90", cost_ent_p90_r, 0.0, net_r_ent_p90),
                    ("sig_p90", cost_sig_p90_r, 0.0, net_r_sig_p90),
                ):
                    seq: list[tuple[pd.Timestamp, float, float]] = []
                    for s_i, s_val in enumerate(uniq_s):
                        sd = pd.Timestamp(s_val)
                        if s_i == n_s - 1:
                            c_eod = targ
                        else:
                            sw_f = sw_t * (float(s_i) / max(n_s - 1, 1))
                            c_eod = eod_g[s_i] - c_r - sw_f
                        seq.append((sd, float(c_eod), float(c_eod)))
                    reg_map[reg] = seq
                mtm_lookup[(can, int(i))] = {"mtm": {"NY_1700": reg_map}}

            rows.append({
                "canonical": can,
                "sig_bar_idx": int(i),
                "signal_time_utc": ts_sig,
                "t0": t0_ts,
                "t1": t1_ts,
                "direction": int(side),
                "entry_px": float(entry_px),
                "sl_px": float(sl_px),
                "tp_px": float(tp_px),
                "exit_px": float(exit_px),
                "exit_reason": exit_reason,
                "risk_px": float(risk_px),
                "gross_r": float(gross_r),
                "sp_entry_med_px": float(raw_sp_ent),
                "sp_sig_med_px": float(raw_sp_sig),
                "sp_entry_p90_px": float(raw_sp_ent_p90),
                "sp_sig_p90_px": float(raw_sp_sig_p90),
                "cost_1x_r": float(cost_1x_r),
                "cost_rec_r": float(cost_rec_r),
                "cost_sig_med_r": float(cost_sig_med_r),
                "cost_ent_p90_r": float(cost_ent_p90_r),
                "cost_sig_p90_r": float(cost_sig_p90_r),
                "swap_r": float(swap_r),
                "net_r_1x": net_r_1x,
                "net_r_2x": net_r_2x,
                "net_r_swap": net_r_swap,
                "net_r_recorded": net_r_rec,
                "net_r_sig_med": net_r_sig_med,
                "net_r_ent_p90": net_r_ent_p90,
                "net_r_sig_p90": net_r_sig_p90,
                "y_meta": int(net_r_1x > 0.0),
                "fvg_freshness_score": float(f_fvg_b[i] if side == 1 else f_fvg_s[i]),
                "ob_freshness_score": float(f_ob_b[i] if side == 1 else f_ob_s[i]),
                "in_ote_62_79": float(ote_b[i] if side == 1 else ote_s[i]),
                "displacement_ratio": float(disp_rat[i]) if math.isfinite(disp_rat[i]) else np.nan,
                "sweep_depth_atr": float(swp_depth),
                "bos_choch_age": float(bos_age_s[i]) if math.isfinite(bos_age_s[i]) else np.nan,
                "killzone_id": float(kz_id),
                "sadf": float(sadf_s[i]) if math.isfinite(sadf_s[i]) else np.nan,
                "vpin": float(vpin_s[i]) if math.isfinite(vpin_s[i]) else np.nan,
                "spread_ratio": float(sp_rat_s[i]) if math.isfinite(sp_rat_s[i]) else np.nan,
                "cs_spread": float(cs_s[i]) if math.isfinite(cs_s[i]) else np.nan,
                "bp_vol": float(bp_s[i]) if math.isfinite(bp_s[i]) else np.nan,
                "amihud_z60": float(amihud_s[i]) if math.isfinite(amihud_s[i]) else np.nan,
                "atr_ratio_5_20": float(atr_r_s[i]) if math.isfinite(atr_r_s[i]) else np.nan,
            })
            i = exit_idx + 1

        ev_df = pd.DataFrame(rows)
        if len(ev_df) > 0:
            ev_df["shannon_entropy"] = np.nan
            ev_df["lz76_entropy"] = np.nan
            ev_df = merge_full_altdata_macro(ev_df, can, macro_cache)
            ev_parts.append(ev_df)
        contexts[can] = {
            "bar_times": times.to_numpy(),
            "log_close": pd.Series(np.log(np.maximum(c, 1e-12))),
            "hmm_obs": build_hmm_obs_series(feat, vol_window=20),
        }
        del raw, feat
        gc.collect()

    panel = pd.concat(ev_parts, ignore_index=True).sort_values(["t0", "canonical"]).reset_index(drop=True)
    return panel, contexts, mtm_lookup


def _forward_expanding_oof_splits(t0: pd.Series, t1: pd.Series, n_blocks: int = 5, embargo_bdays: int = EMBARGO_BDAYS) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Strictly forward-only expanding-window purged splits:
    Partition chronologically sorted training events into n_blocks sequential blocks.
    For each validation block k = 1 .. n_blocks-1, train strictly on past events whose
    exit time t1 < min(t0[val_k]) - embargo_bdays (ZERO future training events!).
    """
    t0_s = pd.to_datetime(t0).reset_index(drop=True)
    t1_s = pd.to_datetime(t1).reset_index(drop=True)
    n = len(t0_s)
    idx_all = np.arange(n)
    blocks = np.array_split(idx_all, n_blocks)
    emb = pd.offsets.BDay(embargo_bdays)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(1, n_blocks):
        va = blocks[k]
        if len(va) == 0:
            continue
        cutoff = t0_s.iloc[va].min() - emb
        tr = idx_all[(t1_s < cutoff).to_numpy()]
        if len(tr) >= 30:
            splits.append((tr, va))
    return splits


def _fit_block_oof_mode(
    ev_tr: pd.DataFrame,
    ev_te: pd.DataFrame,
    cols: list[str],
    contexts: dict[str, dict[str, Any]],
    oof_mode: str,
) -> dict[str, Any]:
    """
    Fit M1 Bagged RF + OOF calibration (Platt & Isotonic) + conformal quantiles under either:
      - 'PURGED_KFOLD': exact sealed Stage 3B inner 4-fold PurgedKFold
      - 'FORWARD_EXPANDING': strictly causal forward-only expanding 5-block OOF (t1 < min_t0_val - 5 BDays)
    """
    y_tr = ev_tr["y_meta"].to_numpy(dtype=int)
    u_tr, avg_u = compute_average_uniqueness(ev_tr["t0"], ev_tr["t1"])
    w_tr = compute_time_decay_weights(u_tr, c=0.50)
    r_tr_1x = ev_tr["net_r_1x"].to_numpy(dtype=np.float64)
    p_be = compute_causal_p_be(r_tr_1x)
    base_rate = float(np.average(y_tr, weights=w_tr))
    need_ffd = "ffd_close" in cols
    need_hmm = any(c.startswith("hmm_") for c in cols)
    tr_dyn, te_dyn = _build_fold_local_dynamic_df(
        ev_tr.reset_index(drop=True), ev_te.reset_index(drop=True), contexts, need_ffd=need_ffd, need_hmm=need_hmm
    )
    X_tr_df = pd.concat([ev_tr[BASE_FEATURE_COLS].reset_index(drop=True), tr_dyn], axis=1)[cols]
    X_te_df = pd.concat([ev_te[BASE_FEATURE_COLS].reset_index(drop=True), te_dyn], axis=1)[cols]

    if oof_mode == "PURGED_KFOLD":
        splits = PurgedKFold(n_splits=4, embargo_bdays=EMBARGO_BDAYS).split(ev_tr["t0"], ev_tr["t1"])
    elif oof_mode == "FORWARD_EXPANDING":
        splits = _forward_expanding_oof_splits(ev_tr["t0"], ev_tr["t1"], n_blocks=5, embargo_bdays=EMBARGO_BDAYS)
    else:
        raise ValueError(f"Unknown oof_mode: {oof_mode}")

    oof_raw = np.full(len(ev_tr), np.nan, dtype=np.float64)
    for itr, iva in splits:
        if len(np.unique(y_tr[itr])) < 2:
            continue
        # Strictly verify forward-only invariant when oof_mode == FORWARD_EXPANDING
        if oof_mode == "FORWARD_EXPANDING":
            max_tr_t1 = pd.to_datetime(ev_tr["t1"].iloc[itr]).max()
            min_va_t0 = pd.to_datetime(ev_tr["t0"].iloc[iva]).min()
            if max_tr_t1 >= min_va_t0:
                raise RuntimeError(f"Forward-only OOF violation: max_tr_t1={max_tr_t1} >= min_va_t0={min_va_t0}")
        imp_i = SimpleImputer(strategy="median", keep_empty_features=True)
        scl_i = StandardScaler()
        mi = _build_model("M1_BAGGED_RF", avg_u)
        mi.fit(scl_i.fit_transform(imp_i.fit_transform(X_tr_df.iloc[itr])), y_tr[itr], sample_weight=w_tr[itr])
        oof_raw[iva] = np.clip(mi.predict_proba(scl_i.transform(imp_i.transform(X_tr_df.iloc[iva])))[:, 1], 1e-4, 1.0 - 1e-4)

    imp_f = SimpleImputer(strategy="median", keep_empty_features=True)
    scl_f = StandardScaler()
    model_f = _build_model("M1_BAGGED_RF", avg_u)
    model_f.fit(scl_f.fit_transform(imp_f.fit_transform(X_tr_df)), y_tr, sample_weight=w_tr)
    p_te_raw = np.clip(model_f.predict_proba(scl_f.transform(imp_f.transform(X_te_df)))[:, 1], 1e-4, 1.0 - 1e-4)

    valid = np.isfinite(oof_raw)
    y_v, w_v, p_v = y_tr[valid], w_tr[valid], oof_raw[valid]

    platt = LogisticRegression(C=10.0, solver="lbfgs", random_state=RANDOM_SEED)
    platt.fit(logit(p_v).reshape(-1, 1), y_v, sample_weight=w_v)
    p_oof_platt = np.clip(platt.predict_proba(logit(p_v).reshape(-1, 1))[:, 1], 1e-4, 1.0 - 1e-4)
    p_te_platt = np.clip(platt.predict_proba(logit(p_te_raw).reshape(-1, 1))[:, 1], 1e-4, 1.0 - 1e-4)

    iso = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
    iso.fit(p_v, y_v, sample_weight=w_v)
    p_oof_iso = np.clip(iso.predict(p_v), 1e-4, 1.0 - 1e-4)
    p_te_iso = np.clip(iso.predict(p_te_raw), 1e-4, 1.0 - 1e-4)

    out_cals: dict[str, Any] = {}
    for cname, p_oof_c, p_te_c in (("ISOTONIC", p_oof_iso, p_te_iso), ("PLATT", p_oof_platt, p_te_platt)):
        sigma_oof = float(np.std(p_oof_c))
        sz_base = map_prob_to_bet_size(p_te_c, p_be=p_be, sigma_p=sigma_oof)
        q_res: dict[str, Any] = {}
        for qm in ("linear", "higher"):
            in0, in1, qh = _conformal_sets_with_method(p_oof_c, y_v, p_te_c, alpha=CONFORMAL_ALPHA, q_method=qm)
            sz_conf = apply_conformal_sizing(sz_base, in0, in1, uncertain_mult=0.50)
            q_res[qm] = {"in0": in0, "in1": in1, "q_hat": float(qh), "sz_conf": sz_conf}
        out_cals[cname] = {
            "p_oof": p_oof_c,
            "p_te": p_te_c,
            "sigma_oof": sigma_oof,
            "sz_base": sz_base,
            "q": q_res,
        }

    # Audit D fold-level avg win / loss & exit mix
    wins = r_tr_1x[r_tr_1x > 0.0]
    losses = -r_tr_1x[r_tr_1x <= 0.0]
    ex_counts = ev_tr["exit_reason"].value_counts().to_dict()
    n_tr = len(ev_tr)
    fold_diag = {
        "n_train": int(n_tr),
        "n_oof_valid": int(np.sum(valid)),
        "avg_u": round(float(avg_u), 4),
        "base_rate": round(float(base_rate), 4),
        "avg_win_r": round(float(np.mean(wins)) if len(wins) else 0.0, 4),
        "avg_loss_r": round(float(np.mean(losses)) if len(losses) else 0.0, 4),
        "raw_ratio_p_be": round(float(np.mean(losses) / (np.mean(wins) + np.mean(losses))) if (len(wins) and len(losses)) else 0.35, 5),
        "p_be": round(float(p_be), 5),
        "pct_tp": round(100.0 * float(ex_counts.get("TP", 0)) / max(n_tr, 1), 2),
        "pct_sl": round(100.0 * float(ex_counts.get("SL", 0)) / max(n_tr, 1), 2),
        "pct_time": round(100.0 * float(ex_counts.get("TIME", 0)) / max(n_tr, 1), 2),
        "mean_win_tp_r": round(float(ev_tr.loc[ev_tr["exit_reason"] == "TP", "net_r_1x"].mean()), 4),
        "mean_time_r": round(float(ev_tr.loc[ev_tr["exit_reason"] == "TIME", "net_r_1x"].mean()), 4),
        "mean_cost_1x_r": round(float(ev_tr["cost_1x_r"].mean()), 4),
    }

    return {
        "y_oof": y_v,
        "base_rate": base_rate,
        "p_be": p_be,
        "cals": out_cals,
        "fold_diag": fold_diag,
    }


def _eval_portfolio_metrics(
    ev_sub: pd.DataFrame,
    sizes: np.ndarray,
    mtm_lookup: dict[tuple[str, int], dict[str, Any]],
    regime: str,
    span_years: float,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> dict[str, Any]:
    """Compute exact Stage 3B standalone NY-1700 daily MtM Sharpe, PF, Total R, MaxDD, Calmar."""
    col_map = {
        "1x": "net_r_1x",
        "2x": "net_r_2x",
        "swap": "net_r_swap",
        "recorded": "net_r_recorded",
        "sig_med": "net_r_sig_med",
        "ent_p90": "net_r_ent_p90",
        "sig_p90": "net_r_sig_p90",
    }
    r_col = col_map[regime]
    r_raw = ev_sub[r_col].to_numpy(dtype=np.float64)
    sz = np.asarray(sizes, dtype=np.float64)
    act = sz > 0.0
    n_act = int(np.sum(act))
    sr_tr = r_raw[act] * sz[act]
    wr = 100.0 * float(np.mean(sr_tr > 0.0)) if n_act > 0 else 0.0
    pf = float(_pf(sr_tr)) if n_act > 0 else 0.0
    tot_r = float(np.sum(sr_tr))

    # Build standalone NY-1700 daily MtM series (exact Stage 3B convention)
    tr_recs: list[dict[str, Any]] = []
    for idx_i, (_, row) in enumerate(ev_sub.iterrows()):
        s_val = float(sz[idx_i])
        if s_val <= 0.0:
            continue
        key = (str(row["canonical"]), int(row["sig_bar_idx"]))
        tr_recs.append({
            "canonical": str(row["canonical"]),
            "t0": pd.Timestamp(row["t0"]),
            "size": s_val,
            f"net_r_{regime}": float(row[r_col]),
            "mtm": mtm_lookup[key]["mtm"],
        })
    if len(tr_recs) == 0:
        return {
            "n_active": 0, "wr_pct": 0.0, "pf": 0.0, "total_r": 0.0,
            "sharpe": 0.0, "max_dd_r": 0.0, "calmar": 0.0, "n_sessions": 0,
        }
    _, port_s, tele_err = build_dual_clock_mtm_matrix(
        tr_recs, list(HOLDOUT6_ASSETS), "NY_1700", regime, None, "size", start_date, end_date
    )
    if tele_err > 1e-4:
        raise RuntimeError(f"MtM telescoping error exceeded 1e-4: {tele_err}")
    daily = port_s.to_numpy(dtype=np.float64)
    sd = float(np.std(daily, ddof=1)) if len(daily) > 1 else 0.0
    sh = float((np.mean(daily) / sd) * math.sqrt(252.0)) if sd > 1e-12 else 0.0
    eq = np.cumsum(daily)
    pk = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    mdd = float(np.max(pk - eq)) if len(eq) else 0.0
    cal = (tot_r / max(span_years, 0.25)) / max(mdd, 0.25)
    return {
        "n_active": n_act,
        "wr_pct": round(wr, 2),
        "pf": round(pf, 3),
        "total_r": round(tot_r, 2),
        "sharpe": round(sh, 3),
        "max_dd_r": round(mdd, 2),
        "calmar": round(cal, 3),
        "n_sessions": int(len(daily)),
    }


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / float(n)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return [round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2)]


def _bootstrap_point_cis(
    y: np.ndarray,
    p: np.ndarray,
    br: np.ndarray,
    act_r_1x: np.ndarray,
    act_r_rec: np.ndarray,
    act_r_swap: np.ndarray,
    daily_1x: np.ndarray,
    n_boot: int = BOOT_B,
    block: int = BOOT_BLK,
    seed: int = RANDOM_SEED + 303,
) -> dict[str, Any]:
    """Moving block-bootstrap 95% CIs on blind calibration & return metrics."""
    rng = np.random.default_rng(seed)

    # 1) Calibration metrics over chronologically ordered 288 events (block=5)
    n_ev = len(y)
    n_blk_ev = math.ceil(n_ev / block)
    offs = np.arange(block)[None, :]
    brier_b = np.empty(n_boot, dtype=np.float64)
    bss_b = np.empty(n_boot, dtype=np.float64)
    ece_b = np.empty(n_boot, dtype=np.float64)
    ll_b = np.empty(n_boot, dtype=np.float64)
    for b_i in range(n_boot):
        starts = rng.integers(0, n_ev - block + 1, size=n_blk_ev)
        idx = (starts[:, None] + offs).reshape(-1)[:n_ev]
        yb, pb, brb = y[idx], p[idx], br[idx]
        bm = float(np.mean((yb - pb) ** 2))
        bb = float(np.mean((yb - brb) ** 2))
        brier_b[b_i] = bm
        bss_b[b_i] = 1.0 - bm / max(bb, 1e-12)
        ece_b[b_i] = float(_ece(yb, pb))
        ll_b[b_i] = float(-np.mean(yb * np.log(np.clip(pb, 1e-6, 1.0 - 1e-6)) + (1.0 - yb) * np.log(np.clip(1.0 - pb, 1e-6, 1.0 - 1e-6))))

    # 2) Trade-level PF, WR, Total R over 126 active trades (block=5)
    n_act = len(act_r_1x)
    n_blk_tr = math.ceil(n_act / block)
    pf_1x_b = np.empty(n_boot, dtype=np.float64)
    pf_rec_b = np.empty(n_boot, dtype=np.float64)
    pf_sw_b = np.empty(n_boot, dtype=np.float64)
    wr_b = np.empty(n_boot, dtype=np.float64)
    tot_b = np.empty(n_boot, dtype=np.float64)
    for b_i in range(n_boot):
        starts = rng.integers(0, n_act - block + 1, size=n_blk_tr)
        idx = (starts[:, None] + offs).reshape(-1)[:n_act]
        r1, rr, rs = act_r_1x[idx], act_r_rec[idx], act_r_swap[idx]
        pf_1x_b[b_i] = _pf(r1)
        pf_rec_b[b_i] = _pf(rr)
        pf_sw_b[b_i] = _pf(rs)
        wr_b[b_i] = 100.0 * float(np.mean(r1 > 0.0))
        tot_b[b_i] = float(np.sum(r1))

    # 3) Daily MtM Sharpe & MaxDD over standalone active sessions (block=5)
    n_d = len(daily_1x)
    n_blk_d = math.ceil(n_d / block)
    sr_b = np.empty(n_boot, dtype=np.float64)
    mdd_b = np.empty(n_boot, dtype=np.float64)
    for b_i in range(n_boot):
        starts = rng.integers(0, n_d - block + 1, size=n_blk_d)
        idx = (starts[:, None] + offs).reshape(-1)[:n_d]
        db = daily_1x[idx]
        sd = float(np.std(db, ddof=1))
        sr_b[b_i] = (float(np.mean(db)) / sd) * math.sqrt(252.0) if sd > 1e-12 else 0.0
        mdd_b[b_i] = float(_max_dd(db))

    def _pack(obs: float, arr: np.ndarray, dec: int = 4) -> dict[str, Any]:
        lo, hi = np.quantile(arr, [0.025, 0.975])
        return {"obs": round(float(obs), dec), "ci95": [round(float(lo), dec), round(float(hi), dec)]}

    bm_obs = float(brier_score_loss(y, p))
    bb_obs = float(brier_score_loss(y, br))
    sd_obs = float(np.std(daily_1x, ddof=1))
    sh_obs = (float(np.mean(daily_1x)) / sd_obs) * math.sqrt(252.0) if sd_obs > 1e-12 else 0.0

    return {
        "n_boot": int(n_boot),
        "block": int(block),
        "brier": _pack(bm_obs, brier_b, 4),
        "bss": _pack(1.0 - bm_obs / max(bb_obs, 1e-12), bss_b, 4),
        "ece_pct": _pack(float(_ece(y, p)), ece_b, 2),
        "log_loss": _pack(float(log_loss(y, p, labels=[0, 1])), ll_b, 4),
        "pf_1x": _pack(_pf(act_r_1x), pf_1x_b, 3),
        "pf_recorded": _pack(_pf(act_r_rec), pf_rec_b, 3),
        "pf_swap": _pack(_pf(act_r_swap), pf_sw_b, 3),
        "win_rate_pct_boot": _pack(100.0 * float(np.mean(act_r_1x > 0.0)), wr_b, 2),
        "win_rate_pct_wilson95": _wilson_ci(int(np.sum(act_r_1x > 0.0)), n_act),
        "total_r_1x": _pack(float(np.sum(act_r_1x)), tot_b, 2),
        "standalone_sharpe_1x": _pack(sh_obs, sr_b, 3),
        "max_dd_r_1x": _pack(float(_max_dd(daily_1x)), mdd_b, 2),
    }


def main() -> None:
    print("=== REVISION R3: REVIEWER #2 SENSITIVITY AUDITS & TRADE-LEVEL EXPORT ===", flush=True)
    seal = _check_seal_intact()
    print(f"Verified SHA-256 seal intact: {seal}", flush=True)

    sealed = json.loads((REPORTS_DIR / "v18_stage3b_preregistration_sealed.json").read_text(encoding="utf-8"))
    s3b = json.loads((REPORTS_DIR / "stage3b_v18_blind_zone3.json").read_text(encoding="utf-8"))
    locked_cols = list(sealed["primary_strictly_virgin"]["locked_top8_features"])

    specs = load_asset_specs()
    macro_cache = load_full_altdata_macro_cache()
    panel, contexts, mtm_lookup = _build_holdout6_full_panel_and_trade_details(specs, macro_cache)
    print(f"Built full Holdout-6 panel: N={len(panel)} events (RSS={get_rss_mb():.1f} MB)", flush=True)

    span_blind_yrs = float((pd.Timestamp("2026-12-18") - pd.Timestamp("2025-01-01")).days / 365.25)
    span_dev_yrs = 3.0

    # ------------------------------------------------------------------
    # AUDIT A: PURGED_KFOLD (SEALED) vs FORWARD_EXPANDING OOF + QUANTILE METHOD
    # ------------------------------------------------------------------
    audit_a: dict[str, Any] = {"provenance": "POST-HOC SENSITIVITY", "blocks_blind": {}, "summary_blind": {}, "summary_dev_2022_2024": {}}
    emb = pd.offsets.BDay(EMBARGO_BDAYS)

    # Storage for trade-level CSV enrichment across 2022-2026
    csv_meta: dict[int, dict[str, Any]] = {}
    fold_diag_table: list[dict[str, Any]] = []

    for period_lbl, blocks, span_y, p_start, p_end in (
        ("dev_2022_2024", [(f"{s[:4]}-H{1 if s[5:7]=='01' else 2}", pd.Timestamp(s), pd.Timestamp(e)) for s, e in ROLLING_6M_BLOCKS], span_dev_yrs, pd.Timestamp("2022-01-01"), pd.Timestamp("2024-12-31")),
        ("blind_2025_2026", list(BLIND_BLOCKS), span_blind_yrs, pd.Timestamp("2025-01-01"), pd.Timestamp("2026-12-18")),
    ):
        for oof_mode in ("PURGED_KFOLD", "FORWARD_EXPANDING"):
            ev_list: list[pd.DataFrame] = []
            block_logs: list[dict[str, Any]] = []
            # Per-calibrator arrays
            acc: dict[str, dict[str, list[np.ndarray]]] = {
                cn: {"p_te": [], "br": [], "sz_base": [], "sz_lin": [], "sz_hi": [], "in0_lin": [], "in1_lin": [], "in0_hi": [], "in1_hi": []}
                for cn in ("ISOTONIC", "PLATT")
            }

            for bname, b_start, b_end in blocks:
                cutoff = b_start - emb
                ev_tr = panel[panel["t1"] < cutoff].copy().reset_index(drop=True)
                m_te = (panel["t0"] >= b_start) & (panel["t0"] < b_end)
                ev_te = panel[m_te].copy()
                if len(ev_te) == 0:
                    continue
                res = _fit_block_oof_mode(ev_tr, ev_te, locked_cols, contexts, oof_mode=oof_mode)
                ev_list.append(ev_te)

                if period_lbl == "blind_2025_2026" and oof_mode == "PURGED_KFOLD":
                    fd = dict(res["fold_diag"])
                    fd["refit_block"] = bname
                    fd["n_test"] = int(len(ev_te))
                    fd["q_hat_iso_linear"] = round(res["cals"]["ISOTONIC"]["q"]["linear"]["q_hat"], 5)
                    fd["q_hat_iso_higher"] = round(res["cals"]["ISOTONIC"]["q"]["higher"]["q_hat"], 5)
                    fold_diag_table.append(fd)

                block_logs.append({
                    "block": bname,
                    "n_train": res["fold_diag"]["n_train"],
                    "n_oof_valid": res["fold_diag"]["n_oof_valid"],
                    "n_test": int(len(ev_te)),
                    "p_be": round(float(res["p_be"]), 5),
                    "q_iso_linear": round(res["cals"]["ISOTONIC"]["q"]["linear"]["q_hat"], 5),
                    "q_iso_higher": round(res["cals"]["ISOTONIC"]["q"]["higher"]["q_hat"], 5),
                    "q_platt_linear": round(res["cals"]["PLATT"]["q"]["linear"]["q_hat"], 5),
                    "q_platt_higher": round(res["cals"]["PLATT"]["q"]["higher"]["q_hat"], 5),
                })

                # Record per-trade fields for CSV
                for loc_i, orig_idx in enumerate(ev_te.index):
                    rec = csv_meta.setdefault(int(orig_idx), {"refit_block": bname})
                    iso_d = res["cals"]["ISOTONIC"]
                    if oof_mode == "PURGED_KFOLD":
                        in0_v = bool(iso_d["q"]["linear"]["in0"][loc_i])
                        in1_v = bool(iso_d["q"]["linear"]["in1"][loc_i])
                        cset = "{1}" if (in1_v and not in0_v) else ("{0,1}" if (in0_v and in1_v) else "{0}")
                        rec.update({
                            "p_cal_iso_purged": round(float(iso_d["p_te"][loc_i]), 6),
                            "p_be": round(float(res["p_be"]), 6),
                            "q_hat_90_purged": round(float(iso_d["q"]["linear"]["q_hat"]), 6),
                            "conformal_set_90": cset,
                            "size_base_noconf": round(float(iso_d["sz_base"][loc_i]), 4),
                            "size_final_conf90": round(float(iso_d["q"]["linear"]["sz_conf"][loc_i]), 4),
                        })
                    else:
                        rec["p_cal_iso_fwd"] = round(float(iso_d["p_te"][loc_i]), 6)
                        rec["size_final_conf90_fwd"] = round(float(iso_d["q"]["linear"]["sz_conf"][loc_i]), 4)

                for cn in ("ISOTONIC", "PLATT"):
                    cd = res["cals"][cn]
                    acc[cn]["p_te"].append(cd["p_te"])
                    acc[cn]["br"].append(np.full(len(ev_te), res["base_rate"], dtype=np.float64))
                    acc[cn]["sz_base"].append(cd["sz_base"])
                    acc[cn]["sz_lin"].append(cd["q"]["linear"]["sz_conf"])
                    acc[cn]["sz_hi"].append(cd["q"]["higher"]["sz_conf"])
                    acc[cn]["in0_lin"].append(cd["q"]["linear"]["in0"])
                    acc[cn]["in1_lin"].append(cd["q"]["linear"]["in1"])
                    acc[cn]["in0_hi"].append(cd["q"]["higher"]["in0"])
                    acc[cn]["in1_hi"].append(cd["q"]["higher"]["in1"])

            ev_all = pd.concat(ev_list, ignore_index=True)
            actual_end = pd.Timestamp(ev_all["t1"].max()) if len(ev_all) else p_end
            eff_span_y = max(((actual_end - p_start).days + 1) / 365.25, 0.25)
            y_all = ev_all["y_meta"].to_numpy(dtype=int)
            mode_summary: dict[str, Any] = {"blocks": block_logs, "calibrators": {}}

            for cn in ("ISOTONIC", "PLATT"):
                p_all = np.concatenate(acc[cn]["p_te"])
                br_all = np.concatenate(acc[cn]["br"])
                sz_b = np.concatenate(acc[cn]["sz_base"])
                bm = float(brier_score_loss(y_all, p_all))
                bb = float(brier_score_loss(y_all, br_all))
                cal_entry: dict[str, Any] = {
                    "brier": round(bm, 4),
                    "brier_base": round(bb, 4),
                    "bss": round(1.0 - bm / max(bb, 1e-12), 4),
                    "log_loss": round(float(log_loss(y_all, p_all, labels=[0, 1])), 4),
                    "ece_pct": round(float(_ece(y_all, p_all)), 2),
                    "noconf_1x": _eval_portfolio_metrics(ev_all, sz_b, mtm_lookup, "1x", eff_span_y, p_start, actual_end),
                    "quantile_methods": {},
                }
                for qm, sz_k, i0_k, i1_k in (
                    ("linear", "sz_lin", "in0_lin", "in1_lin"),
                    ("higher", "sz_hi", "in0_hi", "in1_hi"),
                ):
                    sz_q = np.concatenate(acc[cn][sz_k])
                    in0 = np.concatenate(acc[cn][i0_k])
                    in1 = np.concatenate(acc[cn][i1_k])
                    cov = 100.0 * float(np.mean(np.where(y_all == 1, in1, in0)))
                    n1 = int(np.sum(in1 & (~in0)))
                    nu = int(np.sum(in0 & in1))
                    n0 = int(np.sum(in0 & (~in1)))
                    m1x = _eval_portfolio_metrics(ev_all, sz_q, mtm_lookup, "1x", eff_span_y, p_start, actual_end)
                    mrec = _eval_portfolio_metrics(ev_all, sz_q, mtm_lookup, "recorded", eff_span_y, p_start, actual_end)
                    m2x = _eval_portfolio_metrics(ev_all, sz_q, mtm_lookup, "2x", eff_span_y, p_start, actual_end)
                    msw = _eval_portfolio_metrics(ev_all, sz_q, mtm_lookup, "swap", eff_span_y, p_start, actual_end)
                    g1 = (m1x["pf"] >= 1.15) and (mrec["pf"] >= 1.15) and (msw["pf"] >= 1.05) and (m1x["total_r"] > 0) and (mrec["total_r"] > 0)
                    g2 = (m1x["sharpe"] >= 0.70) and (mrec["sharpe"] >= 0.70)
                    cal_entry["quantile_methods"][qm] = {
                        "emp_cov_pct": round(cov, 2),
                        "n_conf1": n1,
                        "n_unc01": nu,
                        "n_block0": n0,
                        "pct_unc01": round(100.0 * nu / max(len(y_all), 1), 2),
                        "1x": m1x,
                        "recorded": mrec,
                        "2x": m2x,
                        "swap": msw,
                        "gate1_pass": bool(g1),
                        "gate2_pass": bool(g2),
                        "verdict": "GO" if (g1 and g2) else "NO_GO",
                    }
                mode_summary["calibrators"][cn] = cal_entry

            if period_lbl == "blind_2025_2026":
                audit_a["summary_blind"][oof_mode] = mode_summary
                if oof_mode == "PURGED_KFOLD":
                    # Save blind ev_all and locked sizes for Audits B & C
                    blind_ev_locked = ev_all.copy()
                    blind_p_iso_locked = np.concatenate(acc["ISOTONIC"]["p_te"])
                    blind_br_locked = np.concatenate(acc["ISOTONIC"]["br"])
                    blind_sz_locked = np.concatenate(acc["ISOTONIC"]["sz_lin"])
            else:
                audit_a["summary_dev_2022_2024"][oof_mode] = mode_summary

    # Verify strict Stage 3B parity on locked PURGED_KFOLD / ISOTONIC / linear
    ref_s3b = s3b["portfolios"]["P_VIRGIN6_M1_CONF"]["regime_metrics"]["M1_CONF"]["1x"]
    obs_s3b = audit_a["summary_blind"]["PURGED_KFOLD"]["calibrators"]["ISOTONIC"]["quantile_methods"]["linear"]["1x"]
    if obs_s3b["n_active"] != ref_s3b["n_active"] or abs(obs_s3b["pf"] - ref_s3b["pf"]) > 0.002 or abs(obs_s3b["total_r"] - ref_s3b["total_r"]) > 0.02:
        raise RuntimeError(f"R3 Stage 3B parity mismatch! obs={obs_s3b} vs ref={ref_s3b}")
    print(f"Verified exact blind parity: Act={obs_s3b['n_active']} PF={obs_s3b['pf']} R={obs_s3b['total_r']:+.2f} Sh={obs_s3b['sharpe']:+.3f}", flush=True)

    # Print headline Audit A comparison
    fwd_iso_lin = audit_a["summary_blind"]["FORWARD_EXPANDING"]["calibrators"]["ISOTONIC"]["quantile_methods"]["linear"]
    fwd_iso_cal = audit_a["summary_blind"]["FORWARD_EXPANDING"]["calibrators"]["ISOTONIC"]
    pur_iso_hi = audit_a["summary_blind"]["PURGED_KFOLD"]["calibrators"]["ISOTONIC"]["quantile_methods"]["higher"]
    print(
        f"Audit A [FORWARD_EXPANDING Iso/lin]: Brier={fwd_iso_cal['brier']} BSS={fwd_iso_cal['bss']:+.4f} "
        f"ECE={fwd_iso_cal['ece_pct']:.2f}% | Act={fwd_iso_lin['1x']['n_active']} PF={fwd_iso_lin['1x']['pf']} "
        f"R={fwd_iso_lin['1x']['total_r']:+.2f} Sh={fwd_iso_lin['1x']['sharpe']:+.3f} "
        f"{{1}}={fwd_iso_lin['n_conf1']} {{0,1}}={fwd_iso_lin['n_unc01']} cov={fwd_iso_lin['emp_cov_pct']:.2f}% "
        f"Verdict={fwd_iso_lin['verdict']}",
        flush=True,
    )
    print(
        f"Audit A [PURGED_KFOLD Iso/higher]:   Act={pur_iso_hi['1x']['n_active']} PF={pur_iso_hi['1x']['pf']} "
        f"R={pur_iso_hi['1x']['total_r']:+.2f} Sh={pur_iso_hi['1x']['sharpe']:+.3f} "
        f"{{1}}={pur_iso_hi['n_conf1']} {{0,1}}={pur_iso_hi['n_unc01']} cov={pur_iso_hi['emp_cov_pct']:.2f}%",
        flush=True,
    )

    # ------------------------------------------------------------------
    # AUDIT B: ENTRY-BAR VS STRICTLY PRE-ENTRY SIGNAL-BAR SPREAD TIMING
    # ------------------------------------------------------------------
    act_mask = blind_sz_locked > 0.0
    diff_ent_sig = blind_ev_locked.loc[act_mask, "cost_1x_r"].to_numpy() - blind_ev_locked.loc[act_mask, "cost_sig_med_r"].to_numpy()
    blind_actual_end = pd.Timestamp(blind_ev_locked["t1"].max())
    blind_span_y = max(((blind_actual_end - pd.Timestamp("2025-01-01")).days + 1) / 365.25, 0.25)
    audit_b = {
        "provenance": "POST-HOC SENSITIVITY",
        "description": "Compares entry-bar median spread max(sp_med[t+1], floor) against strictly pre-entry signal-bar median max(sp_med[t], floor) and P90 spread stress on the 126 active blind Holdout-6 trades.",
        "mean_abs_cost_diff_r_ent_vs_sig": round(float(np.mean(np.abs(diff_ent_sig))), 5),
        "max_abs_cost_diff_r_ent_vs_sig": round(float(np.max(np.abs(diff_ent_sig))), 5),
        "pct_trades_identical_cost_ent_vs_sig": round(100.0 * float(np.mean(np.abs(diff_ent_sig) < 1e-9)), 2),
        "regimes_blind_m1_conf90": {
            "ENTRY_BAR_MED_FLOOR_LOCKED": _eval_portfolio_metrics(blind_ev_locked, blind_sz_locked, mtm_lookup, "1x", blind_span_y, pd.Timestamp("2025-01-01"), blind_actual_end),
            "STRICT_PRE_ENTRY_SIG_MED_FLOOR": _eval_portfolio_metrics(blind_ev_locked, blind_sz_locked, mtm_lookup, "sig_med", blind_span_y, pd.Timestamp("2025-01-01"), blind_actual_end),
            "ENTRY_BAR_P90_FLOOR": _eval_portfolio_metrics(blind_ev_locked, blind_sz_locked, mtm_lookup, "ent_p90", blind_span_y, pd.Timestamp("2025-01-01"), blind_actual_end),
            "STRICT_PRE_ENTRY_SIG_P90_FLOOR": _eval_portfolio_metrics(blind_ev_locked, blind_sz_locked, mtm_lookup, "sig_p90", blind_span_y, pd.Timestamp("2025-01-01"), blind_actual_end),
        },
    }
    print(
        f"Audit B [Spread Timing]: Locked 1x PF={audit_b['regimes_blind_m1_conf90']['ENTRY_BAR_MED_FLOOR_LOCKED']['pf']} "
        f"vs Pre-Entry Sig-Med PF={audit_b['regimes_blind_m1_conf90']['STRICT_PRE_ENTRY_SIG_MED_FLOOR']['pf']} "
        f"(mean |diff|={audit_b['mean_abs_cost_diff_r_ent_vs_sig']:.5f}R, identical={audit_b['pct_trades_identical_cost_ent_vs_sig']:.1f}%) "
        f"| Sig-P90 PF={audit_b['regimes_blind_m1_conf90']['STRICT_PRE_ENTRY_SIG_P90_FLOOR']['pf']}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # AUDIT C: 95% BOOTSTRAP & WILSON CIs ON BLIND HOLDOUT-6 METRICS
    # ------------------------------------------------------------------
    tr_recs_blind = [
        {
            "canonical": str(row["canonical"]),
            "t0": pd.Timestamp(row["t0"]),
            "size": float(blind_sz_locked[k]),
            "net_r_1x": float(row["net_r_1x"]),
            "mtm": mtm_lookup[(str(row["canonical"]), int(row["sig_bar_idx"]))]["mtm"],
        }
        for k, (_, row) in enumerate(blind_ev_locked.iterrows())
        if float(blind_sz_locked[k]) > 0.0
    ]
    _, port_blind_1x, _ = build_dual_clock_mtm_matrix(
        tr_recs_blind, list(HOLDOUT6_ASSETS), "NY_1700", "1x", None, "size", pd.Timestamp("2025-01-01"), blind_actual_end
    )
    daily_blind_1x = port_blind_1x.to_numpy(dtype=np.float64)
    audit_c = _bootstrap_point_cis(
        y=blind_ev_locked["y_meta"].to_numpy(dtype=int),
        p=blind_p_iso_locked,
        br=blind_br_locked,
        act_r_1x=(blind_ev_locked.loc[act_mask, "net_r_1x"].to_numpy() * blind_sz_locked[act_mask]),
        act_r_rec=(blind_ev_locked.loc[act_mask, "net_r_recorded"].to_numpy() * blind_sz_locked[act_mask]),
        act_r_swap=(blind_ev_locked.loc[act_mask, "net_r_swap"].to_numpy() * blind_sz_locked[act_mask]),
        daily_1x=daily_blind_1x,
    )
    print(
        f"Audit C [Blind 95% CIs]: Brier={audit_c['brier']['obs']} {audit_c['brier']['ci95']} | "
        f"ECE={audit_c['ece_pct']['obs']}% {audit_c['ece_pct']['ci95']} | "
        f"PF1x={audit_c['pf_1x']['obs']} {audit_c['pf_1x']['ci95']} | "
        f"WR={audit_c['win_rate_pct_boot']['obs']}% Wilson={audit_c['win_rate_pct_wilson95']}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # AUDIT E: COMPLETE 16-INSTRUMENT CONTRACT / FRICTION SPEC TABLE
    # ------------------------------------------------------------------
    wd_names = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}
    audit_e_specs: list[dict[str, Any]] = []
    for u in V18_UNIVERSE:
        can = u["canonical"]
        sp = specs[can]
        audit_e_specs.append({
            "asset": can,
            "sector": u["sector"],
            "cohort": "Holdout-6" if u["virgin_status"] == "STRICTLY_VIRGIN" else "Benchmark Control",
            "point": float(sp["point"]),
            "usd_per_1px_1lot": round(float(sp["usd_per_1px_1lot"]), 4),
            "floor_sp_px": round(float(sp["floor_sp_px"]), 6),
            "floor_sp_usd_1lot": round(float(sp["floor_sp_usd_1lot"]), 2),
            "comm_rt_usd_1lot": round(float(sp["comm_rt_usd_1lot"]), 2),
            "swap_long_pts": round(float(sp["swap_long_pts"]), 2),
            "swap_short_pts": round(float(sp["swap_short_pts"]), 2),
            "swap_3x_day": wd_names.get(int(sp["swap_3x_weekday"]), str(sp["swap_3x_weekday"])),
        })

    # ------------------------------------------------------------------
    # TRADE-LEVEL REPRODUCIBILITY CSV (ALL 1,049 HOLDOUT-6 EVENTS 2020-2026)
    # ------------------------------------------------------------------
    csv_rows: list[dict[str, Any]] = []
    for idx_i, row in panel.iterrows():
        t0_ts = pd.Timestamp(row["t0"])
        if t0_ts < pd.Timestamp("2022-01-01"):
            split_lbl = "DEV_CALIB_2020_2021"
        elif t0_ts < ZONE3_LOCK_UTC:
            split_lbl = "DEV_OOS_2022_2024"
        else:
            split_lbl = "BLIND_2025_2026"
        cm = csv_meta.get(int(idx_i), {})
        sz_f = float(cm.get("size_final_conf90", np.nan)) if "size_final_conf90" in cm else np.nan
        csv_rows.append({
            "trade_id": int(idx_i) + 1,
            "split": split_lbl,
            "refit_block": cm.get("refit_block", "PRE_2022_CALIB"),
            "asset": str(row["canonical"]),
            "bar_tf": "H4",
            "signal_time_utc": pd.Timestamp(row["signal_time_utc"]).strftime("%Y-%m-%d %H:%M:%S"),
            "entry_time_utc": t0_ts.strftime("%Y-%m-%d %H:%M:%S"),
            "exit_time_utc": pd.Timestamp(row["t1"]).strftime("%Y-%m-%d %H:%M:%S"),
            "direction": "LONG" if int(row["direction"]) == 1 else "SHORT",
            "entry_px": round(float(row["entry_px"]), 6),
            "sl_px": round(float(row["sl_px"]), 6),
            "tp_px": round(float(row["tp_px"]), 6),
            "exit_px": round(float(row["exit_px"]), 6),
            "exit_reason": str(row["exit_reason"]),
            "risk_px": round(float(row["risk_px"]), 6),
            "gross_r": round(float(row["gross_r"]), 6),
            "sp_entry_med_px": round(float(row["sp_entry_med_px"]), 6),
            "sp_sig_med_px": round(float(row["sp_sig_med_px"]), 6),
            "cost_1x_r": round(float(row["cost_1x_r"]), 6),
            "cost_rec_r": round(float(row["cost_rec_r"]), 6),
            "cost_sig_med_r": round(float(row["cost_sig_med_r"]), 6),
            "swap_r": round(float(row["swap_r"]), 6),
            "net_r_1x": round(float(row["net_r_1x"]), 6),
            "net_r_rec": round(float(row["net_r_recorded"]), 6),
            "net_r_2x": round(float(row["net_r_2x"]), 6),
            "net_r_swap": round(float(row["net_r_swap"]), 6),
            "y_meta": int(row["y_meta"]),
            "p_cal_iso_purged": cm.get("p_cal_iso_purged", ""),
            "p_cal_iso_fwd": cm.get("p_cal_iso_fwd", ""),
            "p_be": cm.get("p_be", ""),
            "q_hat_90_purged": cm.get("q_hat_90_purged", ""),
            "conformal_set_90": cm.get("conformal_set_90", ""),
            "size_base_noconf": cm.get("size_base_noconf", ""),
            "size_final_conf90": cm.get("size_final_conf90", ""),
            "size_final_conf90_fwd": cm.get("size_final_conf90_fwd", ""),
            "sized_r_1x_conf90": round(float(row["net_r_1x"]) * sz_f, 6) if math.isfinite(sz_f) else "",
            "sized_r_rec_conf90": round(float(row["net_r_recorded"]) * sz_f, 6) if math.isfinite(sz_f) else "",
            "sized_r_swap_conf90": round(float(row["net_r_swap"]) * sz_f, 6) if math.isfinite(sz_f) else "",
        })

    csv_df = pd.DataFrame(csv_rows)
    csv_path = DATA_DIR / "trade_level_holdout6_2020_2026.csv"
    csv_df.to_csv(csv_path, index=False)

    # Programmatic parity assertion directly on exported CSV
    b_sub = csv_df[csv_df["split"] == "BLIND_2025_2026"]
    b_act = b_sub[pd.to_numeric(b_sub["size_final_conf90"], errors="coerce") > 0.0]
    csv_tot_r = float(pd.to_numeric(b_act["sized_r_1x_conf90"]).sum())
    csv_pf = float(_pf(pd.to_numeric(b_act["sized_r_1x_conf90"]).to_numpy()))
    assert len(b_sub) == 288 and len(b_act) == 126, f"CSV counts mismatch: {len(b_sub)} / {len(b_act)}"
    assert abs(csv_tot_r - 3.08) < 0.02 and abs(csv_pf - 1.126) < 0.002, f"CSV parity mismatch: {csv_tot_r} / {csv_pf}"
    csv_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest().lower()

    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "original_sha256_seal_verified": _check_seal_intact(),
        "peak_ram_mb": round(float(get_rss_mb()), 2),
        "audit_a_forward_oof_and_quantile": audit_a,
        "audit_b_spread_timing": audit_b,
        "audit_c_blind_bootstrap_cis": audit_c,
        "audit_d_fold_pbe_reconciliation": fold_diag_table,
        "audit_e_contract_specs_16": audit_e_specs,
        "trade_level_csv_summary": {
            "path": "paper_package/data/trade_level_holdout6_2020_2026.csv",
            "sha256": csv_sha,
            "total_rows": int(len(csv_df)),
            "blind_rows": int(len(b_sub)),
            "blind_active": int(len(b_act)),
            "blind_total_r_1x": round(csv_tot_r, 4),
            "blind_pf_1x": round(csv_pf, 4),
        },
    }
    out_json = DATA_DIR / "r3_reviewer_audits.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_json.name} + {csv_path.name} ({len(csv_df)} rows, RSS={get_rss_mb():.1f} MB)", flush=True)
    print("=== R3 REVIEWER AUDITS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
