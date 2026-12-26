"""
Aurion v18 AltData + SMC/ICT AI Lab — Publication Package Experiment Runner (Experiments 1-6).

STRICT INTEGRITY:
- Read-only against ALL sealed Stage 3B files and ALL external workspaces.
- Zero .bfill(), zero class_weight="balanced", zero hardcoded secrets, n_jobs=1, Peak RAM < 1 GB.
- Explicit provenance tags on every saved JSON:
  * [PRE-REGISTERED BLIND] — exact reproduction of frozen stage3b (verified <= 1e-6!)
  * [POST-HOC ABLATION / SENSITIVITY / REPLICATION] — exploratory analyses for peer review.
  Note: Post-hoc results NEVER overturn the official NO_GO blind verdict.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import norm
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

LAB_ROOT = Path(os.environ.get("AURION_V18_ROOT", str(Path(__file__).resolve().parents[2])))
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from stage0_v18_smc_diagnostic import _simulate_smc_trades
from stage0_v18_smc_engine import SMCConfig, extract_smc_primitives
from stage2_v18_features import (
    AFML_MICRO_STATIC_COLS,
    ALTDATA_STATIONARY_COLS,
    BASE_FEATURE_COLS,
    DEV_START,
    FOLD_LOCAL_COLS,
    MAX_HOLD_BARS,
    SMC_PAPER_COLS,
    STAGE2_TRACKS,
    V15_MACRO_STATIONARY_COLS,
    _causal_zscore,
    _compute_bos_choch_age,
    _overnight_nights,
    build_hmm_obs_series,
    build_track_panel,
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
    compute_split_conformal_sets,
    compute_time_decay_weights,
    map_prob_to_bet_size,
)
from stage3a_v18_cvar_lp_twin import (
    DAILY_DD_LIMIT_PCT,
    FINISH_LINE_CAP_MULT,
    HARD_DAILY_DD_PCT,
    MAX_LOSSES_PER_ASSET_DAY,
    MAX_MARGIN_PCT,
    MAX_TOTAL_CUSHION_MULT,
    MAX_TOTAL_OPEN_RISK_PCT,
    PAYOUT_CYCLE_DAYS,
    PROFIT_SPLIT,
    PROP_ACCOUNTS,
    SOFT_DAILY_DD_PCT,
    CPPISpec,
    PropAccountSpec,
    _denoised_hrp_weights,
)
from stage3b_v18_blind_zone3 import (
    V15_VAULT_DEV,
    V15_VAULT_Z3,
    V16_VAULT_DEV,
    V16_VAULT_Z3,
    _build_jpy_s2_history_mtm,
    _concat_time_parquets,
    build_dual_clock_mtm_matrix,
    load_full_altdata_macro_cache,
    load_full_asset_bars,
    merge_full_altdata_macro,
)
from v18_config import (
    REPORTS_DIR,
    V18_UNIVERSE,
    ZONE3_LOCK_UTC,
    assert_zone3_locked,
    get_ny_trading_day,
    get_prague_trading_day,
    get_rss_mb,
    load_asset_specs,
    load_dev_ohlc,
    load_dev_volbars,
)

warnings.filterwarnings("ignore", category=UserWarning)

PKG_ROOT = LAB_ROOT / "paper_package"
DATA_DIR = PKG_ROOT / "data"
EXPECTED_SHA256 = "22869ae3bea4c8ad115fa3013ce62439179eb36c4c5da2e306d8f00c27a2b0a3"
BOOT_B = 5000
BOOT_BLK = 5
COVERAGE_GRID = (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90)


def _check_seal_intact() -> str:
    sp = REPORTS_DIR / "v18_stage3b_preregistration_sealed.json"
    hp = REPORTS_DIR / "v18_stage3b_preregistration.sha256"
    actual = hashlib.sha256(sp.read_bytes()).hexdigest().lower()
    stored = hp.read_text(encoding="utf-8").strip().split()[0].lower()
    if actual != EXPECTED_SHA256 or stored != EXPECTED_SHA256:
        raise RuntimeError(f"SEAL TAMPER DETECTED: actual={actual} stored={stored}")
    return actual


# ==============================================================================
# STATISTICAL TESTS: PAIRED BLOCK BOOTSTRAP & JOBSON-KORKIE / MEMMEL (2008)
# ==============================================================================

def _daily_stats(arr: np.ndarray, span_years: float | None = None) -> dict[str, float]:
    r = np.asarray(arr, dtype=np.float64)
    sd = float(np.std(r, ddof=1)) if len(r) > 1 else 0.0
    sh = float((np.mean(r) / sd) * math.sqrt(252.0)) if sd > 1e-12 else 0.0
    eq = np.cumsum(r)
    pk = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    mdd = float(np.max(pk - eq)) if len(eq) else 0.0
    tot = float(np.sum(r))
    yrs = float(span_years) if (span_years is not None and span_years > 0.0) else max(len(r) / 252.0, 0.25)
    yrs = max(yrs, 0.25)
    cal = (tot / yrs) / max(mdd, 0.25)
    return {"tot": tot, "sr": sh, "mdd": mdd, "cal": cal, "sd": sd}


def memmel_sharpe_test(r_a: np.ndarray, r_b: np.ndarray) -> dict[str, float]:
    """Jobson-Korkie (1981) with Memmel (2008) correction for paired daily returns."""
    a = np.asarray(r_a, dtype=np.float64)
    b = np.asarray(r_b, dtype=np.float64)
    t_len = len(a)
    if t_len < 10:
        return {"delta_sr_ann": 0.0, "z_stat": 0.0, "p_value": 1.0, "rho": 0.0}
    sa, sb = float(np.std(a, ddof=1)), float(np.std(b, ddof=1))
    if sa <= 1e-12 or sb <= 1e-12:
        d_a = (float(np.mean(a)) / sa) if sa > 1e-12 else 0.0
        d_b = (float(np.mean(b)) / sb) if sb > 1e-12 else 0.0
        return {"delta_sr_ann": round((d_a - d_b) * math.sqrt(252.0), 4), "z_stat": 0.0, "p_value": 1.0, "rho": 0.0}
    sr1 = float(np.mean(a) / sa)
    sr2 = float(np.mean(b) / sb)
    rho = float(np.corrcoef(a, b)[0, 1])
    rho = max(-0.999999, min(0.999999, rho if math.isfinite(rho) else 0.0))
    theta = (1.0 / float(t_len)) * (2.0 * (1.0 - rho) + 0.5 * (sr1**2 + sr2**2 - 2.0 * sr1 * sr2 * (rho**2)))
    if theta <= 1e-18:
        return {"delta_sr_ann": round((sr1 - sr2) * math.sqrt(252.0), 4), "z_stat": 0.0, "p_value": 1.0, "rho": round(rho, 4)}
    z = (sr1 - sr2) / math.sqrt(theta)
    p = float(2.0 * (1.0 - norm.cdf(abs(z))))
    return {"delta_sr_ann": round((sr1 - sr2) * math.sqrt(252.0), 4), "z_stat": round(float(z), 3), "p_value": round(p, 4), "rho": round(rho, 4)}


def paired_block_bootstrap_daily(
    r_a: np.ndarray,
    r_b: np.ndarray,
    n_boot: int = BOOT_B,
    block: int = BOOT_BLK,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Paired Moving Block Bootstrap for delta Sharpe (ann), delta Total R, delta MaxDD R."""
    a = np.asarray(r_a, dtype=np.float64)
    b = np.asarray(r_b, dtype=np.float64)
    n = len(a)
    if n < block + 2:
        return {}
    rng = np.random.default_rng(seed)
    n_blk = math.ceil(n / block)
    offs = np.arange(block)[None, :]
    d_sr = np.empty(n_boot, dtype=np.float64)
    d_tot = np.empty(n_boot, dtype=np.float64)
    d_mdd = np.empty(n_boot, dtype=np.float64)
    sqrt252 = math.sqrt(252.0)

    chunk = 500
    for s0 in range(0, n_boot, chunk):
        m = min(chunk, n_boot - s0)
        starts = rng.integers(0, n - block + 1, size=(m, n_blk))
        idx = (starts[:, :, None] + offs[None, :, :]).reshape(m, -1)[:, :n]
        ab = a[idx]
        bb = b[idx]
        ma, sa = np.mean(ab, axis=1), np.std(ab, axis=1, ddof=1)
        mb, sb = np.mean(bb, axis=1), np.std(bb, axis=1, ddof=1)
        sra = np.divide(ma, sa, out=np.zeros(m), where=sa > 1e-12) * sqrt252
        srb = np.divide(mb, sb, out=np.zeros(m), where=sb > 1e-12) * sqrt252
        d_sr[s0 : s0 + m] = sra - srb
        d_tot[s0 : s0 + m] = np.sum(ab - bb, axis=1)
        eqa = np.cumsum(ab, axis=1)
        pka = np.maximum.accumulate(eqa, axis=1)
        mdda = np.max(np.maximum(0.0, pka - eqa), axis=1)
        eqb = np.cumsum(bb, axis=1)
        pkb = np.maximum.accumulate(eqb, axis=1)
        mddb = np.max(np.maximum(0.0, pkb - eqb), axis=1)
        d_mdd[s0 : s0 + m] = mdda - mddb

    def _ci_p(arr: np.ndarray, obs: float) -> dict[str, Any]:
        lo, hi = np.quantile(arr, [0.025, 0.975])
        p_pos = float(np.mean(arr >= 0.0))
        p_neg = float(np.mean(arr <= 0.0))
        p_two = min(1.0, 2.0 * min(p_pos, p_neg))
        return {"obs": round(float(obs), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)], "p_value": round(p_two, 4)}

    st_a, st_b = _daily_stats(a), _daily_stats(b)
    return {
        "delta_sharpe": _ci_p(d_sr, st_a["sr"] - st_b["sr"]),
        "delta_total_r": _ci_p(d_tot, st_a["tot"] - st_b["tot"]),
        "delta_max_dd_r": _ci_p(d_mdd, st_a["mdd"] - st_b["mdd"]),
        "memmel": memmel_sharpe_test(a, b),
    }


def _holm_bonferroni(p_map: dict[str, float]) -> dict[str, float]:
    """Exact sequentially rejective Holm-Bonferroni (1979) FWER-adjusted p-values."""
    items = sorted(p_map.items(), key=lambda kv: float(kv[1]))
    m = len(items)
    out: dict[str, float] = {}
    running_max = 0.0
    for rank, (k, pv) in enumerate(items):
        adj = min(1.0, float(pv) * float(m - rank))
        running_max = max(running_max, adj)
        out[k] = round(running_max, 4)
    return out


def paired_block_bootstrap_pf(
    tr_a: np.ndarray,
    tr_b: np.ndarray,
    n_boot: int = BOOT_B,
    block: int = BOOT_BLK,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    a = np.asarray(tr_a, dtype=np.float64)
    b = np.asarray(tr_b, dtype=np.float64)
    n = len(a)
    if n < block + 2:
        return {"obs": 0.0, "ci95": [0.0, 0.0], "p_value": 1.0}
    rng = np.random.default_rng(seed + 17)
    n_blk = math.ceil(n / block)
    offs = np.arange(block)[None, :]
    dpf = np.empty(n_boot, dtype=np.float64)
    chunk = 500
    for s0 in range(0, n_boot, chunk):
        m = min(chunk, n_boot - s0)
        starts = rng.integers(0, n - block + 1, size=(m, n_blk))
        idx = (starts[:, :, None] + offs[None, :, :]).reshape(m, -1)[:, :n]
        ab, bb = a[idx], b[idx]
        gpa = np.sum(np.maximum(ab, 0.0), axis=1)
        gla = np.sum(np.maximum(-ab, 0.0), axis=1)
        gpb = np.sum(np.maximum(bb, 0.0), axis=1)
        glb = np.sum(np.maximum(-bb, 0.0), axis=1)
        pfa = np.divide(gpa, gla, out=np.full(m, 0.0), where=gla > 1e-12)
        pfb = np.divide(gpb, glb, out=np.full(m, 0.0), where=glb > 1e-12)
        dpf[s0 : s0 + m] = np.clip(pfa - pfb, -10.0, 10.0)
    obs = _pf(a[a != 0.0]) - _pf(b[b != 0.0])
    lo, hi = np.quantile(dpf, [0.025, 0.975])
    p_two = min(1.0, 2.0 * min(float(np.mean(dpf >= 0.0)), float(np.mean(dpf <= 0.0))))
    return {"obs": round(float(obs), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)], "p_value": round(p_two, 4)}


# ==============================================================================
# HELPER: BUILD FULL PANEL WITH EXACT DUAL-CLOCK MtM FOR 2022-2026
# ==============================================================================

def _build_asset_panel_mtm_since(
    canonical: str,
    bar_clock: str,
    strategy: str,
    use_killzone: bool,
    spec: dict[str, Any],
    macro_cache: dict[str, pd.DataFrame],
    mtm_start: pd.Timestamp,
) -> tuple[pd.DataFrame, dict[str, Any], dict[int, dict[str, Any]], dict[str, Any]]:
    raw, _ = load_full_asset_bars(canonical, bar_clock)
    feat = extract_smc_primitives(raw, SMCConfig(), enforce_dev_lock=False)
    feat["ny_sess"] = get_ny_trading_day(feat["time"])
    feat["prg_sess"] = get_prague_trading_day(feat["time"])
    n = len(feat)

    tv = feat["tick_volume"] if "tick_volume" in feat.columns else pd.Series(1.0, index=feat.index)
    vpin_s = compute_real_vpin(feat["close"], tv, vol_win=20, vpin_win=50).to_numpy(dtype=np.float64)
    sp_rat_s = compute_spread_ratio(feat["spread_median"], window=20).to_numpy(dtype=np.float64)
    amihud_s = compute_amihud_zscore(feat["close"], tv, z_win=60).to_numpy(dtype=np.float64)
    cs_s = compute_corwin_schultz_spread(feat["high"], feat["low"], smooth=10).to_numpy(dtype=np.float64)
    bp_s = compute_becker_parkinson_vol(feat["high"], feat["low"], window=20).to_numpy(dtype=np.float64)
    atr_r_s = compute_atr_ratio(feat, fast=5, slow=20).to_numpy(dtype=np.float64)
    sadf_s = compute_rolling_sadf(feat["close"], window=60, min_win=20).to_numpy(dtype=np.float64)
    bos_age_s = _compute_bos_choch_age(feat["ms_break_eligible"].to_numpy(dtype=np.int8))

    o = feat["open"].to_numpy(dtype=np.float64)
    h = feat["high"].to_numpy(dtype=np.float64)
    l = feat["low"].to_numpy(dtype=np.float64)
    c = feat["close"].to_numpy(dtype=np.float64)
    atr = feat["atr14"].to_numpy(dtype=np.float64)
    sp_med = feat["spread_median"].to_numpy(dtype=np.float64)
    times = pd.to_datetime(feat["time"])
    ny_arr = feat["ny_sess"].to_numpy()
    prg_arr = feat["prg_sess"].to_numpy()

    in_kz = feat["in_killzone"].to_numpy(dtype=np.int8)
    kz_ldn = feat["kz_london_open"].to_numpy(dtype=np.int8)
    kz_ny = feat["kz_ny_am"].to_numpy(dtype=np.int8)
    kz_ov = feat["kz_overlap"].to_numpy(dtype=np.int8)
    is_roll = feat["is_ny_rollover_blackout"].to_numpy(dtype=np.int8)
    bull_swp = feat["bull_sweep"].to_numpy(dtype=np.int8)
    bear_swp = feat["bear_sweep"].to_numpy(dtype=np.int8)
    disp = feat["has_displacement"].to_numpy(dtype=np.int8)
    disp_rat = feat["disp_ratio"].to_numpy(dtype=np.float64)
    swp_ref_b = feat["sweep_ref_bull"].to_numpy(dtype=np.float64)
    swp_ref_s = feat["sweep_ref_bear"].to_numpy(dtype=np.float64)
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
    tp_rr = 2.0 if strategy == "SMC_SWEEP_DISPLACEMENT" else 2.5

    # Spread stats for Experiment 6
    z3_m = (times >= ZONE3_LOCK_UTC).to_numpy()
    z3_sp = sp_med[z3_m]
    z3_roll = is_roll[z3_m] == 1
    z3_nz = np.isfinite(z3_sp) & (z3_sp > 0.0)
    z3_norm_nz = z3_nz & (~z3_roll)
    z3_roll_nz = z3_nz & z3_roll
    n_roll_bars_z3 = int(np.sum(z3_roll_nz))
    audit_tf = "M30 (VB)" if bar_clock == "VOLBARS" else bar_clock
    sp_stats = {
        "spread_audit_tf": audit_tf,
        "z3_bars": int(np.sum(z3_m)),
        "n_roll_bars_z3": n_roll_bars_z3,
        "pct_nonzero_z3": round(100.0 * float(np.mean(z3_nz)) if len(z3_nz) else 0.0, 2),
        "med_norm_usd": round(float(np.median(z3_sp[z3_norm_nz]) * usd_per_px) if np.any(z3_norm_nz) else 0.0, 3),
        "p90_norm_usd": round(float(np.quantile(z3_sp[z3_norm_nz], 0.90) * usd_per_px) if np.any(z3_norm_nz) else 0.0, 3),
        "med_roll_usd": round(float(np.median(z3_sp[z3_roll_nz]) * usd_per_px), 3) if n_roll_bars_z3 > 0 else None,
        "p90_roll_usd": round(float(np.quantile(z3_sp[z3_roll_nz], 0.90) * usd_per_px), 3) if n_roll_bars_z3 > 0 else None,
        "floor_sp_usd": round(floor_px * usd_per_px, 3),
        "comm_rt_usd": round(comm_rt, 2),
    }

    rows: list[dict[str, Any]] = []
    mtm_by_sig: dict[int, dict[str, Any]] = {}
    i = 0
    while i < n - 2:
        ts_sig = times.iloc[i]
        if ts_sig < DEV_START:
            i += 1
            continue
        if is_roll[i] == 1 or is_roll[i + 1] == 1:
            i += 1
            continue
        if use_killzone and in_kz[i] != 1:
            i += 1
            continue
        at = atr[i]
        if not math.isfinite(at) or at <= 0.0:
            i += 1
            continue
        side = 0
        sl_anchor = np.nan
        swp_depth = 0.0
        if strategy == "SMC_SWEEP_DISPLACEMENT":
            if bull_swp[i] == 1 and disp[i] == 1 and c[i] > o[i]:
                side = 1
                ref = swp_ref_b[i] if math.isfinite(swp_ref_b[i]) else l[i]
                sl_anchor = min(l[i], ref) - 0.25 * at
                swp_depth = max(0.0, (ref - l[i]) / at)
            elif bear_swp[i] == 1 and disp[i] == 1 and c[i] < o[i]:
                side = -1
                ref = swp_ref_s[i] if math.isfinite(swp_ref_s[i]) else h[i]
                sl_anchor = max(h[i], ref) + 0.25 * at
                swp_depth = max(0.0, (h[i] - ref) / at)
        else:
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
        for j in range(entry_idx, min(entry_idx + MAX_HOLD_BARS, n)):
            if side == 1:
                if l[j] <= sl_px:
                    exit_idx, exit_px = j, sl_px; break
                if h[j] >= tp_px:
                    exit_idx, exit_px = j, tp_px; break
            else:
                if h[j] >= sl_px:
                    exit_idx, exit_px = j, sl_px; break
                if l[j] <= tp_px:
                    exit_idx, exit_px = j, tp_px; break

        gross_r = ((exit_px - entry_px) * side) / risk_px
        raw_sp = float(sp_med[entry_idx]) if math.isfinite(sp_med[entry_idx]) else 0.0
        eff_sp_px = max(raw_sp, floor_px)
        rec_sp_px = raw_sp if raw_sp > 0.0 else floor_px
        risk_usd_1lot = max(risk_px * usd_per_px, 1e-9)
        cost_1x_r = (eff_sp_px * usd_per_px + comm_rt) / risk_usd_1lot
        cost_2x_r = 2.0 * cost_1x_r
        cost_rec_r = (rec_sp_px * usd_per_px + comm_rt) / risk_usd_1lot
        nights = _overnight_nights(times.iloc[entry_idx], times.iloc[exit_idx], swap_3x_wd)
        sw_pts = swap_l_pts if side == 1 else swap_s_pts
        swap_r = (max(0.0, -sw_pts) * point * usd_per_px * nights) / risk_usd_1lot

        net_r_1x = float(gross_r - cost_1x_r)
        net_r_2x = float(gross_r - cost_2x_r)
        net_r_swap = float(gross_r - cost_1x_r - swap_r)
        net_r_rec = float(gross_r - cost_rec_r)
        kz_id = 3 if kz_ov[i] == 1 else (2 if kz_ny[i] == 1 else (1 if kz_ldn[i] == 1 else 0))
        t0_ts, t1_ts = times.iloc[entry_idx], times.iloc[exit_idx]

        if t0_ts >= mtm_start:
            notional_001 = (entry_px * usd_per_px * 0.01) if spec["sector"] == "Equity_Indices" else (1200.0 if canonical.startswith(("EUR", "GBP")) else 1000.0)
            mtm_clocks: dict[str, dict[str, list[tuple[pd.Timestamp, float, float]]]] = {}
            entry_sess_map: dict[str, pd.Timestamp] = {}
            exit_sess_map: dict[str, pd.Timestamp] = {}
            for clk_name, s_arr in (("NY_1700", ny_arr), ("PRAGUE_0000", prg_arr)):
                slc = s_arr[entry_idx : exit_idx + 1]
                uniq_s = pd.unique(slc)
                entry_sess_map[clk_name] = pd.Timestamp(uniq_s[0])
                exit_sess_map[clk_name] = pd.Timestamp(uniq_s[-1])
                n_s = len(uniq_s)
                eod_g: list[float] = []
                wst_g: list[float] = []
                for s_i, s_val in enumerate(uniq_s):
                    pos = np.where(slc == s_val)[0] + entry_idx
                    if s_i == n_s - 1:
                        prev_p = pos[pos < exit_idx]
                        w_r = min(float(np.min(side * ((l[prev_p] if side == 1 else h[prev_p]) - entry_px) / risk_px)), gross_r) if len(prev_p) > 0 else gross_r
                        eod_g.append(gross_r); wst_g.append(w_r)
                    else:
                        last_j = int(pos[-1])
                        e_r = float(side * (c[last_j] - entry_px) / risk_px)
                        w_r = float(np.min(side * ((l[pos] if side == 1 else h[pos]) - entry_px) / risk_px))
                        eod_g.append(e_r); wst_g.append(min(w_r, e_r))
                reg_map: dict[str, list[tuple[pd.Timestamp, float, float]]] = {}
                for reg, c_r, sw_t, targ in (("1x", cost_1x_r, 0.0, net_r_1x), ("2x", cost_2x_r, 0.0, net_r_2x), ("swap", cost_1x_r, swap_r, net_r_swap), ("recorded", cost_rec_r, 0.0, net_r_rec)):
                    seq: list[tuple[pd.Timestamp, float, float]] = []
                    for s_i, s_val in enumerate(uniq_s):
                        sd = pd.Timestamp(s_val)
                        if s_i == n_s - 1:
                            c_eod, c_wst = targ, min(wst_g[s_i] - c_r - sw_t, targ)
                        else:
                            sw_f = sw_t * (float(s_i) / max(n_s - 1, 1))
                            c_eod = eod_g[s_i] - c_r - sw_f
                            c_wst = min(wst_g[s_i] - c_r - sw_f, c_eod)
                        seq.append((sd, float(c_eod), float(c_wst)))
                    reg_map[reg] = seq
                mtm_clocks[clk_name] = reg_map
            mtm_by_sig[int(i)] = {
                "risk_001_usd": float(risk_usd_1lot * 0.01),
                "margin_001_30x": float(max(1.0, notional_001 / 30.0)),
                "margin_001_100x": float(max(0.5, notional_001 / 100.0)),
                "entry_sess": entry_sess_map,
                "exit_sess": exit_sess_map,
                "mtm": mtm_clocks,
            }

        rows.append({
            "canonical": canonical,
            "sig_bar_idx": int(i),
            "t0": t0_ts,
            "t1": t1_ts,
            "direction": int(side),
            "net_r_1x": net_r_1x,
            "net_r_2x": net_r_2x,
            "net_r_swap": net_r_swap,
            "net_r_recorded": net_r_rec,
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
        sh, lz = compute_entropies_at_indices(feat["close"], ev_df["sig_bar_idx"].to_numpy(dtype=int), window=50, q_win=200)
        ev_df["shannon_entropy"] = sh
        ev_df["lz76_entropy"] = lz
        ev_df = merge_full_altdata_macro(ev_df, canonical, macro_cache)
    ctx = {"bar_times": times.to_numpy(), "log_close": pd.Series(np.log(np.maximum(c, 1e-12))), "hmm_obs": build_hmm_obs_series(feat, vol_window=20)}
    return ev_df, ctx, mtm_by_sig, sp_stats


# ==============================================================================
# EXPERIMENT 1: CONFORMAL & BET-SIZING ABLATION + STATISTICAL TESTS + FIG 4/5/6/8
# ==============================================================================

def _fit_block_detailed(
    model_name: str,
    cal_name: str,
    ev_tr: pd.DataFrame,
    ev_te: pd.DataFrame,
    cols: list[str],
    contexts: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    y_tr = ev_tr["y_meta"].to_numpy(dtype=int)
    u_tr, avg_u = compute_average_uniqueness(ev_tr["t0"], ev_tr["t1"])
    w_tr = compute_time_decay_weights(u_tr, c=0.50)
    p_be = compute_causal_p_be(ev_tr["net_r_1x"].to_numpy(dtype=np.float64))
    base_rate = float(np.average(y_tr, weights=w_tr))
    need_ffd = "ffd_close" in cols
    need_hmm = any(c.startswith("hmm_") for c in cols)
    tr_dyn, te_dyn = _build_fold_local_dynamic_df(ev_tr.reset_index(drop=True), ev_te.reset_index(drop=True), contexts, need_ffd=need_ffd, need_hmm=need_hmm)
    X_tr_df = pd.concat([ev_tr[BASE_FEATURE_COLS].reset_index(drop=True), tr_dyn], axis=1)[cols]
    X_te_df = pd.concat([ev_te[BASE_FEATURE_COLS].reset_index(drop=True), te_dyn], axis=1)[cols]

    inner_pkf = PurgedKFold(n_splits=4, embargo_bdays=EMBARGO_BDAYS)
    oof_raw = np.full(len(ev_tr), np.nan, dtype=np.float64)
    for itr, iva in inner_pkf.split(ev_tr["t0"], ev_tr["t1"]):
        if len(np.unique(y_tr[itr])) < 2:
            continue
        imp_i = SimpleImputer(strategy="median", keep_empty_features=True)
        scl_i = StandardScaler()
        mi = _build_model(model_name, avg_u)
        mi.fit(scl_i.fit_transform(imp_i.fit_transform(X_tr_df.iloc[itr])), y_tr[itr], sample_weight=w_tr[itr])
        oof_raw[iva] = np.clip(mi.predict_proba(scl_i.transform(imp_i.transform(X_tr_df.iloc[iva])))[:, 1], 1e-4, 1.0 - 1e-4)

    imp_f = SimpleImputer(strategy="median", keep_empty_features=True)
    scl_f = StandardScaler()
    model_f = _build_model(model_name, avg_u)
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

    p_oof_cal, p_te_cal = (p_oof_iso, p_te_iso) if cal_name == "ISOTONIC" else (p_oof_platt, p_te_platt)
    sigma_oof = float(np.std(p_oof_cal))
    sz_base = map_prob_to_bet_size(p_te_cal, p_be=p_be, sigma_p=sigma_oof)
    scores_oof = np.where(y_v == 1, 1.0 - np.clip(p_oof_cal, 1e-6, 1.0 - 1e-6), np.clip(p_oof_cal, 1e-6, 1.0 - 1e-6))
    return {
        "p_te_platt": p_te_platt,
        "p_te_iso": p_te_iso,
        "p_te_cal": p_te_cal,
        "base_rate": base_rate,
        "p_be": p_be,
        "sz_base": sz_base,
        "scores_oof": scores_oof,
    }


def _simulate_twin_curve(
    trades: list[dict[str, Any]],
    acct: PropAccountSpec,
    cppi: CPPISpec,
    regime: str,
    weights_by_block: list[tuple[pd.Timestamp, pd.Timestamp, dict[str, float]]],
    size_field: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    clk = acct.clock
    tr_list = [t for t in trades if float(t[size_field]) > 0.0]
    all_sess = sorted({sd for t in tr_list for sd, _, _ in t["mtm"][clk][regime]})
    by_entry: dict[pd.Timestamp, list[dict[str, Any]]] = {}
    for t in tr_list:
        by_entry.setdefault(t["entry_sess"][clk], []).append(t)

    def _get_w(sd: pd.Timestamp) -> dict[str, float]:
        for bs, be, wm in weights_by_block:
            if bs.normalize() <= sd <= be.normalize():
                return wm
        return weights_by_block[-1][2]

    bal = acct.start_balance
    sod_hwm = acct.start_balance
    phase = "PHASE_1"
    open_pos: list[dict[str, Any]] = []
    daily_loss: dict[str, int] = {}
    trading_days: set[pd.Timestamp] = set()
    curve: list[dict[str, Any]] = []
    breach = False
    max_d_dd = max_s_dd = 0.0

    for sd in all_sess:
        daily_loss.clear()
        halted = False
        day_floor = sod_hwm * (1.0 - DAILY_DD_LIMIT_PCT)
        day_soft = sod_hwm * (1.0 - SOFT_DAILY_DD_PCT)
        day_hard = sod_hwm * (1.0 - HARD_DAILY_DD_PCT)
        wc = _get_w(sd)
        na = max(len(wc), 1)
        for tr in by_entry.get(sd, []):
            if halted or bal <= acct.floor_guard:
                break
            can = tr["canonical"]
            if daily_loss.get(can, 0) >= MAX_LOSSES_PER_ASSET_DAY:
                continue
            cur_r = sum(p["risk_usd"] for p in open_pos)
            cur_m = sum(p["margin_usd"] for p in open_pos)
            eq_est = bal + sum(p["last_eod_usd"] for p in open_pos)
            cush = max(0.0, eq_est - acct.floor_guard)
            if cush <= 0.0:
                break
            w_m = float(wc.get(can, 1.0 / na)) * na
            cap = min(cppi.cap_pct * eq_est, cppi.k * cush)
            if eq_est <= day_soft:
                cap *= 0.50
            trisk = min(cap * w_m, cap)
            if phase in ("PHASE_1", "PHASE_2"):
                tlvl = acct.p1_target if phase == "PHASE_1" else acct.p2_target
                trisk = min(trisk, FINISH_LINE_CAP_MULT * max(0.0, tlvl - eq_est))
            mx_open = min(MAX_TOTAL_OPEN_RISK_PCT * eq_est, MAX_TOTAL_CUSHION_MULT * cush)
            trisk = min(trisk, max(0.0, mx_open - cur_r)) * float(tr[size_field])
            r001 = float(tr["risk_001_usd"])
            m001 = float(tr["margin_001_30x"] if acct.leverage <= 30.0 else tr["margin_001_100x"])
            units = min(math.floor(trisk / max(r001, 1e-9)), math.floor(max(0.0, MAX_MARGIN_PCT * eq_est - cur_m) / max(m001, 1e-9)))
            if units < 1:
                continue
            er = units * r001
            open_pos.append({"canonical": can, "risk_usd": er, "margin_usd": units * m001, "exit_sd": tr["exit_sess"][clk], "mtm_dict": {d: (ce, cw) for d, ce, cw in tr["mtm"][clk][regime]}, "last_eod_usd": 0.0, "tr": tr})
            trading_days.add(sd)

        worst_pnl = sum((p["mtm_dict"][sd][1] * p["risk_usd"]) if sd in p["mtm_dict"] else p["last_eod_usd"] for p in open_pos)
        eq_worst = bal + worst_pnl
        d_dd = max(0.0, (sod_hwm - eq_worst) / max(sod_hwm, 1e-9))
        s_dd = max(0.0, (acct.start_balance - eq_worst) / max(acct.start_balance, 1e-9))
        max_d_dd = max(max_d_dd, d_dd)
        max_s_dd = max(max_s_dd, s_dd)
        if eq_worst < day_floor or eq_worst < acct.static_floor:
            breach = True; phase = "BREACHED"
        elif eq_worst <= day_hard:
            halted = True

        still = []
        for p in open_pos:
            if p["exit_sd"] <= sd:
                ce = p["mtm_dict"].get(sd, (p["tr"][f"net_r_{regime}"], 0.0))[0]
                pnl = ce * p["risk_usd"]
                bal += pnl
                if pnl < 0.0:
                    daily_loss[p["canonical"]] = daily_loss.get(p["canonical"], 0) + 1
            else:
                if sd in p["mtm_dict"]:
                    p["last_eod_usd"] = p["mtm_dict"][sd][0] * p["risk_usd"]
                still.append(p)
        open_pos = still
        eq_close = bal + sum(p["last_eod_usd"] for p in open_pos)
        curve.append({
            "account": acct.account_id, "clock": clk, "date": str(sd.date()),
            "balance": round(bal, 2), "eq_close": round(eq_close, 2),
            "eq_worst": round(eq_worst, 2), "day_dd_pct": round(100.0 * d_dd, 3),
            "stat_dd_pct": round(100.0 * s_dd, 3), "breach": int(breach),
        })
        if breach:
            break
        sod_hwm = max(bal, eq_close)
    return {"end_balance": round(bal, 2), "max_day_dd_pct": round(100.0 * max_d_dd, 2), "max_stat_dd_pct": round(100.0 * max_s_dd, 2), "breach": breach}, curve


def _eval_variant(
    df: pd.DataFrame,
    sz_arr: np.ndarray,
    daily_ser: pd.Series,
    reg: str,
    span_years: float | None = None,
) -> dict[str, Any]:
    r_tr = df[f"net_r_{reg}"].to_numpy(dtype=np.float64) * sz_arr
    act = sz_arr > 0.0
    st = _daily_stats(daily_ser.to_numpy(dtype=np.float64), span_years=span_years)
    n_act = int(np.sum(act))
    wr = round(100.0 * float(np.mean(r_tr[act] > 0.0)) if n_act > 0 else 0.0, 2)
    return {
        "n_events": int(len(df)),
        "n_active": n_act,
        "wr_pct": wr,
        "pf": _pf(r_tr[act]) if n_act > 0 else 0.0,
        "total_r": round(float(np.sum(r_tr)), 2),
        "sharpe": round(st["sr"], 3),
        "max_dd_r": round(st["mdd"], 2),
        "calmar": round(st["cal"], 3),
        "daily_vol": round(st["sd"], 5),
    }


def run_exp1(specs: dict[str, dict[str, Any]], macro_cache: dict[str, pd.DataFrame]) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    print("\n=== EXPERIMENT 1: CONFORMAL & BET-SIZING FULL ABLATION + STAT TESTS ===", flush=True)
    sealed = json.loads((REPORTS_DIR / "v18_stage3b_preregistration_sealed.json").read_text(encoding="utf-8"))
    s3b = json.loads((REPORTS_DIR / "stage3b_v18_blind_zone3.json").read_text(encoding="utf-8"))
    p_cfg = sealed["primary_strictly_virgin"]
    assets = list(p_cfg["assets"])
    top8 = list(p_cfg["locked_top8_features"])

    frames, contexts, mtm_lookup, sp_stats_map = [], {}, {}, {}
    mtm_start = pd.Timestamp("2022-01-01 00:00:00")
    for can in assets:
        ev_a, ctx_a, m_a, sp_a = _build_asset_panel_mtm_since(can, "H4", "SMC_MSS_FVG_RETEST", True, specs[can], macro_cache, mtm_start)
        frames.append(ev_a); contexts[can] = ctx_a; sp_stats_map[can] = sp_a
        for k, v in m_a.items():
            mtm_lookup[(can, k)] = v
        gc.collect()
    panel = pd.concat(frames, ignore_index=True).sort_values(["t0", "canonical"]).reset_index(drop=True)

    all_blocks_def = [
        ("2022-H1", "2022-01-01", "2022-06-30", "2022_2024"),
        ("2022-H2", "2022-07-01", "2022-12-31", "2022_2024"),
        ("2023-H1", "2023-01-01", "2023-06-30", "2022_2024"),
        ("2023-H2", "2023-07-01", "2023-12-31", "2022_2024"),
        ("2024-H1", "2024-01-01", "2024-06-30", "2022_2024"),
        ("2024-H2", "2024-07-01", "2024-12-31", "2022_2024"),
        ("2025-H1", "2025-01-01", "2025-06-30", "2025_2026"),
        ("2025-H2", "2025-07-01", "2025-12-31", "2025_2026"),
        ("2026-H1", "2026-01-01", "2026-06-30", "2025_2026"),
        ("2026-H2", "2026-07-01", "2026-12-31", "2025_2026"),
    ]

    pred_rows = []
    rel_rows = []
    blk_cache: list[tuple[pd.DataFrame, dict[str, Any]]] = []
    for bname, bs, be, per in all_blocks_def:
        b_s, b_e = pd.Timestamp(bs + " 00:00:00"), pd.Timestamp(be + " 23:59:59")
        cut = b_s - pd.offsets.BDay(EMBARGO_BDAYS)
        ev_tr = panel[panel["t1"] < cut].copy().reset_index(drop=True)
        ev_te = panel[(panel["t0"] >= b_s) & (panel["t0"] <= b_e)].copy().reset_index(drop=True)
        out = _fit_block_detailed("M1_BAGGED_RF", "ISOTONIC", ev_tr, ev_te, top8, contexts)
        ev_te["block"] = bname; ev_te["period"] = per
        ev_te["p_platt"] = out["p_te_platt"]; ev_te["p_iso"] = out["p_te_iso"]
        ev_te["p_cal"] = out["p_te_cal"]; ev_te["base_rate"] = out["base_rate"]
        ev_te["sz_base"] = out["sz_base"]
        # Exact 90% nominal conformal sets (alpha=0.10)
        sc = out["scores_oof"]; n_c = len(sc)
        qh90 = float(np.quantile(sc, min(1.0, math.ceil((n_c + 1) * 0.90) / float(n_c))))
        pt = np.clip(out["p_te_cal"], 1e-6, 1.0 - 1e-6)
        in1 = (1.0 - pt) <= qh90; in0 = pt <= qh90
        emp = (~in0) & (~in1); in0[emp] = True; in1[emp] = True
        ev_te["in0_90"] = in0.astype(np.int8); ev_te["in1_90"] = in1.astype(np.int8)
        ev_te["sz_conf90_05"] = apply_conformal_sizing(out["sz_base"], in0, in1, 0.50)
        ev_te["sz_conf90_00"] = apply_conformal_sizing(out["sz_base"], in0, in1, 0.00)
        ev_te["norm_mult"] = np.where((out["sz_base"] > 0) & in1 & (~in0), 1.0, np.where((out["sz_base"] > 0) & in1 & in0, 0.50, 0.0))
        ev_te["sz_raw"] = 1.0
        pred_rows.append(ev_te)
        blk_cache.append((ev_te, out))
        for yv, pp, pi, br in zip(ev_te["y_meta"], out["p_te_platt"], out["p_te_iso"], [out["base_rate"]]*len(ev_te)):
            rel_rows.append({"period": per, "y_meta": int(yv), "p_platt": float(pp), "p_iso": float(pi), "base_rate": float(br)})
        gc.collect()

    full_df = pd.concat(pred_rows, ignore_index=True).sort_values(["t0", "canonical"]).reset_index(drop=True)
    trades_all: list[dict[str, Any]] = []
    for r in full_df.itertuples(index=False):
        m = mtm_lookup[(str(r.canonical), int(r.sig_bar_idx))]
        trades_all.append({
            "canonical": str(r.canonical), "t0": pd.Timestamp(r.t0), "t1": pd.Timestamp(r.t1),
            "period": str(r.period), "sz_raw": 1.0, "sz_base": float(r.sz_base),
            "sz_conf90_05": float(r.sz_conf90_05), "sz_conf90_00": float(r.sz_conf90_00), "norm_mult": float(r.norm_mult),
            "net_r_1x": float(r.net_r_1x), "net_r_2x": float(r.net_r_2x),
            "net_r_swap": float(r.net_r_swap), "net_r_recorded": float(r.net_r_recorded),
            "risk_001_usd": m["risk_001_usd"], "margin_001_30x": m["margin_001_30x"],
            "margin_001_100x": m["margin_001_100x"], "entry_sess": m["entry_sess"],
            "exit_sess": m["exit_sess"], "mtm": m["mtm"],
        })

    def _period_results(per_tag: str, p_s: pd.Timestamp, p_e: pd.Timestamp) -> tuple[dict[str, Any], dict[str, pd.Series]]:
        sub_df = full_df[full_df["period"] == per_tag].copy().reset_index(drop=True)
        sub_tr = [t for t in trades_all if t["period"] == per_tag]
        p_e_eff = min(p_e, pd.Timestamp(sub_df["t1"].max()))
        span_years = max(((p_e_eff - p_s).days + 1) / 365.25, 0.25)
        ser_map: dict[str, dict[str, pd.Series]] = {}
        variants = ("RAW", "M1_NoConf", "M1_Conf90_05", "M1_Conf90_00")
        sf_map = {"RAW": "sz_raw", "M1_NoConf": "sz_base", "M1_Conf90_05": "sz_conf90_05", "M1_Conf90_00": "sz_conf90_00"}
        out_tbl: dict[str, Any] = {}
        standalone_c90: dict[str, dict[str, Any]] = {}
        for reg in ("1x", "recorded", "swap"):
            ser_map[reg] = {}
            out_tbl[reg] = {}
            for vn in variants:
                _, ps, _ = build_dual_clock_mtm_matrix(sub_tr, assets, "NY_1700", reg, None, sf_map[vn], p_s, p_e_eff)
                ser_map[reg][vn] = ps
            # Save standalone pre-registered M1_Conf90_05 metrics BEFORE union alignment
            standalone_c90[reg] = _eval_variant(
                sub_df, sub_df["sz_conf90_05"].to_numpy(dtype=np.float64),
                ser_map[reg]["M1_Conf90_05"], reg, span_years=span_years,
            )
            # Align ALL 4 variants onto their common sorted union session index FIRST
            union_idx = ser_map[reg]["RAW"].index
            for vn in variants:
                union_idx = union_idx.union(ser_map[reg][vn].index)
            union_idx = union_idx.sort_values()
            for vn in variants:
                ser_map[reg][vn] = ser_map[reg][vn].reindex(union_idx, fill_value=0.0)
                out_tbl[reg][vn] = _eval_variant(
                    sub_df, sub_df[sf_map[vn]].to_numpy(dtype=np.float64),
                    ser_map[reg][vn], reg, span_years=span_years,
                )
            if per_tag == "2025_2026":
                out_tbl[reg]["M1_Conf90_05"]["sharpe_standalone_s3b"] = standalone_c90[reg]["sharpe"]
            # RAW_MATCHED_VOL (exact daily vol matched to M1_Conf90_05 on the SAME union_idx!)
            sd_raw = float(np.std(ser_map[reg]["RAW"].to_numpy(dtype=np.float64), ddof=1))
            sd_c90 = float(np.std(ser_map[reg]["M1_Conf90_05"].to_numpy(dtype=np.float64), ddof=1))
            c_vol = sd_c90 / max(sd_raw, 1e-12)
            ser_mv = ser_map[reg]["RAW"] * c_vol
            ser_map[reg]["RAW_MATCHED_VOL"] = ser_mv
            mv_m = _eval_variant(sub_df, np.full(len(sub_df), c_vol), ser_mv, reg, span_years=span_years)
            mv_m["vol_scale_factor"] = round(c_vol, 4)
            mdd_raw = out_tbl[reg]["RAW"]["max_dd_r"]
            mdd_c90 = out_tbl[reg]["M1_Conf90_05"]["max_dd_r"]
            mv_m["dd_scale_factor_ref"] = round(mdd_c90 / max(mdd_raw, 1e-12), 4)
            out_tbl[reg]["RAW_MATCHED_VOL"] = mv_m

        # Statistical tests at 1x and recorded on the EXACT SAME union_idx
        stat_tests: dict[str, Any] = {}
        pairs = (
            ("M1_NoConf_vs_RAW", "M1_NoConf", "RAW", "sz_base", "sz_raw"),
            ("M1_Conf90_05_vs_M1_NoConf", "M1_Conf90_05", "M1_NoConf", "sz_conf90_05", "sz_base"),
            ("M1_NoConf_vs_RAW_MATCHED_VOL", "M1_NoConf", "RAW_MATCHED_VOL", "sz_base", None),
            ("M1_Conf90_05_vs_RAW_MATCHED_VOL", "M1_Conf90_05", "RAW_MATCHED_VOL", "sz_conf90_05", None),
        )
        for reg in ("1x", "recorded"):
            stat_tests[reg] = {}
            sd_raw = float(np.std(ser_map[reg]["RAW"].to_numpy(dtype=np.float64), ddof=1))
            sd_c90 = float(np.std(ser_map[reg]["M1_Conf90_05"].to_numpy(dtype=np.float64), ddof=1))
            c_vol_exact = sd_c90 / max(sd_raw, 1e-12)
            r_col = sub_df[f"net_r_{reg}"].to_numpy(dtype=np.float64)
            for pname, va, vb, sfa, sfb in pairs:
                db = paired_block_bootstrap_daily(ser_map[reg][va].to_numpy(), ser_map[reg][vb].to_numpy())
                tr_a = r_col * sub_df[sfa].to_numpy(dtype=np.float64)
                tr_b = r_col * (sub_df[sfb].to_numpy(dtype=np.float64) if sfb else c_vol_exact)
                db["delta_pf"] = paired_block_bootstrap_pf(tr_a, tr_b)
                stat_tests[reg][pname] = db

        # Block-length sensitivity (block = 5, 10, 20; B = 5,000) on primary 1x pairs
        block_sens_1x: dict[str, dict[str, dict[str, float]]] = {}
        sd_raw_1x = float(np.std(ser_map["1x"]["RAW"].to_numpy(dtype=np.float64), ddof=1))
        sd_c90_1x = float(np.std(ser_map["1x"]["M1_Conf90_05"].to_numpy(dtype=np.float64), ddof=1))
        c_vol_1x = sd_c90_1x / max(sd_raw_1x, 1e-12)
        r_col_1x = sub_df["net_r_1x"].to_numpy(dtype=np.float64)
        for pname, va, vb, sfa, sfb in (
            ("M1_NoConf_vs_RAW_MATCHED_VOL", "M1_NoConf", "RAW_MATCHED_VOL", "sz_base", None),
            ("M1_NoConf_vs_RAW", "M1_NoConf", "RAW", "sz_base", "sz_raw"),
        ):
            block_sens_1x[pname] = {}
            tr_a = r_col_1x * sub_df[sfa].to_numpy(dtype=np.float64)
            tr_b = r_col_1x * (sub_df[sfb].to_numpy(dtype=np.float64) if sfb else c_vol_1x)
            for blk in (5, 10, 20):
                db_b = paired_block_bootstrap_daily(
                    ser_map["1x"][va].to_numpy(), ser_map["1x"][vb].to_numpy(),
                    n_boot=BOOT_B, block=blk,
                )
                dpf_b = paired_block_bootstrap_pf(tr_a, tr_b, n_boot=BOOT_B, block=blk)
                block_sens_1x[pname][f"block_{blk}"] = {
                    "p_delta_sharpe": db_b["delta_sharpe"]["p_value"],
                    "p_delta_total_r": db_b["delta_total_r"]["p_value"],
                    "p_delta_max_dd_r": db_b["delta_max_dd_r"]["p_value"],
                    "p_delta_pf": dpf_b["p_value"],
                }

        res_obj: dict[str, Any] = {
            "span_years": round(span_years, 5),
            "n_union_sessions": int(len(ser_map["1x"]["RAW"])),
            "metrics": out_tbl,
            "stat_tests": stat_tests,
            "block_sensitivity_1x": block_sens_1x,
        }
        if per_tag == "2025_2026":
            res_obj["standalone_s3b"] = standalone_c90
        return res_obj, ser_map["1x"]

    p22_res, ser22 = _period_results("2022_2024", pd.Timestamp("2022-01-01"), pd.Timestamp("2024-12-31"))
    p25_res, ser25 = _period_results("2025_2026", pd.Timestamp("2025-01-01"), pd.Timestamp("2026-12-31"))

    # STRICT PARITY & ARITHMETIC CONSISTENCY CHECKS vs FROZEN STAGE 3B JSON
    for reg in ("1x", "recorded", "swap"):
        obs = p25_res["metrics"][reg]["M1_Conf90_05"]
        sa = p25_res["standalone_s3b"][reg]
        ref = s3b["portfolios"]["P_VIRGIN6_M1_CONF"]["regime_metrics"]["M1_CONF"][reg]
        if (
            obs["n_active"] != ref["n_active"]
            or abs(obs["pf"] - ref["pf"]) > 1e-3
            or abs(obs["total_r"] - ref["total_r"]) > 1e-2
            or abs(obs["max_dd_r"] - ref["max_dd_r"]) > 1e-2
            or abs(sa["sharpe"] - ref["sharpe"]) > 0.002
            or abs(obs["calmar"] - ref["calmar"]) > 0.002
        ):
            raise RuntimeError(f"EXP1 STAGE3B PARITY FAIL ({reg}): obs={obs} standalone={sa} ref={ref}")
        for pres_tag, pres in (("2022_2024", p22_res), ("2025_2026", p25_res)):
            dv = abs(pres["metrics"][reg]["RAW_MATCHED_VOL"]["daily_vol"] - pres["metrics"][reg]["M1_Conf90_05"]["daily_vol"])
            if dv > 1e-4:
                raise RuntimeError(f"EXP1 RAW_MATCHED_VOL vol mismatch ({pres_tag}, {reg}): diff={dv}")
    for pres_tag, pres in (("2022_2024", p22_res), ("2025_2026", p25_res)):
        ds_tbl = pres["metrics"]["1x"]["M1_NoConf"]["sharpe"] - pres["metrics"]["1x"]["RAW"]["sharpe"]
        ds_st = pres["stat_tests"]["1x"]["M1_NoConf_vs_RAW"]["delta_sharpe"]["obs"]
        if abs(ds_tbl - ds_st) > 0.002:
            raise RuntimeError(f"EXP1 Sharpe subtraction mismatch ({pres_tag}): tbl={ds_tbl:.4f} vs stat={ds_st:.4f}")
    print("  [PARITY OK] Exp 1 standalone Stage 3B, union_idx Sharpe diff, RAW_MATCHED_VOL vol, and Calmar all verified!", flush=True)

    # Conformal Coverage Sweep [POST-HOC SENSITIVITY]: 0.60 .. 0.90
    sweep_res: dict[str, list[dict[str, Any]]] = {"2022_2024": [], "2025_2026": []}
    for per_tag, p_s, p_e in (("2022_2024", pd.Timestamp("2022-01-01"), pd.Timestamp("2024-12-31")), ("2025_2026", pd.Timestamp("2025-01-01"), pd.Timestamp("2026-12-31"))):
        per_blks = [(ev_b, out_b) for ev_b, out_b in blk_cache if str(ev_b["period"].iloc[0]) == per_tag]
        sub_tr_all = [t for t in trades_all if t["period"] == per_tag]
        p_e_eff = min(p_e, max(t["t1"] for t in sub_tr_all))
        sw_years = max(((p_e_eff - p_s).days + 1) / 365.25, 0.25)
        for cov in COVERAGE_GRID:
            rows_sw = []
            for ev_b, out_b in per_blks:
                sc = out_b["scores_oof"]; nc = len(sc)
                qh = float(np.quantile(sc, min(1.0, math.ceil((nc + 1) * cov) / float(nc))))
                pt = np.clip(out_b["p_te_cal"], 1e-6, 1.0 - 1e-6)
                in1 = (1.0 - pt) <= qh; in0 = pt <= qh
                emp = (~in0) & (~in1); in0[emp] = True; in1[emp] = True
                cp = in1 & (~in0); cu = in1 & in0; cn = in0 & (~in1)
                s_thr = apply_conformal_sizing(out_b["sz_base"], in0, in1, 0.50)
                s_blk = apply_conformal_sizing(out_b["sz_base"], in0, in1, 0.00)
                tmp = ev_b[["canonical", "sig_bar_idx", "t0", "t1", "y_meta", "net_r_1x", "net_r_recorded", "net_r_swap"]].copy()
                tmp["in0"] = in0; tmp["in1"] = in1; tmp["cp"] = cp; tmp["cu"] = cu; tmp["cn"] = cn
                tmp["sz_thr"] = s_thr; tmp["sz_blk"] = s_blk
                rows_sw.append(tmp)
            sdf = pd.concat(rows_sw, ignore_index=True).sort_values(["t0", "canonical"]).reset_index(drop=True)
            yt = sdf["y_meta"].to_numpy(dtype=int)
            emp_cov = 100.0 * float(np.mean(np.where(yt == 1, sdf["in1"].to_numpy(), sdf["in0"].to_numpy())))
            # Attach exact size per trade key (canonical, t0)
            tr_copy = []
            sdf_key = {(str(r.canonical), pd.Timestamp(r.t0)): (float(r.sz_thr), float(r.sz_blk)) for r in sdf.itertuples(index=False)}
            for t in sub_tr_all:
                v_t, v_b = sdf_key[(t["canonical"], t["t0"])]
                tr_copy.append({**t, "_st": v_t, "_sb": v_b})
            _, ps_t1, _ = build_dual_clock_mtm_matrix(tr_copy, assets, "NY_1700", "1x", None, "_st", p_s, p_e_eff)
            _, ps_b1, _ = build_dual_clock_mtm_matrix(tr_copy, assets, "NY_1700", "1x", None, "_sb", p_s, p_e_eff)
            mt = _eval_variant(sdf, sdf["sz_thr"].to_numpy(dtype=np.float64), ps_t1, "1x", span_years=sw_years)
            mb = _eval_variant(sdf, sdf["sz_blk"].to_numpy(dtype=np.float64), ps_b1, "1x", span_years=sw_years)
            r_rec = sdf["net_r_recorded"].to_numpy(dtype=np.float64) * sdf["sz_thr"].to_numpy(dtype=np.float64)
            r_swp = sdf["net_r_swap"].to_numpy(dtype=np.float64) * sdf["sz_thr"].to_numpy(dtype=np.float64)
            act_t = sdf["sz_thr"].to_numpy(dtype=np.float64) > 0.0
            sweep_res[per_tag].append({
                "nominal_cov_pct": round(cov * 100.0, 1),
                "emp_cov_pct": round(emp_cov, 2),
                "n_total": int(len(sdf)),
                "n_conf1": int(sdf["cp"].sum()),
                "n_unc01": int(sdf["cu"].sum()),
                "n_block0": int(sdf["cn"].sum()),
                "throttle_05": {**mt, "pf_rec": _pf(r_rec[act_t]) if np.any(act_t) else 0.0, "pf_swap": _pf(r_swp[act_t]) if np.any(act_t) else 0.0},
                "hard_block_00": mb,
            })

    # Secondary quick ablation on P_BENCH_JPY (2022-2024 & 2025-2026)
    jpy_cfg = sealed["secondary_exposed_benchmark"]
    jpy_assets = list(jpy_cfg["assets"])
    jpy_top8 = list(jpy_cfg["locked_top8_features"])
    j_frames, j_ctx = [], {}
    for can in jpy_assets:
        ea, ca, _, _ = _build_asset_panel_mtm_since(can, "VOLBARS", "SMC_SWEEP_DISPLACEMENT", True, specs[can], macro_cache, pd.Timestamp("2026-12-31"))
        j_frames.append(ea); j_ctx[can] = ca; gc.collect()
    j_panel = pd.concat(j_frames, ignore_index=True).sort_values(["t0", "canonical"]).reset_index(drop=True)
    j_rows = []
    for bname, bs, be, per in all_blocks_def:
        b_s, b_e = pd.Timestamp(bs + " 00:00:00"), pd.Timestamp(be + " 23:59:59")
        ev_tr = j_panel[j_panel["t1"] < (b_s - pd.offsets.BDay(EMBARGO_BDAYS))].copy().reset_index(drop=True)
        ev_te = j_panel[(j_panel["t0"] >= b_s) & (j_panel["t0"] <= b_e)].copy().reset_index(drop=True)
        out = _fit_block_detailed("M2_BAGGED_ELASTICNET", "PLATT", ev_tr, ev_te, jpy_top8, j_ctx)
        sc = out["scores_oof"]; nc = len(sc)
        qh90 = float(np.quantile(sc, min(1.0, math.ceil((nc + 1) * 0.90) / float(nc))))
        pt = np.clip(out["p_te_cal"], 1e-6, 1.0 - 1e-6)
        in1 = (1.0 - pt) <= qh90; in0 = pt <= qh90
        emp = (~in0) & (~in1); in0[emp] = True; in1[emp] = True
        ev_te["period"] = per; ev_te["sz_base"] = out["sz_base"]
        ev_te["sz_conf90_05"] = apply_conformal_sizing(out["sz_base"], in0, in1, 0.50)
        ev_te["sz_raw"] = 1.0
        j_rows.append(ev_te)
    j_df = pd.concat(j_rows, ignore_index=True)
    jpy_ablation: dict[str, Any] = {}
    for per in ("2022_2024", "2025_2026"):
        sub = j_df[j_df["period"] == per]
        p_s, p_e = pd.Timestamp(sub["t0"].min()).normalize(), pd.Timestamp(sub["t1"].max()).normalize()
        cal = pd.date_range(p_s, p_e, freq="B")
        jpy_ablation[per] = {}
        for vn, sfc in (("RAW", "sz_raw"), ("M2_NoConf", "sz_base"), ("M2_Conf90_05", "sz_conf90_05")):
            w_r = sub["net_r_1x"].to_numpy() * sub[sfc].to_numpy()
            ds = pd.Series(w_r, index=pd.to_datetime(sub["t1"]).dt.normalize()).groupby(level=0).sum().reindex(cal, fill_value=0.0)
            jpy_ablation[per][vn] = _eval_variant(sub, sub[sfc].to_numpy(), ds, "1x")

    # Save continuous 2022-2026 equity & drawdown curves for Fig 4
    eq_rows = []
    for vn in ("RAW", "RAW_MATCHED_VOL", "M1_NoConf", "M1_Conf90_05"):
        comb = pd.concat([ser22[vn], ser25[vn]], axis=0).sort_index()
        cum = comb.cumsum()
        dd = cum - np.maximum.accumulate(np.concatenate([[0.0], cum.to_numpy()]))[1:]
        for dt_i, v_c, v_d in zip(comb.index, cum.to_numpy(), dd):
            eq_rows.append({"date": str(dt_i.date()), "variant": vn, "cum_r": round(float(v_c), 4), "dd_r": round(float(v_d), 4)})
    pd.DataFrame(eq_rows).to_csv(DATA_DIR / "exp1_equity_curves.csv", index=False)
    pd.DataFrame(rel_rows).to_csv(DATA_DIR / "exp1_reliability_preds.csv", index=False)

    # Save Fig 8 dual-clock prop twin curves (Normalized CPPI_100, Recorded Spread, 2025-2026)
    z3_tr = [t for t in trades_all if t["period"] == "2025_2026"]
    ew_blks = [(pd.Timestamp("2025-01-01"), pd.Timestamp("2026-12-31 23:59:59"), {a: 1.0 / len(assets) for a in assets})]
    cppi_100 = CPPISpec("CPPI_100", 0.0100, 0.15)
    twin_curves = []
    twin_meta = {}
    for acct in (PROP_ACCOUNTS[0], PROP_ACCOUNTS[1]):  # FTMO_SWING_10K (PRAGUE), PROP_SWAPFREE_10K (NY)
        tm, cv = _simulate_twin_curve(z3_tr, acct, cppi_100, "recorded", ew_blks, "norm_mult")
        twin_meta[acct.account_id] = tm
        twin_curves.extend(cv)
    pd.DataFrame(twin_curves).to_csv(DATA_DIR / "exp1_prop_twin_curves.csv", index=False)

    # Leave-One-Asset-Out (LOAO) concentration audit on 2025-2026 blind M1_Conf90_05 (1x)
    sub25_df = full_df[full_df["period"] == "2025_2026"].copy().reset_index(drop=True)
    full_r25 = float(np.sum(sub25_df["net_r_1x"].to_numpy(dtype=np.float64) * sub25_df["sz_conf90_05"].to_numpy(dtype=np.float64)))
    loao_rows: list[dict[str, Any]] = []
    for drop_can in ("EU50", "AUDNZD", "EURCHF", "NZDCAD", "UK100", "CADCHF"):
        rem = sub25_df[sub25_df["canonical"] != drop_can]
        sz_rem = rem["sz_conf90_05"].to_numpy(dtype=np.float64)
        r_rem = rem["net_r_1x"].to_numpy(dtype=np.float64) * sz_rem
        act_rem = sz_rem > 0.0
        n_act_rem = int(np.sum(act_rem))
        tot_rem = float(np.sum(r_rem))
        loao_rows.append({
            "dropped_asset": drop_can,
            "n_events_rem": int(len(rem)),
            "n_active_rem": n_act_rem,
            "wr_pct_rem": round(100.0 * float(np.mean(r_rem[act_rem] > 0.0)) if n_act_rem else 0.0, 2),
            "pf_1x_rem": _pf(r_rem[act_rem]) if n_act_rem else 0.0,
            "total_r_1x_rem": round(tot_rem, 2),
            "asset_contrib_r_1x": round(full_r25 - tot_rem, 2),
        })
    print("  [LOAO 2025-2026 Blind 1x]:", [(r["dropped_asset"], r["total_r_1x_rem"], r["pf_1x_rem"]) for r in loao_rows], flush=True)

    out_json = {
        "provenance": "2025-2026 M1_Conf90_05 is [PRE-REGISTERED BLIND] (verified vs stage3b); all other variants & sweep are [POST-HOC ABLATION / SENSITIVITY].",
        "virgin6_2022_2024": p22_res,
        "virgin6_2025_2026": p25_res,
        "blind_2025_2026_loao_1x": loao_rows,
        "conformal_coverage_sweep": sweep_res,
        "p_bench_jpy_ablation": jpy_ablation,
        "prop_twin_normalized_recorded": twin_meta,
    }
    (DATA_DIR / "exp1_conformal_ablation.json").write_text(json.dumps(out_json, indent=2) + "\n", encoding="utf-8")
    return out_json, sp_stats_map


# ==============================================================================
# EXPERIMENT 2: APPLES-TO-APPLES OUKHOUYA ET AL. (MAY 2026) REPLICATION (h=6h)
# ==============================================================================

def run_exp2_oukhouya(specs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    print("\n=== EXPERIMENT 2: EXACT APPLES-TO-APPLES OUKHOUYA (MAY 2026) XAUUSD H1 h=6h ===", flush=True)
    raw = _concat_time_parquets(V15_VAULT_DEV / "XAUUSD" / "H1.parquet", V15_VAULT_Z3 / "XAUUSD" / "H1.parquet")
    if "spread_median" not in raw.columns:
        raw["spread_median"] = 0.0
    raw = raw[raw["time"] >= pd.Timestamp("2019-10-01")].reset_index(drop=True)
    feat = extract_smc_primitives(raw, SMCConfig(), enforce_dev_lock=False)
    n = len(feat)

    o = feat["open"].to_numpy(dtype=np.float64)
    c = feat["close"].to_numpy(dtype=np.float64)
    atr = feat["atr14"].to_numpy(dtype=np.float64)
    sp_med = feat["spread_median"].to_numpy(dtype=np.float64)
    times = pd.to_datetime(feat["time"])
    utc_h = times.dt.hour.to_numpy()
    is_roll = feat["is_ny_rollover_blackout"].to_numpy(dtype=np.int8)
    ny_sess = get_ny_trading_day(times).to_numpy()

    bull_sig = ((feat["bull_sweep"] == 1) | (feat["fvg_bull_retest"] == 1) | (feat["bos_bull_eligible"] == 1) | (feat["choch_bull_eligible"] == 1)).to_numpy()
    bear_sig = ((feat["bear_sweep"] == 1) | (feat["fvg_bear_retest"] == 1) | (feat["bos_bear_eligible"] == 1) | (feat["choch_bear_eligible"] == 1)).to_numpy()
    disp_r = feat["disp_ratio"].to_numpy(dtype=np.float64)
    bos_age = _compute_bos_choch_age(feat["ms_break_eligible"].to_numpy(dtype=np.int8))
    f_fvg_b, f_fvg_s = feat["f_fvg_bull"].to_numpy(), feat["f_fvg_bear"].to_numpy()
    f_ob_b, f_ob_s = feat["f_ob_bull"].to_numpy(), feat["f_ob_bear"].to_numpy()
    ote_b, ote_s = feat["ote_bull"].to_numpy(), feat["ote_bear"].to_numpy()
    swp_b, swp_s = feat["sweep_ref_bull"].to_numpy(), feat["sweep_ref_bear"].to_numpy()
    h_arr, l_arr = feat["high"].to_numpy(), feat["low"].to_numpy()
    atr_rat = compute_atr_ratio(feat, 5, 20).to_numpy(dtype=np.float64)
    ret_1 = np.zeros(n); ret_1[1:] = (c[1:] - c[:-1]) / np.maximum(atr[1:], 1e-6)
    ret_6 = np.zeros(n); ret_6[6:] = (c[6:] - c[:-6]) / np.maximum(atr[6:], 1e-6)

    sp_xau = specs["XAUUSD"]
    usd_per_px = float(sp_xau["usd_per_1px_1lot"])  # 100.0
    floor_px = float(sp_xau["floor_sp_px"])          # $6.30 / 100 = 0.063
    comm_rt = float(sp_xau["comm_rt_usd_1lot"])      # $7.00
    point = float(sp_xau["point"])
    sw_l = float(sp_xau["swap_long_pts"])
    sw_s = float(sp_xau["swap_short_pts"])
    sw_3x = int(sp_xau["swap_3x_weekday"])

    rows = []
    i = 20
    while i < n - 7:
        if times.iloc[i] < DEV_START or not math.isfinite(atr[i]) or atr[i] <= 0.0:
            i += 1; continue
        b, s = bool(bull_sig[i]), bool(bear_sig[i])
        if b == s:
            i += 1; continue
        side = 1 if b else -1
        en_i, ex_i = i + 1, i + 6
        px_move = side * (c[ex_i] - o[en_i])
        gross_atr = px_move / atr[i]
        # Paper proxy: c = 0.010 ATR units (~$6/lot at $6/oz ATR), zero swap, static UTC 07-20
        net_paper = float(gross_atr - 0.010)
        # Exness real: max(raw_sp, $6.30) + $7.00 comm + overnight swap if crossing 17:00 NY
        raw_sp = float(sp_med[en_i]) if math.isfinite(sp_med[en_i]) else 0.0
        cost_usd = max(raw_sp, floor_px) * usd_per_px + comm_rt
        cost_atr = cost_usd / max(atr[i] * usd_per_px, 1e-9)
        nights = 0.0
        if ny_sess[ex_i] > ny_sess[en_i]:
            nights = _overnight_nights(times.iloc[en_i], times.iloc[ex_i], sw_3x)
            if nights == 0.0:
                wd = pd.Timestamp(ny_sess[en_i]).weekday()
                nights = 3.0 if wd == sw_3x else (1.0 if wd < 5 else 0.0)
        sw_pts = sw_l if side == 1 else sw_s
        sw_atr = (max(0.0, -sw_pts) * point * nights) / max(atr[i], 1e-9)
        net_real = float(gross_atr - cost_atr - sw_atr)

        sess_utc = 1.0 if (7 <= utc_h[i] <= 12) else (2.0 if (13 <= utc_h[i] <= 20) else 0.0)
        swp_ref = swp_b[i] if side == 1 else swp_s[i]
        swp_d = max(0.0, ((swp_ref - l_arr[i]) if side == 1 else (h_arr[i] - swp_ref)) / atr[i]) if math.isfinite(swp_ref) else 0.0

        rows.append({
            "t0": times.iloc[en_i], "t1": times.iloc[ex_i], "direction": side,
            "in_static_utc": int(7 <= utc_h[i] <= 20),
            "in_rollover": int(is_roll[i] == 1 or is_roll[en_i] == 1),
            "net_paper": net_paper, "net_real": net_real,
            "y_paper": int(net_paper > 0.0), "y_real": int(net_real > 0.0),
            "fvg_freshness_score": float(f_fvg_b[i] if side == 1 else f_fvg_s[i]),
            "ob_freshness_score": float(f_ob_b[i] if side == 1 else f_ob_s[i]),
            "in_ote_62_79": float(ote_b[i] if side == 1 else ote_s[i]),
            "displacement_ratio": float(disp_r[i]) if math.isfinite(disp_r[i]) else np.nan,
            "sweep_depth_atr": float(swp_d),
            "bos_choch_age": float(bos_age[i]) if math.isfinite(bos_age[i]) else np.nan,
            "session_id": sess_utc, "ret_1h": float(ret_1[i]), "ret_6h": float(ret_6[i]),
            "atr_ratio_5_20": float(atr_rat[i]) if math.isfinite(atr_rat[i]) else np.nan,
        })
        i += 6

    df = pd.DataFrame(rows)
    fcols = ["fvg_freshness_score", "ob_freshness_score", "in_ote_62_79", "displacement_ratio", "sweep_depth_atr", "bos_choch_age", "session_id", "direction", "ret_1h", "ret_6h", "atr_ratio_5_20"]
    quarters = pd.date_range("2020-07-01", "2026-10-01", freq="QS")
    periods = {
        "paper_dev_23_01_25_05": (pd.Timestamp("2023-01-01"), pd.Timestamp("2025-05-31 23:59:59")),
        "paper_ho_25_06_25_12": (pd.Timestamp("2025-06-01"), pd.Timestamp("2025-12-31 23:59:59")),
        "full_20_07_26_12": (pd.Timestamp("2020-07-01"), pd.Timestamp("2026-12-31 23:59:59")),
    }

    rep: dict[str, Any] = {
        "provenance": (
            "[POST-HOC REPLICATION] Ceteris Paribus matched-N replication of the fixed h=6h binary target "
            "and probability-forecasting layer from Oukhouya et al. (Informatica, May 2026) on XAUUSD H1 under "
            "direct calibrated EV sizing (demonstrating coin-flip forecast skill: Brier ~ 0.250, BSS ~ 0.000). "
            "Both PAPER_PROXY and EXNESS_REAL filter identically to (in_static_utc == 1 & in_rollover == 0); "
            "EXNESS_REAL_23H (in_rollover == 0 only) is stored separately for audit completeness."
        ),
        "n_total_raw_events": int(len(df)),
        "results": {},
    }
    cw_preds_save = []

    matched_mask = (df["in_static_utc"] == 1) & (df["in_rollover"] == 0)
    for reg_name, y_col, r_col, use_mask, save_preds in (
        ("PAPER_PROXY", "y_paper", "net_paper", matched_mask, True),
        ("EXNESS_REAL", "y_real", "net_real", matched_mask, True),
        ("EXNESS_REAL_23H", "y_real", "net_real", (df["in_rollover"] == 0), False),
    ):
        d_reg = df[use_mask].copy().reset_index(drop=True)
        out_rows = []
        for q_s in quarters:
            q_e = q_s + pd.DateOffset(months=3) - pd.Timedelta(seconds=1)
            ev_te = d_reg[(d_reg["t0"] >= q_s) & (d_reg["t0"] <= q_e)].copy().reset_index(drop=True)
            if len(ev_te) == 0:
                continue
            ev_tr = d_reg[d_reg["t1"] < (q_s - pd.Timedelta(days=1))].copy().reset_index(drop=True)
            if len(ev_tr) < 40:
                continue
            y_tr = ev_tr[y_col].to_numpy(dtype=int)
            if len(np.unique(y_tr)) < 2:
                continue
            r_tr = ev_tr[r_col].to_numpy(dtype=np.float64)
            mu_pos = float(np.mean(r_tr[r_tr > 0.0])) if np.any(r_tr > 0.0) else 0.5
            mu_neg = float(-np.mean(r_tr[r_tr < 0.0])) if np.any(r_tr < 0.0) else 0.5
            br = float(np.mean(y_tr))
            spw = float(np.sum(y_tr == 0)) / max(float(np.sum(y_tr == 1)), 1.0)

            imp = SimpleImputer(strategy="median", keep_empty_features=True)
            scl = StandardScaler()
            Xtr = scl.fit_transform(imp.fit_transform(ev_tr[fcols]))
            Xte = scl.transform(imp.transform(ev_te[fcols]))

            pkf = PurgedKFold(n_splits=4, embargo_bdays=1)
            splits = pkf.split(ev_tr["t0"], ev_tr["t1"])
            for mname in ("CW_XGB_ISO", "UNW_XGB_PLATT", "BAGGED_RF_CAL"):
                def _mk() -> Any:
                    if mname == "CW_XGB_ISO":
                        return XGBClassifier(n_estimators=120, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="logloss", n_jobs=1, random_state=RANDOM_SEED)
                    if mname == "UNW_XGB_PLATT":
                        return XGBClassifier(n_estimators=120, max_depth=2, learning_rate=0.03, subsample=0.7, colsample_bytree=0.7, min_child_weight=30, reg_lambda=5.0, scale_pos_weight=1.0, eval_metric="logloss", n_jobs=1, random_state=RANDOM_SEED)
                    return RandomForestClassifier(n_estimators=200, max_depth=3, min_weight_fraction_leaf=0.05, max_features="sqrt", max_samples=0.75, class_weight=None, n_jobs=1, random_state=RANDOM_SEED)

                oof = np.full(len(ev_tr), np.nan)
                for itr, iva in splits:
                    if len(np.unique(y_tr[itr])) < 2:
                        continue
                    mi = _mk(); mi.fit(Xtr[itr], y_tr[itr])
                    oof[iva] = np.clip(mi.predict_proba(Xtr[iva])[:, 1], 1e-4, 1.0 - 1e-4)
                mf = _mk(); mf.fit(Xtr, y_tr)
                pte_raw = np.clip(mf.predict_proba(Xte)[:, 1], 1e-4, 1.0 - 1e-4)
                val = np.isfinite(oof)
                if int(val.sum()) >= 20 and len(np.unique(y_tr[val])) == 2:
                    if mname == "CW_XGB_ISO":
                        iso = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip").fit(oof[val], y_tr[val])
                        p_cal = np.clip(iso.predict(pte_raw), 1e-4, 1.0 - 1e-4)
                    elif mname == "UNW_XGB_PLATT":
                        pl = LogisticRegression(C=10.0, solver="lbfgs", random_state=RANDOM_SEED).fit(logit(oof[val]).reshape(-1, 1), y_tr[val])
                        p_cal = np.clip(pl.predict_proba(logit(pte_raw).reshape(-1, 1))[:, 1], 1e-4, 1.0 - 1e-4)
                    else:
                        iso = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip").fit(oof[val], y_tr[val])
                        pl = LogisticRegression(C=10.0, solver="lbfgs", random_state=RANDOM_SEED).fit(logit(oof[val]).reshape(-1, 1), y_tr[val])
                        bi = float(brier_score_loss(y_tr[val], np.clip(iso.predict(oof[val]), 1e-4, 1.0 - 1e-4)))
                        bp = float(brier_score_loss(y_tr[val], np.clip(pl.predict_proba(logit(oof[val]).reshape(-1, 1))[:, 1], 1e-4, 1.0 - 1e-4)))
                        p_cal = np.clip(iso.predict(pte_raw), 1e-4, 1.0 - 1e-4) if bi < bp else np.clip(pl.predict_proba(logit(pte_raw).reshape(-1, 1))[:, 1], 1e-4, 1.0 - 1e-4)
                else:
                    p_cal = pte_raw
                w_ev = np.clip((p_cal * mu_pos - (1.0 - p_cal) * mu_neg) / max(mu_neg, 1e-4), 0.0, 1.0)
                ev_te[f"p_{mname}"] = p_cal
                ev_te[f"w_{mname}"] = w_ev
                if mname == "CW_XGB_ISO":
                    ev_te["p_raw_cw"] = pte_raw
            ev_te["base_rate"] = br
            out_rows.append(ev_te)

        pred_df = pd.concat(out_rows, ignore_index=True)
        if save_preds:
            for r in pred_df.itertuples(index=False):
                cw_preds_save.append({"regime": reg_name, "t0": str(r.t0), "y": int(getattr(r, y_col)), "p_cw_iso": float(r.p_CW_XGB_ISO), "p_cw_raw": float(r.p_raw_cw), "base_rate": float(r.base_rate)})

        rep["results"][reg_name] = {}
        for pname, (ps, pe) in periods.items():
            sub = pred_df[(pred_df["t0"] >= ps) & (pred_df["t0"] <= pe)]
            pe_eff = min(pe, pd.Timestamp(sub["t1"].max())) if len(sub) else pe
            cal = pd.date_range(ps.normalize(), pe_eff.normalize(), freq="B")
            rep["results"][reg_name][pname] = {}
            for mname in ("CW_XGB_ISO", "UNW_XGB_PLATT", "BAGGED_RF_CAL"):
                yv = sub[y_col].to_numpy(dtype=int)
                pv = np.clip(sub[f"p_{mname}"].to_numpy(dtype=np.float64), 1e-6, 1.0 - 1e-6)
                brv = np.clip(sub["base_rate"].to_numpy(dtype=np.float64), 1e-6, 1.0 - 1e-6)
                wv = sub[f"w_{mname}"].to_numpy(dtype=np.float64)
                ret_ev = sub[r_col].to_numpy(dtype=np.float64) * wv * 0.005  # 0.5% risk / 1 ATR move
                daily = pd.Series(ret_ev, index=pd.to_datetime(sub["t1"]).dt.normalize()).groupby(level=0).sum().reindex(cal, fill_value=0.0).to_numpy()
                st = _daily_stats(daily)
                es_var = float(np.quantile(-daily, 0.95))
                tail = -daily[-daily >= es_var]
                es95 = float(np.mean(tail)) if len(tail) else es_var
                bs_m = float(brier_score_loss(yv, pv))
                bs_b = float(brier_score_loss(yv, brv))
                rep["results"][reg_name][pname][mname] = {
                    "n": int(len(sub)), "n_active": int(np.sum(wv > 0)),
                    "ret_pct": round(100.0 * st["tot"], 2),
                    "sharpe": round(st["sr"], 3),
                    "max_dd_pct": round(100.0 * st["mdd"], 2),
                    "brier": round(bs_m, 4),
                    "bss": round(1.0 - bs_m / max(bs_b, 1e-12), 4),
                    "ece_pct": _ece(yv, pv, n_bins=10),
                    "es_095_pct": round(100.0 * es95, 3),
                }
        print(f"  [{reg_name}] PaperDev CW_XGB={rep['results'][reg_name]['paper_dev_23_01_25_05']['CW_XGB_ISO']} | Full={rep['results'][reg_name]['full_20_07_26_12']['CW_XGB_ISO']}", flush=True)

    # STRICT Ceteris Paribus N-matching assertion across ALL 3 windows & models
    for pname in periods:
        for mname in ("CW_XGB_ISO", "UNW_XGB_PLATT", "BAGGED_RF_CAL"):
            np_ = rep["results"]["PAPER_PROXY"][pname][mname]["n"]
            nr_ = rep["results"]["EXNESS_REAL"][pname][mname]["n"]
            if np_ != nr_:
                raise RuntimeError(f"EXP2 CETERIS PARIBUS N MISMATCH ({pname}, {mname}): PAPER_PROXY={np_} vs EXNESS_REAL={nr_}")
    print("  [PARITY OK] Exp 2 PAPER_PROXY and EXNESS_REAL have 100% identical N across all 3 windows!", flush=True)

    pd.DataFrame(cw_preds_save).to_csv(DATA_DIR / "exp2_cwxgb_preds.csv", index=False)
    (DATA_DIR / "exp2_oukhouya_replication.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return rep


# ==============================================================================
# EXPERIMENT 3: LEAVE-ONE-GROUP-OUT FEATURE ABLATION (vault_dev 2022-2024 ONLY)
# ==============================================================================

def run_exp3_logo() -> dict[str, Any]:
    print("\n=== EXPERIMENT 3: LEAVE-ONE-GROUP-OUT FEATURE ABLATION (2022-2024 DEV ONLY) ===", flush=True)
    track = [t for t in STAGE2_TRACKS if t["track_id"] == "TRACK_V_MSS_FVG_KZ_POOLED"][0]
    ev_df, contexts = build_track_panel(track)
    assert_zone3_locked(ev_df, "exp3_logo_panel")

    all_cols = list(BASE_FEATURE_COLS) + list(FOLD_LOCAL_COLS)
    groups = {
        "FULL_ALL": [],
        "MINUS_NEW_ALTDATA": list(ALTDATA_STATIONARY_COLS),
        "MINUS_SMC_PAPER": list(SMC_PAPER_COLS),
        "MINUS_V15_MACRO": list(V15_MACRO_STATIONARY_COLS),
        "MINUS_AFML_MICRO": list(AFML_MICRO_STATIC_COLS) + ["ffd_close"],
        "MINUS_CAUSAL_HMM": ["hmm_p_calm", "hmm_p_trend", "hmm_p_crisis"],
    }

    # Precompute fold-local dynamic features ONCE per rolling 6M block!
    emb = pd.offsets.BDay(EMBARGO_BDAYS)
    fold_cache = []
    for bs, be in ROLLING_6M_BLOCKS:
        b_s, b_e = pd.Timestamp(bs), pd.Timestamp(be)
        ev_te = ev_df[(ev_df["t0"] >= b_s) & (ev_df["t0"] <= b_e)].copy().reset_index(drop=True)
        ev_tr = ev_df[ev_df["t1"] < (b_s - emb)].copy().reset_index(drop=True)
        tr_dyn, te_dyn = _build_fold_local_dynamic_df(ev_tr, ev_te, contexts, need_ffd=True, need_hmm=True)
        fold_cache.append((ev_tr, ev_te, tr_dyn, te_dyn))

    oos_s, oos_e = pd.Timestamp("2022-01-01"), pd.Timestamp("2024-12-31")
    cal = pd.date_range(oos_s, oos_e, freq="B")
    results: dict[str, Any] = {}
    for gname, drop_list in groups.items():
        cols = [c for c in all_cols if c not in drop_list]
        parts = []
        for ev_tr, ev_te, tr_dyn, te_dyn in fold_cache:
            y_tr = ev_tr["y_meta"].to_numpy(dtype=int)
            u_tr, avg_u = compute_average_uniqueness(ev_tr["t0"], ev_tr["t1"])
            w_tr = compute_time_decay_weights(u_tr, c=0.50)
            p_be = compute_causal_p_be(ev_tr["net_r_1x"].to_numpy(dtype=np.float64))
            br = float(np.average(y_tr, weights=w_tr))
            Xtr_df = pd.concat([ev_tr[BASE_FEATURE_COLS].reset_index(drop=True), tr_dyn], axis=1)[cols]
            Xte_df = pd.concat([ev_te[BASE_FEATURE_COLS].reset_index(drop=True), te_dyn], axis=1)[cols]
            oof = np.full(len(ev_tr), np.nan)
            for itr, iva in PurgedKFold(n_splits=4, embargo_bdays=EMBARGO_BDAYS).split(ev_tr["t0"], ev_tr["t1"]):
                if len(np.unique(y_tr[itr])) < 2:
                    continue
                im = SimpleImputer(strategy="median", keep_empty_features=True); sc = StandardScaler()
                mi = _build_model("M1_BAGGED_RF", avg_u)
                mi.fit(sc.fit_transform(im.fit_transform(Xtr_df.iloc[itr])), y_tr[itr], sample_weight=w_tr[itr])
                oof[iva] = np.clip(mi.predict_proba(sc.transform(im.transform(Xtr_df.iloc[iva])))[:, 1], 1e-4, 1.0 - 1e-4)
            imf = SimpleImputer(strategy="median", keep_empty_features=True); scf = StandardScaler()
            mf = _build_model("M1_BAGGED_RF", avg_u)
            mf.fit(scf.fit_transform(imf.fit_transform(Xtr_df)), y_tr, sample_weight=w_tr)
            pte = np.clip(mf.predict_proba(scf.transform(imf.transform(Xte_df)))[:, 1], 1e-4, 1.0 - 1e-4)
            val = np.isfinite(oof)
            iso = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip").fit(oof[val], y_tr[val], sample_weight=w_tr[val])
            p_oof = np.clip(iso.predict(oof[val]), 1e-4, 1.0 - 1e-4)
            p_cal = np.clip(iso.predict(pte), 1e-4, 1.0 - 1e-4)
            sz = map_prob_to_bet_size(p_cal, p_be=p_be, sigma_p=float(np.std(p_oof)))
            ptmp = ev_te[["t1", "y_meta", "net_r_1x"]].copy()
            ptmp["p_cal"] = p_cal; ptmp["br"] = br; ptmp["sz"] = sz
            parts.append(ptmp)
        odf = pd.concat(parts, ignore_index=True)
        yt = odf["y_meta"].to_numpy(dtype=int)
        pc = np.clip(odf["p_cal"].to_numpy(), 1e-6, 1.0 - 1e-6)
        pb = np.clip(odf["br"].to_numpy(), 1e-6, 1.0 - 1e-6)
        sz = odf["sz"].to_numpy()
        act = sz > 0.0
        rw = odf["net_r_1x"].to_numpy() * sz
        ds = pd.Series(rw, index=pd.to_datetime(odf["t1"]).dt.normalize()).groupby(level=0).sum().reindex(cal, fill_value=0.0).to_numpy()
        st = _daily_stats(ds)
        ll = float(log_loss(yt, pc, labels=[0, 1]))
        bss = float(1.0 - brier_score_loss(yt, pc) / max(brier_score_loss(yt, pb), 1e-12))
        results[gname] = {
            "n_features": len(cols),
            "log_loss": round(ll, 5),
            "bss": round(bss, 5),
            "ece_pct": _ece(yt, pc, n_bins=10),
            "pf_1x": _pf(rw[act]) if np.any(act) else 0.0,
            "total_r_1x": round(float(np.sum(rw)), 2),
            "sharpe_1x": round(st["sr"], 3),
            "max_dd_r": round(st["mdd"], 2),
        }

    base = results["FULL_ALL"]
    for gname, gm in results.items():
        gm["delta_log_loss"] = round(gm["log_loss"] - base["log_loss"], 5)
        gm["delta_bss"] = round(gm["bss"] - base["bss"], 5)
        gm["delta_ece_pct"] = round(gm["ece_pct"] - base["ece_pct"], 2)
        gm["delta_pf"] = round(gm["pf_1x"] - base["pf_1x"], 3)
        gm["delta_sharpe"] = round(gm["sharpe_1x"] - base["sharpe_1x"], 3)
        gm["delta_max_dd_r"] = round(gm["max_dd_r"] - base["max_dd_r"], 2)
        print(f"  [{gname:18s}] n={gm['n_features']:2d} LL={gm['log_loss']:.4f} BSS={gm['bss']:+.4f} (dBSS={gm['delta_bss']:+.4f}) Sh={gm['sharpe_1x']:+.3f} (dSh={gm['delta_sharpe']:+.3f})", flush=True)

    # Include Stage 2 Top-8 VI/ONC/CFI clusters for Fig 7a
    s2 = json.loads((REPORTS_DIR / "stage2_v18_meta_conformal.json").read_text(encoding="utf-8"))
    s2_v6 = [t for t in s2["tracks"] if t["track_id"] == "TRACK_V_MSS_FVG_KZ_POOLED"][0]
    top8_info = []
    for feat in s2_v6["selected_features"]:
        cfi_val = 0.0
        for cl in s2_v6["cfi_clusters"]:
            if feat in cl["features"]:
                cfi_val = float(cl["mean_cfi"]); break
        cat = "NEW_ALTDATA" if feat in ALTDATA_STATIONARY_COLS else ("SMC_PAPER" if feat in SMC_PAPER_COLS else ("V15_MACRO" if feat in V15_MACRO_STATIONARY_COLS else ("CAUSAL_HMM" if feat.startswith("hmm_") else "AFML_MICRO")))
        top8_info.append({"feature": feat, "category": cat, "cluster_mean_cfi": cfi_val})

    out = {"provenance": "[POST-HOC ABLATION] Strictly vault_dev (2022-2024, zero Zone 3 access) on TRACK_V_MSS_FVG_KZ_POOLED M1_BAGGED_RF+Isotonic.", "groups": results, "stage2_top8_cfi": top8_info}
    (DATA_DIR / "exp3_logo_feature_ablation.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


# ==============================================================================
# EXPERIMENT 4: DST KILL-ZONES & REAL TICK-VOLUME BARS FORMAL SIGNIFICANCE
# ==============================================================================

def run_exp4_stats(specs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    print("\n=== EXPERIMENT 4: DST KILL-ZONES & TICK-VOLUME BARS SIGNIFICANCE (2020-2024 DEV ONLY) ===", flush=True)
    cal = pd.date_range("2020-01-01", "2024-12-31", freq="B")
    virgin6 = ["UK100", "EU50", "AUDNZD", "EURCHF", "NZDCAD", "CADCHF"]

    def _paired_daily_series(
        tr_treat: list[pd.DataFrame],
        tr_ctrl: list[pd.DataFrame],
        base_cal: pd.DatetimeIndex,
    ) -> tuple[pd.Series, pd.Series]:
        """Group both trade lists on NY rollover trading day WITHOUT dropping Sat/Sun sessions."""
        def _grp(tr_list: list[pd.DataFrame]) -> tuple[pd.Series, float]:
            non_empty = [t for t in tr_list if len(t) > 0]
            if not non_empty:
                return pd.Series(dtype=np.float64), 0.0
            comb = pd.concat(non_empty, ignore_index=True)
            vals = comb["r_1x"].to_numpy(dtype=np.float64)
            ny_dt = pd.to_datetime(get_ny_trading_day(comb["exit_time"]))
            return pd.Series(vals, index=ny_dt).groupby(level=0).sum(), float(np.sum(vals))

        gt, raw_t = _grp(tr_treat)
        gc_s, raw_c = _grp(tr_ctrl)
        common_idx = base_cal.union(gt.index).union(gc_s.index).sort_values()
        st = gt.reindex(common_idx, fill_value=0.0).astype(np.float64)
        sc = gc_s.reindex(common_idx, fill_value=0.0).astype(np.float64)
        if abs(float(st.sum()) - raw_t) >= 1e-9 or abs(float(sc.sum()) - raw_c) >= 1e-9:
            raise RuntimeError(
                f"EXP4 TELESCOPING FAIL: treat=({st.sum():.12f} vs {raw_t:.12f}) ctrl=({sc.sum():.12f} vs {raw_c:.12f})"
            )
        return st, sc

    s0_pooled = json.loads((REPORTS_DIR / "stage0_v18_smc_diagnostic.json").read_text(encoding="utf-8"))["pooled_summary"]
    stage0_key_map = {
        ("MSS_FVG", True): "T3_SMC_MSS_FVG_KZ",
        ("MSS_FVG", False): "T4_SMC_MSS_FVG_24H",
        ("SWEEP_DISP", True): "T1_SMC_SWEEP_DISP_KZ",
        ("SWEEP_DISP", False): "T2_SMC_SWEEP_DISP_24H",
    }

    kz_tests: dict[str, Any] = {}
    kz_series_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for strat_lbl, strat_id in (("MSS_FVG", "SMC_MSS_FVG_RETEST"), ("SWEEP_DISP", "SMC_SWEEP_DISPLACEMENT")):
        t_kz, t_24 = [], []
        for can in virgin6:
            raw = load_dev_ohlc(can, "H4")
            if raw["time"].min() < pd.Timestamp("2019-06-01"):
                raw = raw[raw["time"] >= pd.Timestamp("2019-10-01")].reset_index(drop=True)
            ft = extract_smc_primitives(raw, SMCConfig())
            t_kz.append(_simulate_smc_trades(ft, specs[can], strat_id, True, DEV_START))
            t_24.append(_simulate_smc_trades(ft, specs[can], strat_id, False, DEV_START))
        sk, s2 = _paired_daily_series(t_kz, t_24, cal)
        kz_series_cache[strat_lbl] = (sk.to_numpy(), s2.to_numpy())
        ref_kz = float(s0_pooled[stage0_key_map[(strat_lbl, True)]]["virgin_6"]["1x"]["total_r"])
        ref_24 = float(s0_pooled[stage0_key_map[(strat_lbl, False)]]["virgin_6"]["1x"]["total_r"])
        if abs(float(sk.sum()) - ref_kz) > 0.01 or abs(float(s2.sum()) - ref_24) > 0.01:
            raise RuntimeError(
                f"EXP4 STAGE0 PARITY FAIL ({strat_lbl}): kz=({sk.sum():.2f} vs {ref_kz:.2f}), 24h=({s2.sum():.2f} vs {ref_24:.2f})"
            )
        bt = paired_block_bootstrap_daily(sk.to_numpy(), s2.to_numpy())
        kz_tests[strat_lbl] = {
            "total_r_kz": round(float(sk.sum()), 2),
            "total_r_24h": round(float(s2.sum()), 2),
            "lift_r": round(float(sk.sum() - s2.sum()), 2),
            "sharpe_kz": round(_daily_stats(sk.to_numpy())["sr"], 3),
            "sharpe_24h": round(_daily_stats(s2.to_numpy())["sr"], 3),
            "n_common_sessions": int(len(sk)),
            "stage0_ref_kz": ref_kz,
            "stage0_ref_24h": ref_24,
            "bootstrap": bt,
        }
        print(f"  [KZ vs 24H {strat_lbl}] kz={sk.sum():+.2f}R (ref={ref_kz:+.2f}) 24h={s2.sum():+.2f}R (ref={ref_24:+.2f}) lift={kz_tests[strat_lbl]['lift_r']:+.2f}R p_tot={bt['delta_total_r']['p_value']:.4f} p_sr={bt['delta_sharpe']['p_value']:.4f}", flush=True)

    # Exact 10 eligible Tick-Volume Bars assets (JB red >= 35%; EURUSD excluded: tick_volume=0!)
    vb_assets = [u["canonical"] for u in V18_UNIVERSE if u["volbars_eligible"]]
    vb_rows = []
    vb_kz_pool, tb_kz_pool, vb_24_pool, tb_24_pool = [], [], [], []
    for can in vb_assets:
        tf_tb = "H1" if can in ("XAUUSD", "US500", "USTEC", "US30") else "H4"
        raw_tb = load_dev_ohlc(can, tf_tb)
        if raw_tb["time"].min() < pd.Timestamp("2019-06-01"):
            raw_tb = raw_tb[raw_tb["time"] >= pd.Timestamp("2019-10-01")].reset_index(drop=True)
        ft_tb = extract_smc_primitives(raw_tb, SMCConfig())
        ft_vb = extract_smc_primitives(load_dev_volbars(can, allow_real_tick_vol=True), SMCConfig())
        tk_vb = _simulate_smc_trades(ft_vb, specs[can], "SMC_SWEEP_DISPLACEMENT", True, DEV_START)
        tk_tb = _simulate_smc_trades(ft_tb, specs[can], "SMC_SWEEP_DISPLACEMENT", True, DEV_START)
        t2_vb = _simulate_smc_trades(ft_vb, specs[can], "SMC_SWEEP_DISPLACEMENT", False, DEV_START)
        t2_tb = _simulate_smc_trades(ft_tb, specs[can], "SMC_SWEEP_DISPLACEMENT", False, DEV_START)
        vb_kz_pool.append(tk_vb); tb_kz_pool.append(tk_tb)
        vb_24_pool.append(t2_vb); tb_24_pool.append(t2_tb)
        skv, skt = _paired_daily_series([tk_vb], [tk_tb], cal)
        s2v, s2t = _paired_daily_series([t2_vb], [t2_tb], cal)
        vb_rows.append({
            "asset": can, "tb_tf": tf_tb,
            "vb_kz_r": round(float(skv.sum()), 2), "tb_kz_r": round(float(skt.sum()), 2),
            "delta_kz_r": round(float(skv.sum() - skt.sum()), 2),
            "vb_24h_r": round(float(s2v.sum()), 2), "tb_24h_r": round(float(s2t.sum()), 2),
            "delta_24h_r": round(float(s2v.sum() - s2t.sum()), 2),
            "p_kz_delta_r": paired_block_bootstrap_daily(skv.to_numpy(), skt.to_numpy(), n_boot=2000)["delta_total_r"]["p_value"],
            "p_24h_delta_r": paired_block_bootstrap_daily(s2v.to_numpy(), s2t.to_numpy(), n_boot=2000)["delta_total_r"]["p_value"],
        })

    svk, stk = _paired_daily_series(vb_kz_pool, tb_kz_pool, cal)
    sv2, st2 = _paired_daily_series(vb_24_pool, tb_24_pool, cal)
    bt_vb_kz = paired_block_bootstrap_daily(svk.to_numpy(), stk.to_numpy())
    bt_vb_24 = paired_block_bootstrap_daily(sv2.to_numpy(), st2.to_numpy())

    # Holm-Bonferroni (1979) FWER adjustment across the 4-test delta_total_r family
    raw_p_family = {
        "MSS_FVG": kz_tests["MSS_FVG"]["bootstrap"]["delta_total_r"]["p_value"],
        "SWEEP_DISP": kz_tests["SWEEP_DISP"]["bootstrap"]["delta_total_r"]["p_value"],
        "volbars_pooled_24h": bt_vb_24["delta_total_r"]["p_value"],
        "volbars_pooled_kz": bt_vb_kz["delta_total_r"]["p_value"],
    }
    holm_p = _holm_bonferroni(raw_p_family)
    kz_tests["MSS_FVG"]["p_holm_delta_r"] = holm_p["MSS_FVG"]
    kz_tests["SWEEP_DISP"]["p_holm_delta_r"] = holm_p["SWEEP_DISP"]

    # Block-length sensitivity (block = 5, 10, 20; B = 5,000) on primary Exp 4 tests
    exp4_block_sens: dict[str, dict[str, dict[str, float]]] = {}
    for label, (arr_a, arr_b) in (
        ("MSS_FVG_KZ_vs_24H", kz_series_cache["MSS_FVG"]),
        ("VB_vs_TB_24H", (sv2.to_numpy(), st2.to_numpy())),
    ):
        exp4_block_sens[label] = {}
        for blk in (5, 10, 20):
            db_b = paired_block_bootstrap_daily(arr_a, arr_b, n_boot=BOOT_B, block=blk)
            exp4_block_sens[label][f"block_{blk}"] = {
                "p_delta_total_r": db_b["delta_total_r"]["p_value"],
                "p_delta_sharpe": db_b["delta_sharpe"]["p_value"],
                "p_delta_max_dd_r": db_b["delta_max_dd_r"]["p_value"],
            }

    out = {
        "provenance": "[POST-HOC STATISTICAL AUDIT] Strictly vault_dev (2020-2024, zero Zone 3 access). EURUSD excluded (tick_volume=0).",
        "killzone_vs_24h_virgin6": kz_tests,
        "volbars_vs_timebars_10_assets": vb_rows,
        "volbars_pooled_kz": {"vb_r": round(float(svk.sum()), 2), "tb_r": round(float(stk.sum()), 2), "lift_r": round(float(svk.sum() - stk.sum()), 2), "p_holm_delta_r": holm_p["volbars_pooled_kz"], "bootstrap": bt_vb_kz},
        "volbars_pooled_24h": {"vb_r": round(float(sv2.sum()), 2), "tb_r": round(float(st2.sum()), 2), "lift_r": round(float(sv2.sum() - st2.sum()), 2), "p_holm_delta_r": holm_p["volbars_pooled_24h"], "bootstrap": bt_vb_24},
        "holm_bonferroni_4test_delta_r": holm_p,
        "block_sensitivity": exp4_block_sens,
    }
    print(f"  [EXP4 HOLM-BONFERRONI 4-TEST]: {holm_p}", flush=True)
    print(f"  [EXP4 BLOCK SENSITIVITY]: {exp4_block_sens}", flush=True)
    print(f"  [VB vs TB 10-asset KZ] lift={out['volbars_pooled_kz']['lift_r']:+.2f}R p={out['volbars_pooled_kz']['bootstrap']['delta_total_r']['p_value']:.4f}", flush=True)
    (DATA_DIR / "exp4_killzone_volbars_stats.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


# ==============================================================================
# EXPERIMENT 5: 3x3 SMC CONFIGURABLE_DEFAULT SENSITIVITY (2020-2024 DEV ONLY)
# ==============================================================================

def run_exp5_smc_sensitivity(specs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    print("\n=== EXPERIMENT 5: 3x3 SMC SENSITIVITY HEATMAP (2020-2024 DEV ONLY) ===", flush=True)
    virgin6 = ["UK100", "EU50", "AUDNZD", "EURCHF", "NZDCAD", "CADCHF"]
    raw_cache = {}
    for can in virgin6:
        r = load_dev_ohlc(can, "H4")
        if r["time"].min() < pd.Timestamp("2019-06-01"):
            r = r[r["time"] >= pd.Timestamp("2019-10-01")].reset_index(drop=True)
        raw_cache[can] = r

    lr_grid = (2, 3, 5)
    gap_grid = (0.15, 0.25, 0.40)
    cells = []
    for lr in lr_grid:
        for mg in gap_grid:
            cfg = SMCConfig(pivot_left=lr, pivot_right=lr, fvg_min_atr=mg)
            trs = []
            for can in virgin6:
                ft = extract_smc_primitives(raw_cache[can], cfg)
                assert_zone3_locked(ft, f"exp5_{can}")
                t = _simulate_smc_trades(ft, specs[can], "SMC_MSS_FVG_RETEST", True, DEV_START)
                if len(t):
                    trs.append(t)
            comb = pd.concat(trs, ignore_index=True)
            r1 = comb["r_1x"].to_numpy(dtype=np.float64)
            rs = comb["r_swap"].to_numpy(dtype=np.float64)
            cell = {
                "pivot_lr": lr, "fvg_min_atr": mg, "is_default": (lr == 3 and abs(mg - 0.25) < 1e-9),
                "n": int(len(r1)), "wr_pct": round(100.0 * float(np.mean(r1 > 0.0)), 1),
                "pf_1x": _pf(r1), "total_r_1x": round(float(np.sum(r1)), 2),
                "pf_swap": _pf(rs), "total_r_swap": round(float(np.sum(rs)), 2),
            }
            cells.append(cell)
            print(f"  (L=R={lr}, gap={mg:.2f}) N={cell['n']} PF_1x={cell['pf_1x']} R_1x={cell['total_r_1x']:+.2f} PF_sw={cell['pf_swap']}", flush=True)
            if cell["is_default"]:
                if cell["n"] != 761 or abs(cell["pf_1x"] - 1.072) > 1e-3:
                    raise RuntimeError(f"EXP5 center cell mismatch vs Stage 0 T3 (N=761, PF=1.072): {cell}")

    out = {"provenance": "[POST-HOC SENSITIVITY] Strictly vault_dev (2020-2024, zero Zone 3 access) on VIRGIN 6 H4 MSS/FVG Kill-Zone RAW.", "lr_grid": list(lr_grid), "gap_grid": list(gap_grid), "cells": cells}
    (DATA_DIR / "exp5_smc_sensitivity_grid.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


# ==============================================================================
# EXPERIMENT 6: LIMITATIONS, SPREAD COVERAGE & PARAMETER PROVENANCE
# ==============================================================================

def run_exp6_limitations(specs: dict[str, dict[str, Any]], sp_stats_v6: dict[str, dict[str, Any]]) -> dict[str, Any]:
    print("\n=== EXPERIMENT 6: DATA LIMITATIONS, SPREAD COVERAGE & PROVENANCE ===", flush=True)
    s0 = json.loads((REPORTS_DIR / "stage0_v18_smc_diagnostic.json").read_text(encoding="utf-8"))["cost_audit"]
    # Compute Z3 spread stats cleanly for all 9 audited assets (independent of Exp 1 cache)
    extra_stats: dict[str, dict[str, Any]] = dict(sp_stats_v6)
    from v18_config import NY_TZ, utc_naive_to_tz
    for can, clk, is_v16 in (
        ("UK100", "H4", True), ("EU50", "H4", True), ("AUDNZD", "H4", True),
        ("EURCHF", "H4", True), ("NZDCAD", "H4", True), ("CADCHF", "H4", True),
        ("USDJPY", "M30", False), ("GBPJPY", "M30", False), ("XAUUSD", "H1", False),
    ):
        if can in extra_stats:
            continue
        p_d = (V16_VAULT_DEV if is_v16 else V15_VAULT_DEV) / can / f"{clk}.parquet"
        p_z = (V16_VAULT_Z3 if is_v16 else V15_VAULT_Z3) / can / f"{clk}.parquet"
        raw = _concat_time_parquets(p_d, p_z)
        ny = pd.to_datetime(raw["time"])
        ny_t = utc_naive_to_tz(ny, NY_TZ)
        hhmm = (ny_t.dt.hour * 100 + ny_t.dt.minute).to_numpy()
        is_r = (hhmm >= 1650) & (hhmm <= 1715)
        zm = (ny >= ZONE3_LOCK_UTC).to_numpy()
        sp = raw["spread_median"].to_numpy(dtype=np.float64)[zm]
        rm = is_r[zm]
        nz = np.isfinite(sp) & (sp > 0.0)
        upx = float(specs[can]["usd_per_1px_1lot"])
        n_roll_nz = int(np.sum(nz & rm))
        audit_tf = "M30 (VB)" if (can in ("USDJPY", "GBPJPY") and clk == "M30") else clk
        extra_stats[can] = {
            "spread_audit_tf": audit_tf,
            "z3_bars": int(np.sum(zm)),
            "n_roll_bars_z3": n_roll_nz,
            "pct_nonzero_z3": round(100.0 * float(np.mean(nz)) if len(nz) else 0.0, 2),
            "med_norm_usd": round(float(np.median(sp[nz & (~rm)]) * upx) if np.any(nz & (~rm)) else 0.0, 3),
            "p90_norm_usd": round(float(np.quantile(sp[nz & (~rm)], 0.90) * upx) if np.any(nz & (~rm)) else 0.0, 3),
            "med_roll_usd": round(float(np.median(sp[nz & rm]) * upx), 3) if n_roll_nz > 0 else None,
            "p90_roll_usd": round(float(np.quantile(sp[nz & rm], 0.90) * upx), 3) if n_roll_nz > 0 else None,
            "floor_sp_usd": round(float(specs[can]["floor_sp_px"]) * upx, 3),
            "comm_rt_usd": round(float(specs[can]["comm_rt_usd_1lot"]), 2),
        }

    assets_tbl = []
    for can in ("UK100", "EU50", "AUDNZD", "EURCHF", "NZDCAD", "CADCHF", "USDJPY", "GBPJPY", "XAUUSD"):
        c0 = s0[can]
        ss = extra_stats[can]
        assets_tbl.append({
            "asset": can,
            "virgin_status": c0["virgin_status"],
            "selected_tf": c0["selected_tf"],
            "c2a_h1_pct": c0["c2a_H1_pct"],
            "c2a_h4_pct": c0["c2a_H4_pct"],
            "cost_flag": c0["cost_flag"],
            **ss,
        })

    provenance_params = [
        {"param": "Liquidity Sweep rule", "value": "H_t>S^hi & C_t<S^hi (sym. bull)", "badge": "VERIFIED_FROM_PAPER"},
        {"param": "BOS/CHoCH confirmation lag", "value": "1 bar (I_{BOS,t+1} <- I_{BOS,t})", "badge": "VERIFIED_FROM_PAPER"},
        {"param": "FVG 3-bar rule & decay eq.", "value": "exp(-la*a_t)*exp(-ld*d_t)", "badge": "VERIFIED_FROM_PAPER"},
        {"param": "OTE retracement zone", "value": "[0.62, 0.79] of dealing range", "badge": "VERIFIED_FROM_PAPER"},
        {"param": "CVaR confidence & turnover", "value": "alpha=0.95, T_max=0.75", "badge": "VERIFIED_FROM_PAPER"},
        {"param": "Swing pivot window (L, R)", "value": "L=3, R=3 (swept in Exp 5)", "badge": "CONFIGURABLE_DEFAULT"},
        {"param": "FVG minimum gap size", "value": "0.25 * ATR_14 (swept in Exp 5)", "badge": "CONFIGURABLE_DEFAULT"},
        {"param": "OB displacement tau / lookback", "value": "tau=1.0, lookback=6 bars", "badge": "CONFIGURABLE_DEFAULT"},
        {"param": "Freshness decay (la, ld, eta)", "value": "1/24 per hr, 0.50 per ATR", "badge": "CONFIGURABLE_DEFAULT"},
        {"param": "EURUSD volbar inclusion", "value": "Excluded (v14 tick_volume=0)", "badge": "DATA_LIMITATION"},
    ]

    out = {"provenance": "[AUDIT SUMMARY] Transparent cost, spread-coverage, and parameter provenance disclosure.", "assets": assets_tbl, "parameters": provenance_params}
    (DATA_DIR / "exp6_limitations_cost_audit.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    seal = _check_seal_intact()
    print(f"[SEAL INTACT] {seal}", flush=True)
    specs = load_asset_specs()
    macro_cache = load_full_altdata_macro_cache()
    peak_ram = get_rss_mb()

    # Always recompute ALL 6 experiments cleanly (zero stale-cache skip!)
    _, sp_v6 = run_exp1(specs, macro_cache); peak_ram = max(peak_ram, get_rss_mb()); gc.collect()
    run_exp2_oukhouya(specs); peak_ram = max(peak_ram, get_rss_mb()); gc.collect()
    run_exp3_logo(); peak_ram = max(peak_ram, get_rss_mb()); gc.collect()
    run_exp4_stats(specs); peak_ram = max(peak_ram, get_rss_mb()); gc.collect()
    run_exp5_smc_sensitivity(specs); peak_ram = max(peak_ram, get_rss_mb()); gc.collect()
    run_exp6_limitations(specs, sp_v6); peak_ram = max(peak_ram, get_rss_mb()); gc.collect()

    _check_seal_intact()
    meta = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "original_sha256_seal_verified": seal,
        "peak_ram_mb": round(peak_ram, 2),
        "experiments_completed": ["exp1", "exp2", "exp3", "exp4", "exp5", "exp6"],
    }
    (DATA_DIR / "paper_experiments_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== ALL 6 PAPER EXPERIMENTS COMPLETE | Peak RAM={peak_ram:.2f} MB | SEAL INTACT ===", flush=True)


if __name__ == "__main__":
    main()
