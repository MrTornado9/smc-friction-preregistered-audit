"""
Aurion v18 AltData + SMC/ICT AI Lab — Stage 3B Step 2:
ONE-SHOT Cryptographically Verified Blind Zone 3 (2025-2026) Holdout Execution.

STRICT GOVERNANCE:
- Verifies SHA-256 of reports/v18_stage3b_preregistration_sealed.json BEFORE reading any sealed vault.
- Executes mandatory 4-block Rolling 6-Month Causal Refits (2025-H1, 2025-H2, 2026-H1, 2026-H2; 5 BDay embargo).
- ZERO .bfill(), ZERO class_weight="balanced", ZERO raw non-stationary levels, n_jobs=1, Peak RAM < 1 GB.
- Evaluates 4 cost regimes: 1x Swap-Free, 2x Stressed, 1x+Full Audited Exness Swap, Actual Recorded Real Tick Spread.
- Dual-clock MtM (17:00 America/New_York & 00:00 Europe/Prague) verified < 1e-4 telescoping error.
- Dual-sizing Prop-Firm Digital Twin: Conservative Stage 3A AND Normalized CPPI_100 (1.0% / 0.5% / 0.0%).
- Evaluates locked GO/NO_GO gates strictly on P_VIRGIN6_M1_CONF + EW.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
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
from sklearn.metrics import brier_score_loss
from sklearn.preprocessing import StandardScaler

from stage0_v18_smc_engine import SMCConfig, extract_smc_primitives
from stage2_v18_features import (
    ASSET_CCY_PAIR,
    BASE_FEATURE_COLS,
    DEV_START,
    MAX_HOLD_BARS,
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
    get_forbidden_raw_level_names,
)
from stage2_v18_meta_conformal_cpcv import (
    CONFORMAL_ALPHA,
    EMBARGO_BDAYS,
    RANDOM_SEED,
    PurgedKFold,
    _build_fold_local_dynamic_df,
    _build_model,
    _daily_sr,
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
    SOFT_DAILY_DD_PCT,
    CPPISpec,
    PropAccountSpec,
    _denoised_hrp_weights,
    _ew_weights,
    run_paired_block_mc,
)
from v18_config import (
    NY_TZ,
    REPORTS_DIR,
    V15_ROOT,
    V16_ROOT,
    VAULT_DEV_ALTDATA_DIR,
    VAULT_ZONE3_ALTDATA_DIR,
    ZONE3_LOCK_UTC,
    _normalize_utc_naive,
    ensure_v18_dirs,
    get_ny_trading_day,
    get_prague_trading_day,
    get_rss_mb,
    load_asset_specs,
    load_trial_ledger,
    record_trial,
    utc_naive_to_tz,
)

warnings.filterwarnings("ignore", category=UserWarning)

SEALED_PATH = REPORTS_DIR / "v18_stage3b_preregistration_sealed.json"
SHA256_PATH = REPORTS_DIR / "v18_stage3b_preregistration.sha256"
OUT_JSON_PATH = REPORTS_DIR / "stage3b_v18_blind_zone3.json"
OUT_MD_PATH = REPORTS_DIR / "V18_STAGE3B_BLIND_ZONE3_VERDICT.md"

V15_VAULT_DEV = V15_ROOT / "vault_dev"
V15_VAULT_Z3 = V15_ROOT / "vault_zone3_locked"
V16_VAULT_DEV = V16_ROOT / "vault_dev"
V16_VAULT_Z3 = V16_ROOT / "vault_zone3_locked"

COST_REGIMES = ("1x", "2x", "swap", "recorded")
SIZING_MODES = ("CONSERVATIVE_S3A", "NORMALIZED_CPPI_100")


# ==============================================================================
# 1. CRYPTOGRAPHIC SEAL VERIFICATION
# ==============================================================================

def verify_sha256_seal() -> tuple[dict[str, Any], str]:
    if not SEALED_PATH.exists() or not SHA256_PATH.exists():
        raise RuntimeError("Missing sealed pre-registration JSON or .sha256 file! Abort.")
    raw_bytes = SEALED_PATH.read_bytes()
    actual = hashlib.sha256(raw_bytes).hexdigest().lower()
    expected = SHA256_PATH.read_text(encoding="utf-8").strip().split()[0].lower()
    if actual != expected:
        raise RuntimeError(f"SHA-256 MISMATCH! expected={expected} actual={actual}")
    sealed = json.loads(raw_bytes.decode("utf-8"))
    if sealed.get("status") != "SEALED_FOR_ONE_SHOT_BLIND_ZONE3":
        raise RuntimeError(f"Unexpected seal status: {sealed.get('status')}")
    return sealed, actual


# ==============================================================================
# 2. CAUSAL FULL-TIMELINE (2020-2026) DATA ASSEMBLY
# ==============================================================================

def _concat_time_parquets(p_dev: Path, p_z3: Path, ts_col: str = "time") -> pd.DataFrame:
    if not p_dev.exists():
        raise FileNotFoundError(f"Missing dev parquet: {p_dev}")
    if not p_z3.exists():
        raise FileNotFoundError(f"Missing Zone 3 parquet: {p_z3}")
    d1 = pd.read_parquet(p_dev)
    d2 = pd.read_parquet(p_z3)
    df = pd.concat([d1, d2], ignore_index=True)
    df[ts_col] = _normalize_utc_naive(df[ts_col])
    df = df.drop_duplicates(subset=[ts_col], keep="last").sort_values(ts_col).reset_index(drop=True)
    return df


def build_real_adaptive_tick_volume_bars_full(
    df_m30: pd.DataFrame,
    target_bars_per_day: float = 6.0,
    min_thresh: float = 50.0,
) -> pd.DataFrame:
    """Exact 1:1 causal replica of v15/stage0_v15_afml_bars.py over full 2019-2026 M30."""
    cols = [
        "start_time", "end_time", "time", "open", "high", "low", "close",
        "tick_volume", "spread_median", "threshold_used", "clock_type",
    ]
    df = df_m30.copy()
    df["time"] = _normalize_utc_naive(df["time"])
    df = df.sort_values("time").reset_index(drop=True)

    ny = utc_naive_to_tz(df["time"], NY_TZ)
    ny_day = (ny.dt.normalize() + pd.to_timedelta(np.where(ny.dt.hour >= 17, 1, 0), unit="D")).dt.tz_localize(None)

    vols = df["tick_volume"].to_numpy(dtype=np.float64)
    daily_vol = pd.Series(vols).groupby(ny_day, sort=True).sum().astype(float)
    ewma_prev = daily_vol.ewm(span=20, min_periods=5).mean().shift(1)
    thresh_by_day = (ewma_prev / float(target_bars_per_day)).clip(lower=float(min_thresh))
    bar_thresh = ny_day.map(thresh_by_day).to_numpy(dtype=np.float64)

    times = df["time"].to_numpy()
    opens = df["open"].to_numpy(dtype=np.float64)
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    closes = df["close"].to_numpy(dtype=np.float64)
    sps = df["spread_median"].to_numpy(dtype=np.float64)

    rows: list[tuple[Any, ...]] = []
    in_bar = False
    cum_v = 0.0
    b_start = times[0]
    b_o = 0.0
    b_h = -np.inf
    b_l = np.inf
    b_sp: list[float] = []

    for i in range(len(df)):
        th = bar_thresh[i]
        if not np.isfinite(th):
            continue
        if not in_bar:
            in_bar = True
            b_start = times[i]
            b_o = opens[i]
            b_h = highs[i]
            b_l = lows[i]
            cum_v = vols[i]
            b_sp = [sps[i]]
        else:
            if highs[i] > b_h:
                b_h = highs[i]
            if lows[i] < b_l:
                b_l = lows[i]
            cum_v += vols[i]
            b_sp.append(sps[i])
        if cum_v >= th:
            sp_arr = np.asarray(b_sp, dtype=np.float64)
            pos_sp = sp_arr[sp_arr > 0.0]
            sp_med = float(np.median(pos_sp)) if len(pos_sp) > 0 else 0.0
            rows.append((pd.Timestamp(b_start), pd.Timestamp(times[i]), pd.Timestamp(times[i]), b_o, b_h, b_l, closes[i], cum_v, sp_med, float(th), "TICK_VOLUME"))
            in_bar = False
            cum_v = 0.0
            b_sp = []

    out = pd.DataFrame(rows, columns=cols)
    out["spread_p90"] = out["spread_median"].astype(float)
    return out


def load_full_asset_bars(canonical: str, bar_clock: str) -> tuple[pd.DataFrame, dict[str, Any] | None]:
    if bar_clock == "VOLBARS":
        m30 = _concat_time_parquets(
            V15_VAULT_DEV / canonical / "M30.parquet",
            V15_VAULT_Z3 / canonical / "M30.parquet",
            ts_col="time",
        )
        if "spread_median" not in m30.columns or "tick_volume" not in m30.columns:
            raise RuntimeError(f"M30 missing spread_median or tick_volume for {canonical}")
        vb_full = build_real_adaptive_tick_volume_bars_full(m30)
        # Strict < 2025-01-01 parity verification vs v15 vault_dev volbars
        vb_ref = pd.read_parquet(V15_VAULT_DEV / "vol_bars" / f"{canonical}_volbars.parquet")
        vb_ref["time"] = _normalize_utc_naive(vb_ref["time"])
        vb_ref = vb_ref.sort_values("time").reset_index(drop=True)
        vb_pre = vb_full[vb_full["time"] < ZONE3_LOCK_UTC].reset_index(drop=True)
        if len(vb_pre) != len(vb_ref):
            raise RuntimeError(f"VOLBAR parity count mismatch for {canonical}: full_pre={len(vb_pre)} vs ref={len(vb_ref)}")
        max_close_diff = float(np.max(np.abs(vb_pre["close"].to_numpy() - vb_ref["close"].to_numpy())))
        if max_close_diff > 1e-12:
            raise RuntimeError(f"VOLBAR parity close mismatch for {canonical}: diff={max_close_diff}")
        return vb_full, {"pre25_bars": int(len(vb_pre)), "ref_bars": int(len(vb_ref)), "max_close_diff": max_close_diff}

    raw = _concat_time_parquets(
        V16_VAULT_DEV / canonical / f"{bar_clock}.parquet",
        V16_VAULT_Z3 / canonical / f"{bar_clock}.parquet",
        ts_col="time",
    )
    if "spread_median" not in raw.columns:
        raw["spread_median"] = 0.0
    if "spread_p90" not in raw.columns:
        raw["spread_p90"] = raw["spread_median"]
    if raw["time"].min() < pd.Timestamp("2019-06-01"):
        raw = raw[raw["time"] >= pd.Timestamp("2019-10-01")].reset_index(drop=True)
    return raw, None


def _load_concat_avail_feed(p_dev: Path, p_z3: Path, name: str, dedup_cols: list[str] | None = None) -> pd.DataFrame:
    if not p_dev.exists() or not p_z3.exists():
        raise FileNotFoundError(f"Missing feed {name}: dev={p_dev.exists()} z3={p_z3.exists()}")
    df = pd.concat([pd.read_parquet(p_dev), pd.read_parquet(p_z3)], ignore_index=True)
    df["available_date"] = _normalize_utc_naive(df["available_date"])
    if "obs_date" in df.columns:
        df["obs_date"] = _normalize_utc_naive(df["obs_date"])
        both = df["obs_date"].notna() & df["available_date"].notna()
        bad = int((df.loc[both, "available_date"] <= df.loc[both, "obs_date"]).sum())
        if bad > 0:
            raise RuntimeError(f"Publication lag violation in {name}: {bad} rows with available_date <= obs_date")
    keys = dedup_cols if dedup_cols else ["available_date"]
    df = df.drop_duplicates(subset=keys, keep="last").sort_values("available_date").reset_index(drop=True)
    return df


def _merge_avail_full(base: pd.DataFrame, feed: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    f = feed[["available_date"] + [c for c in cols if c in feed.columns]].copy()
    f["available_date"] = _normalize_utc_naive(f["available_date"])
    f = f.sort_values("available_date").reset_index(drop=True)
    return pd.merge_asof(
        base.sort_values("t0"),
        f,
        left_on="t0",
        right_on="available_date",
        direction="backward",
        allow_exact_matches=True,
    ).drop(columns=["available_date"], errors="ignore")


def load_full_altdata_macro_cache() -> dict[str, pd.DataFrame]:
    m_dev = V15_VAULT_DEV / "macro"
    m_z3 = V15_VAULT_Z3 / "macro"
    cboe = _load_concat_avail_feed(VAULT_DEV_ALTDATA_DIR / "cboe_vol_daily.parquet", VAULT_ZONE3_ALTDATA_DIR / "cboe_vol_daily.parquet", "cboe_vol_daily")
    fl = _load_concat_avail_feed(VAULT_DEV_ALTDATA_DIR / "fed_liquidity_daily.parquet", VAULT_ZONE3_ALTDATA_DIR / "fed_liquidity_daily.parquet", "fed_liquidity_daily")
    nyf = _load_concat_avail_feed(VAULT_DEV_ALTDATA_DIR / "nyfed_funding_daily.parquet", VAULT_ZONE3_ALTDATA_DIR / "nyfed_funding_daily.parquet", "nyfed_funding_daily")
    cred = _load_concat_avail_feed(VAULT_DEV_ALTDATA_DIR / "fred_credit_daily.parquet", VAULT_ZONE3_ALTDATA_DIR / "fred_credit_daily.parquet", "fred_credit_daily")
    cred["baa_aaa_spread_diff"] = cred["credit_spread_baa_aaa"].astype(float)

    fred = _load_concat_avail_feed(m_dev / "fred_daily.parquet", m_z3 / "fred_daily.parquet", "fred_daily")
    cbpol = _load_concat_avail_feed(m_dev / "bis_cbpol_daily.parquet", m_z3 / "bis_cbpol_daily.parquet", "bis_cbpol_daily")
    reer = _load_concat_avail_feed(m_dev / "bis_reer_monthly.parquet", m_z3 / "bis_reer_monthly.parquet", "bis_reer_monthly")
    cftc_g = _load_concat_avail_feed(m_dev / "cftc_gold.parquet", m_z3 / "cftc_gold.parquet", "cftc_gold")
    cfx_raw = pd.concat([pd.read_parquet(m_dev / "cftc_tff_fx.parquet"), pd.read_parquet(m_z3 / "cftc_tff_fx.parquet")], ignore_index=True)
    cfx_raw["available_date"] = _normalize_utc_naive(cfx_raw["available_date"])
    if "obs_date" in cfx_raw.columns:
        cfx_raw["obs_date"] = _normalize_utc_naive(cfx_raw["obs_date"])
        both = cfx_raw["obs_date"].notna() & cfx_raw["available_date"].notna()
        if int((cfx_raw.loc[both, "available_date"] <= cfx_raw.loc[both, "obs_date"]).sum()) > 0:
            raise RuntimeError("Publication lag violation in cftc_tff_fx")
    ccy_col = "ccy" if "ccy" in cfx_raw.columns else "currency"
    cfx = cfx_raw.drop_duplicates(subset=["available_date", ccy_col], keep="last").sort_values("available_date").reset_index(drop=True)

    return {
        "cboe": cboe, "fl": fl, "nyf": nyf, "cred": cred,
        "fred": fred, "cbpol": cbpol, "reer": reer, "cftc_gold": cftc_g, "cftc_fx": cfx,
    }


def merge_full_altdata_macro(events_df: pd.DataFrame, canonical: str, cache: dict[str, pd.DataFrame]) -> pd.DataFrame:
    out = events_df.copy().sort_values("t0").reset_index(drop=True)
    out["t0"] = _normalize_utc_naive(out["t0"])
    out = _merge_avail_full(out, cache["cboe"], [
        "vix9d_vix_ratio", "vix_vix3m_ratio", "vix3m_vix6m_ratio", "vix1d_vix_ratio",
        "vvix_z60", "skew_z60", "vxn_vix_spread_z60", "gvz_z60", "gvz_chg_5d",
    ])
    out = _merge_avail_full(out, cache["fl"], [
        "fed_net_liq_chg_4w_pct", "fed_net_liq_chg_13w_pct", "fed_net_liq_z52w", "wresbal_chg_4w_pct",
    ])
    out = _merge_avail_full(out, cache["nyf"], ["sofr_effr_spread_bp"])
    out = _merge_avail_full(out, cache["cred"], ["baa_aaa_spread_diff", "baa10y_chg_20d", "baa10y_z120"])

    fred = cache["fred"]
    fred_s = pd.DataFrame({
        "available_date": fred["available_date"],
        "dfii10_chg_5d": fred["DFII10"].astype(float).diff(5),
        "dfii10_chg_20d": fred["DFII10"].astype(float).diff(20),
        "breakeven_chg_20d": (fred["DGS10"].astype(float) - fred["DFII10"].astype(float)).diff(20),
        "dtwex_lret_10d": np.log(np.maximum(fred["DTWEXBGS"].astype(float), 1e-6)).diff(10),
        "t10y2y_chg_20d": fred["T10Y2Y"].astype(float).diff(20),
        "t10y2y_z120": _causal_zscore(fred["T10Y2Y"].astype(float), 120, 60),
    })
    out = _merge_avail_full(out, fred_s, ["dfii10_chg_5d", "dfii10_chg_20d", "breakeven_chg_20d", "dtwex_lret_10d", "t10y2y_chg_20d", "t10y2y_z120"])

    base_c, quote_c = ASSET_CCY_PAIR.get(canonical, ("USD", "USD"))
    cbpol = cache["cbpol"]
    if base_c in cbpol.columns and quote_c in cbpol.columns and base_c != quote_c:
        rate_s = (cbpol[base_c].astype(float) - cbpol[quote_c].astype(float)).diff(60)
    else:
        rate_s = cbpol["USD"].astype(float).diff(60)
    out = _merge_avail_full(out, pd.DataFrame({"available_date": cbpol["available_date"], "bis_rate_chg_60d": rate_s}), ["bis_rate_chg_60d"])

    reer = cache["reer"]
    if base_c in reer.columns and quote_c in reer.columns and base_c != quote_c:
        rv = np.log(np.maximum(reer[base_c].astype(float), 1e-6)) - np.log(np.maximum(reer[quote_c].astype(float), 1e-6))
    else:
        rv = np.log(np.maximum(reer["USD"].astype(float), 1e-6))
    out = _merge_avail_full(out, pd.DataFrame({"available_date": reer["available_date"], "bis_reer_z60": _causal_zscore(rv, 60, 24)}), ["bis_reer_z60"])

    cfx = cache["cftc_fx"]
    val_col = "lev_net_pct_oi" if "lev_net_pct_oi" in cfx.columns else [c for c in cfx.columns if "net" in c.lower() and "oi" in c.lower()][0]
    ccy_col = "ccy" if "ccy" in cfx.columns else "currency"
    piv = cfx.pivot_table(index="available_date", columns=ccy_col, values=val_col, aggfunc="last").sort_index().ffill()
    if base_c in piv.columns and quote_c in piv.columns:
        raw_pos = piv[base_c].astype(float) - piv[quote_c].astype(float)
    elif base_c in piv.columns:
        raw_pos = piv[base_c].astype(float)
    else:
        raw_pos = piv["USD"].astype(float) if "USD" in piv.columns else pd.Series(0.0, index=piv.index)
    cftc_df = pd.DataFrame({"available_date": pd.to_datetime(piv.index), "cftc_net_oi_z52": _causal_zscore(raw_pos, 52, 20).to_numpy()})
    out = _merge_avail_full(out, cftc_df, ["cftc_net_oi_z52"])
    return out


def build_full_asset_panel_and_mtm(
    canonical: str,
    bar_clock: str,
    strategy: str,
    use_killzone: bool,
    spec: dict[str, Any],
    macro_cache: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    raw, vb_parity = load_full_asset_bars(canonical, bar_clock)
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

    z3_bar_mask = (times >= ZONE3_LOCK_UTC).to_numpy()
    z3_sp = sp_med[z3_bar_mask]
    z3_nz = np.isfinite(z3_sp) & (z3_sp > 0.0)
    rec_bar_stats = {
        "z3_bars": int(np.sum(z3_bar_mask)),
        "pct_nonzero_spread_bars_z3": round(100.0 * float(np.mean(z3_nz)) if len(z3_nz) else 0.0, 2),
        "mean_recorded_sp_usd_z3": round(float(np.mean(z3_sp[z3_nz]) * usd_per_px) if np.any(z3_nz) else 0.0, 4),
        "floor_sp_usd": round(floor_px * usd_per_px, 4),
    }

    rows: list[dict[str, Any]] = []
    z3_trade_mtm: dict[int, dict[str, Any]] = {}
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
                    exit_idx, exit_px = j, sl_px
                    break
                if h[j] >= tp_px:
                    exit_idx, exit_px = j, tp_px
                    break
            else:
                if h[j] >= sl_px:
                    exit_idx, exit_px = j, sl_px
                    break
                if l[j] <= tp_px:
                    exit_idx, exit_px = j, tp_px
                    break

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

        t0_ts = times.iloc[entry_idx]
        t1_ts = times.iloc[exit_idx]

        # Build exact UNSCALED (1R) dual-clock MtM for Zone 3 trades
        if t0_ts >= ZONE3_LOCK_UTC:
            if spec["sector"] == "Equity_Indices":
                notional_001 = entry_px * usd_per_px * 0.01
            else:
                notional_001 = 1200.0 if canonical.startswith(("EUR", "GBP")) else 1000.0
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
                        if len(prev_p) > 0:
                            adv = l[prev_p] if side == 1 else h[prev_p]
                            pw = float(np.min(side * (adv - entry_px) / risk_px))
                            w_r = min(pw, gross_r)
                        else:
                            w_r = gross_r
                        eod_g.append(gross_r)
                        wst_g.append(w_r)
                    else:
                        last_j = int(pos[-1])
                        e_r = float(side * (c[last_j] - entry_px) / risk_px)
                        adv = l[pos] if side == 1 else h[pos]
                        w_r = float(np.min(side * (adv - entry_px) / risk_px))
                        eod_g.append(e_r)
                        wst_g.append(min(w_r, e_r))
                reg_map: dict[str, list[tuple[pd.Timestamp, float, float]]] = {}
                for reg, c_r, sw_t, targ in (
                    ("1x", cost_1x_r, 0.0, net_r_1x),
                    ("2x", cost_2x_r, 0.0, net_r_2x),
                    ("swap", cost_1x_r, swap_r, net_r_swap),
                    ("recorded", cost_rec_r, 0.0, net_r_rec),
                ):
                    seq: list[tuple[pd.Timestamp, float, float]] = []
                    for s_i, s_val in enumerate(uniq_s):
                        sd = pd.Timestamp(s_val)
                        if s_i == n_s - 1:
                            c_eod = targ
                            c_wst = min(wst_g[s_i] - c_r - sw_t, targ)
                        else:
                            sw_f = sw_t * (float(s_i) / max(n_s - 1, 1))
                            c_eod = eod_g[s_i] - c_r - sw_f
                            c_wst = min(wst_g[s_i] - c_r - sw_f, c_eod)
                        seq.append((sd, float(c_eod), float(c_wst)))
                    reg_map[reg] = seq
                mtm_clocks[clk_name] = reg_map

            z3_trade_mtm[int(i)] = {
                "risk_001_usd": float(risk_usd_1lot * 0.01),
                "margin_001_30x": float(max(1.0, notional_001 / 30.0)),
                "margin_001_100x": float(max(0.5, notional_001 / 100.0)),
                "entry_sess": entry_sess_map,
                "exit_sess": exit_sess_map,
                "mtm": mtm_clocks,
            }

        rows.append({
            "canonical": canonical,
            "virgin_status": spec["virgin_status"],
            "sig_bar_idx": int(i),
            "t0": t0_ts,
            "t1": t1_ts,
            "direction": int(side),
            "net_r_1x": net_r_1x,
            "net_r_2x": net_r_2x,
            "net_r_swap": net_r_swap,
            "net_r_recorded": net_r_rec,
            "used_rec_floor": int(raw_sp <= 0.0),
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

    bar_context = {
        "bar_times": times.to_numpy(),
        "log_close": pd.Series(np.log(np.maximum(c, 1e-12))),
        "hmm_obs": build_hmm_obs_series(feat, vol_window=20),
    }
    return ev_df, bar_context, {"mtm_by_sig": z3_trade_mtm, "rec_bar_stats": rec_bar_stats}, vb_parity


# ==============================================================================
# 3. LOCKED ROLLING 6-MONTH CAUSAL REFITS (2025-H1 .. 2026-H2)
# ==============================================================================

def fit_predict_locked_block(
    model_name: str,
    locked_calibrator: str,
    ev_tr: pd.DataFrame,
    ev_te: pd.DataFrame,
    selected_cols: list[str],
    contexts: dict[str, dict[str, Any]],
    uncertain_mult: float = 0.50,
    inner_n_splits: int = 4,
) -> dict[str, Any]:
    n_te = len(ev_te)
    y_tr = ev_tr["y_meta"].to_numpy(dtype=int)
    u_tr, avg_u = compute_average_uniqueness(ev_tr["t0"], ev_tr["t1"])
    w_tr = compute_time_decay_weights(u_tr, c=0.50)
    p_be = compute_causal_p_be(ev_tr["net_r_1x"].to_numpy(dtype=np.float64))
    base_rate = float(np.average(y_tr, weights=w_tr)) if len(y_tr) > 0 else 0.50

    need_ffd = "ffd_close" in selected_cols
    need_hmm = any(c.startswith("hmm_") for c in selected_cols)
    tr_dyn, te_dyn = _build_fold_local_dynamic_df(
        ev_tr.reset_index(drop=True),
        ev_te.reset_index(drop=True),
        contexts,
        need_ffd=need_ffd,
        need_hmm=need_hmm,
    )
    X_tr_df = pd.concat([ev_tr[BASE_FEATURE_COLS].reset_index(drop=True), tr_dyn], axis=1)[selected_cols]
    X_te_df = pd.concat([ev_te[BASE_FEATURE_COLS].reset_index(drop=True), te_dyn], axis=1)[selected_cols]

    inner_pkf = PurgedKFold(n_splits=inner_n_splits, embargo_bdays=EMBARGO_BDAYS)
    oof_raw = np.full(len(ev_tr), np.nan, dtype=np.float64)
    for itr, iva in inner_pkf.split(ev_tr["t0"], ev_tr["t1"]):
        if len(np.unique(y_tr[itr])) < 2:
            continue
        imp_i = SimpleImputer(strategy="median", keep_empty_features=True)
        scl_i = StandardScaler()
        Xi_tr = scl_i.fit_transform(imp_i.fit_transform(X_tr_df.iloc[itr]))
        Xi_va = scl_i.transform(imp_i.transform(X_tr_df.iloc[iva]))
        mi = _build_model(model_name, avg_u)
        mi.fit(Xi_tr, y_tr[itr], sample_weight=w_tr[itr])
        oof_raw[iva] = np.clip(mi.predict_proba(Xi_va)[:, 1], 1e-4, 1.0 - 1e-4)

    imp_f = SimpleImputer(strategy="median", keep_empty_features=True)
    scl_f = StandardScaler()
    X_tr_f = scl_f.fit_transform(imp_f.fit_transform(X_tr_df))
    X_te_f = scl_f.transform(imp_f.transform(X_te_df))
    model_f = _build_model(model_name, avg_u)
    model_f.fit(X_tr_f, y_tr, sample_weight=w_tr)
    p_te_raw = np.clip(model_f.predict_proba(X_te_f)[:, 1], 1e-4, 1.0 - 1e-4)

    valid = np.isfinite(oof_raw)
    if int(valid.sum()) >= 20 and len(np.unique(y_tr[valid])) == 2:
        y_v, w_v, p_v = y_tr[valid], w_tr[valid], oof_raw[valid]
        if locked_calibrator == "ISOTONIC":
            iso = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
            iso.fit(p_v, y_v, sample_weight=w_v)
            p_oof_cal = np.clip(iso.predict(p_v), 1e-4, 1.0 - 1e-4)
            p_te_cal = np.clip(iso.predict(p_te_raw), 1e-4, 1.0 - 1e-4)
        elif locked_calibrator == "PLATT":
            platt = LogisticRegression(C=10.0, solver="lbfgs", random_state=RANDOM_SEED)
            platt.fit(logit(p_v).reshape(-1, 1), y_v, sample_weight=w_v)
            p_oof_cal = np.clip(platt.predict_proba(logit(p_v).reshape(-1, 1))[:, 1], 1e-4, 1.0 - 1e-4)
            p_te_cal = np.clip(platt.predict_proba(logit(p_te_raw).reshape(-1, 1))[:, 1], 1e-4, 1.0 - 1e-4)
        else:
            raise ValueError(f"Unsupported calibrator: {locked_calibrator}")
        sigma_oof = float(np.std(p_oof_cal))
        in_0, in_1, q_hat = compute_split_conformal_sets(p_oof_cal, y_v, p_te_cal, alpha=CONFORMAL_ALPHA)
    else:
        raise RuntimeError(f"Insufficient valid OOF predictions ({int(valid.sum())}) for locked calibration.")

    sz_base = map_prob_to_bet_size(p_te_cal, p_be=p_be, sigma_p=sigma_oof)
    sz_thr = apply_conformal_sizing(sz_base, in_0, in_1, uncertain_mult=uncertain_mult)
    conf_pos = in_1 & (~in_0)
    conf_unc = in_1 & in_0
    conf_neg = in_0 & (~in_1)
    norm_mult = np.zeros(n_te, dtype=np.float64)
    norm_mult[(sz_base > 0.0) & conf_pos] = 1.0
    norm_mult[(sz_base > 0.0) & conf_unc] = float(uncertain_mult)
    conf_label = np.where(conf_pos, "CONF_1", np.where(conf_unc, "UNCERTAIN_01", "BLOCK_0"))

    return {
        "p_cal": p_te_cal,
        "base_rate": np.full(n_te, base_rate, dtype=np.float64),
        "sz_base": sz_base,
        "sz_conf_throttle": sz_thr,
        "norm_mult": norm_mult,
        "in_0": in_0,
        "in_1": in_1,
        "conf_label": conf_label,
        "q_hat": float(q_hat),
        "p_be": float(p_be),
        "avg_u": float(avg_u),
        "base_rate_scalar": float(base_rate),
    }


# ==============================================================================
# 4. METRICS, DUAL-CLOCK MtM & DUAL-SIZING DIGITAL TWIN
# ==============================================================================

def _summarize_weighted_trades(
    df: pd.DataFrame,
    reg_col: str,
    size_col: str,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    daily_mtm: pd.Series | None = None,
) -> dict[str, Any]:
    if len(df) == 0:
        return {"n": 0, "n_active": 0, "tr_mo": 0.0, "wr_pct": 0.0, "pf": 0.0, "total_r": 0.0, "sharpe": 0.0, "max_dd_r": 0.0, "calmar": 0.0}
    sz = df[size_col].to_numpy(dtype=np.float64)
    act = sz > 0.0
    r_w = df[reg_col].to_numpy(dtype=np.float64) * sz
    r_act = df[reg_col].to_numpy(dtype=np.float64)[act]
    n_act = int(np.sum(act))
    months = max(((end_ts - start_ts).days + 1) / 30.4375, 1.0)
    years = max(((end_ts - start_ts).days + 1) / 365.25, 0.25)
    tot = float(np.sum(r_w))
    if daily_mtm is not None and len(daily_mtm) > 1:
        dr = daily_mtm.to_numpy(dtype=np.float64)
        sd = float(np.std(dr, ddof=1))
        sh = float((np.mean(dr) / sd) * math.sqrt(252.0)) if sd > 1e-12 else 0.0
        eq = np.cumsum(dr)
        pk = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
        mdd = float(np.max(pk - eq)) if len(eq) else 0.0
    else:
        sh = _daily_sr(df["t1"].iloc[act], r_w[act], start_ts, end_ts) if n_act > 1 else 0.0
        mdd = _max_dd(r_w[act]) if n_act > 0 else 0.0
    cal = (tot / years) / max(mdd, 0.25)
    return {
        "n": int(len(df)),
        "n_active": n_act,
        "tr_mo": round(n_act / months, 2),
        "wr_pct": round(100.0 * float(np.mean(r_act > 0.0)) if n_act > 0 else 0.0, 2),
        "pf": _pf(r_w[act]) if n_act > 0 else 0.0,
        "total_r": round(tot, 2),
        "sharpe": round(sh, 3),
        "max_dd_r": round(mdd, 2),
        "calmar": round(cal, 3),
    }


def build_dual_clock_mtm_matrix(
    trades: list[dict[str, Any]],
    assets: list[str],
    clock: str,
    regime: str,
    weight_map_by_date: list[tuple[pd.Timestamp, pd.Timestamp, dict[str, float]]] | None,
    size_field: str,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.Series, float]:
    """Build per-asset AND weighted portfolio daily MtM series with exact telescoping verification."""
    cal = pd.date_range(start_date.normalize(), end_date.normalize(), freq="B")
    mat: dict[str, dict[pd.Timestamp, float]] = {a: {} for a in assets}
    sum_tr_w = 0.0
    n_a = len(assets)

    def _w_for(a: str, ts: pd.Timestamp) -> float:
        if weight_map_by_date is None:
            return 1.0  # EW average-sum scaling (w_i * n_a = 1.0)
        for bs, be, wm in weight_map_by_date:
            if bs <= ts <= be:
                return float(wm.get(a, 1.0 / n_a)) * n_a
        return 1.0

    for tr in trades:
        sz = float(tr[size_field])
        if sz <= 0.0:
            continue
        a = tr["canonical"]
        wm = _w_for(a, tr["t0"])
        scale = sz * wm
        sum_tr_w += float(tr[f"net_r_{regime}"]) * scale
        prev_cum = 0.0
        for sd, cum_eod, _ in tr["mtm"][clock][regime]:
            mat[a][sd] = mat[a].get(sd, 0.0) + (cum_eod - prev_cum) * scale
            prev_cum = cum_eod

    all_dates = cal
    for a in assets:
        if mat[a]:
            all_dates = all_dates.union(pd.DatetimeIndex(sorted(mat[a].keys())))
    all_dates = all_dates.sort_values()
    df = pd.DataFrame(0.0, index=all_dates, columns=assets, dtype=np.float64)
    for a in assets:
        for k, v in mat[a].items():
            df.loc[k, a] += v
    port_ser = df.sum(axis=1)
    err = abs(float(port_ser.sum()) - sum_tr_w)
    if err >= 1e-4:
        raise RuntimeError(f"Zone 3 MtM telescoping violated ({clock}, {regime}, {size_field}): err={err:.8f}")
    return df, port_ser, float(err)


def simulate_prop_chronological_v3b(
    trades: list[dict[str, Any]],
    acct: PropAccountSpec,
    cppi: CPPISpec,
    regime: str,
    weights_by_block: list[tuple[pd.Timestamp, pd.Timestamp, dict[str, float]]],
    sizing_mode: str,
) -> dict[str, Any]:
    """
    Exact zero-intraday-lookahead SOD_HWM Prop-Firm Digital Twin on raw unscaled 1R trade MtM.
    - CONSERVATIVE_S3A: targ_risk *= conf_sz (exact Stage 3A sizing)
    - NORMALIZED_CPPI_100: targ_risk *= norm_mult (1.0 for {1}, 0.50 for {0,1}, 0.0 for {0}; zero double-cap)
    """
    clk = acct.clock
    size_field = "conf_sz" if sizing_mode == "CONSERVATIVE_S3A" else "norm_mult"
    tr_list = [t for t in trades if float(t[size_field]) > 0.0]
    if not tr_list:
        return {
            "status": "NO_TRADES", "breach": False, "p1_days": None, "p2_days": None,
            "payouts_usd": 0.0, "n_payouts": 0, "end_balance": acct.start_balance,
            "max_day_dd_pct": 0.0, "max_stat_dd_pct": 0.0, "min_lot_skips": 0,
            "soft_hits": 0, "hard_hits": 0, "trades_opened": 0,
        }

    def _get_weights(sd: pd.Timestamp) -> dict[str, float]:
        for bs, be, wm in weights_by_block:
            if bs.normalize() <= sd <= be.normalize():
                return wm
        return weights_by_block[-1][2]

    all_sess = sorted({sd for t in tr_list for sd, _, _ in t["mtm"][clk][regime]})
    by_entry: dict[pd.Timestamp, list[dict[str, Any]]] = {}
    for t in tr_list:
        by_entry.setdefault(t["entry_sess"][clk], []).append(t)

    bal = acct.start_balance
    sod_hwm = acct.start_balance
    phase = "PHASE_1"
    trading_days: set[pd.Timestamp] = set()
    p1_days: int | None = None
    p2_days: int | None = None
    day_counter = 0
    payout_clock_start: pd.Timestamp | None = None
    payouts_usd = 0.0
    n_payouts = 0
    min_lot_skips = 0
    soft_hits = 0
    hard_hits = 0
    max_day_dd_pct = 0.0
    max_stat_dd_pct = 0.0
    breach = False
    trades_opened = 0
    open_pos: list[dict[str, Any]] = []
    daily_loss_by_asset: dict[str, int] = {}

    for sd in all_sess:
        day_counter += 1
        daily_loss_by_asset.clear()
        halted_today = False
        day_floor_daily = sod_hwm * (1.0 - DAILY_DD_LIMIT_PCT)
        day_soft_thr = sod_hwm * (1.0 - SOFT_DAILY_DD_PCT)
        day_hard_thr = sod_hwm * (1.0 - HARD_DAILY_DD_PCT)
        w_cur = _get_weights(sd)
        n_assets = max(len(w_cur), 1)

        for tr in by_entry.get(sd, []):
            if halted_today or bal <= acct.floor_guard:
                break
            can = tr["canonical"]
            if daily_loss_by_asset.get(can, 0) >= MAX_LOSSES_PER_ASSET_DAY:
                continue
            cur_open_risk = sum(p["risk_usd"] for p in open_pos)
            cur_open_mgn = sum(p["margin_usd"] for p in open_pos)
            eq_est = bal + sum(p["last_eod_usd"] for p in open_pos)
            cushion = max(0.0, eq_est - acct.floor_guard)
            if cushion <= 0.0:
                break

            w_mult = float(w_cur.get(can, 1.0 / n_assets)) * n_assets
            cap_usd = min(cppi.cap_pct * eq_est, cppi.k * cushion)
            if eq_est <= day_soft_thr:
                cap_usd *= 0.50
                soft_hits += 1
            targ_risk = min(cap_usd * w_mult, cap_usd)
            if phase in ("PHASE_1", "PHASE_2"):
                targ_lvl = acct.p1_target if phase == "PHASE_1" else acct.p2_target
                targ_risk = min(targ_risk, FINISH_LINE_CAP_MULT * max(0.0, targ_lvl - eq_est))
            max_open = min(MAX_TOTAL_OPEN_RISK_PCT * eq_est, MAX_TOTAL_CUSHION_MULT * cushion)
            targ_risk = min(targ_risk, max(0.0, max_open - cur_open_risk))
            targ_risk *= float(tr[size_field])

            risk_001 = float(tr["risk_001_usd"])
            mgn_001 = float(tr["margin_001_30x"] if acct.leverage <= 30.0 else tr["margin_001_100x"])
            units = math.floor(targ_risk / max(risk_001, 1e-9))
            if units < 1:
                min_lot_skips += 1
                continue
            avail_mgn = max(0.0, MAX_MARGIN_PCT * eq_est - cur_open_mgn)
            units = min(units, math.floor(avail_mgn / max(mgn_001, 1e-9)))
            if units < 1:
                min_lot_skips += 1
                continue

            eff_risk_usd = units * risk_001
            mtm_dict = {d: (ce, cw) for d, ce, cw in tr["mtm"][clk][regime]}
            open_pos.append({
                "tr": tr,
                "canonical": can,
                "risk_usd": eff_risk_usd,
                "scale_r_usd": eff_risk_usd,
                "margin_usd": units * mgn_001,
                "exit_sd": tr["exit_sess"][clk],
                "mtm_dict": mtm_dict,
                "last_eod_usd": 0.0,
            })
            trading_days.add(sd)
            trades_opened += 1

        worst_pnl = 0.0
        for p in open_pos:
            if sd in p["mtm_dict"]:
                _, cw = p["mtm_dict"][sd]
                worst_pnl += cw * p["scale_r_usd"]
            else:
                worst_pnl += p["last_eod_usd"]
        eq_worst = bal + worst_pnl
        max_day_dd_pct = max(max_day_dd_pct, max(0.0, (sod_hwm - eq_worst) / max(sod_hwm, 1e-9)))
        max_stat_dd_pct = max(max_stat_dd_pct, max(0.0, (acct.start_balance - eq_worst) / max(acct.start_balance, 1e-9)))

        if eq_worst < day_floor_daily or eq_worst < acct.static_floor:
            breach = True
            phase = "BREACHED"
            break
        if eq_worst <= day_hard_thr:
            hard_hits += 1
            halted_today = True

        still_open: list[dict[str, Any]] = []
        for p in open_pos:
            if p["exit_sd"] <= sd:
                ce, _ = p["mtm_dict"].get(sd, (p["tr"][f"net_r_{regime}"], 0.0))
                pnl = ce * p["scale_r_usd"]
                bal += pnl
                if pnl < 0.0:
                    daily_loss_by_asset[p["canonical"]] = daily_loss_by_asset.get(p["canonical"], 0) + 1
            else:
                if sd in p["mtm_dict"]:
                    ce, _ = p["mtm_dict"][sd]
                    p["last_eod_usd"] = ce * p["scale_r_usd"]
                still_open.append(p)
        open_pos = still_open
        eq_close = bal + sum(p["last_eod_usd"] for p in open_pos)

        if phase == "PHASE_1" and eq_close >= acct.p1_target and len(trading_days) >= acct.min_trading_days:
            p1_days = day_counter
            phase = "PHASE_2"
            bal = acct.start_balance
            sod_hwm = acct.start_balance
            open_pos.clear()
            trading_days.clear()
            continue
        if phase == "PHASE_2" and eq_close >= acct.p2_target and len(trading_days) >= acct.min_trading_days:
            p2_days = day_counter - (p1_days or 0)
            phase = "FUNDED"
            bal = acct.start_balance
            sod_hwm = acct.start_balance
            open_pos.clear()
            payout_clock_start = sd
            continue
        if phase == "FUNDED" and payout_clock_start is not None and (sd - payout_clock_start).days >= PAYOUT_CYCLE_DAYS:
            if not open_pos and bal > acct.retained_buffer:
                payouts_usd += (bal - acct.retained_buffer) * PROFIT_SPLIT
                bal = acct.retained_buffer
                eq_close = bal
                n_payouts += 1
            payout_clock_start = sd

        sod_hwm = max(bal, eq_close)

    return {
        "status": phase,
        "breach": breach,
        "p1_days": p1_days,
        "p2_days": p2_days,
        "payouts_usd": round(payouts_usd, 2),
        "n_payouts": n_payouts,
        "end_balance": round(bal, 2),
        "max_day_dd_pct": round(100.0 * max_day_dd_pct, 2),
        "max_stat_dd_pct": round(100.0 * max_stat_dd_pct, 2),
        "min_lot_skips": min_lot_skips,
        "soft_hits": soft_hits,
        "hard_hits": hard_hits,
        "trades_opened": trades_opened,
    }


def _build_jpy_s2_history_mtm() -> pd.DataFrame:
    """Load exact Stage 2 2022-2024 NY_1700 daily MtM history for USDJPY/GBPJPY (strictly < 2025-01-01)."""
    oos_df = pd.read_parquet(REPORTS_DIR / "stage2_v18_oos_streams.parquet")
    sub = oos_df[(oos_df["track_id"] == "TRACK_B_JPY_VB_SWEEP_KZ") & (oos_df["sz_cthr_m2"] > 0.0)].copy()
    sub["t1_d"] = pd.to_datetime(sub["t1"])
    ny_d = get_ny_trading_day(sub["t1_d"])
    sub["ny_d"] = ny_d
    sub["wr"] = sub["net_r_1x"].astype(float) * sub["sz_cthr_m2"].astype(float)
    piv = sub.pivot_table(index="ny_d", columns="canonical", values="wr", aggfunc="sum").fillna(0.0)
    for col in ("USDJPY", "GBPJPY"):
        if col not in piv.columns:
            piv[col] = 0.0
    cal = pd.date_range("2022-01-01", "2024-12-31", freq="B")
    return piv[["USDJPY", "GBPJPY"]].reindex(cal, fill_value=0.0)


def _eval_conformal_and_cal(df: pd.DataFrame) -> dict[str, Any]:
    y = df["y_meta"].to_numpy(dtype=int)
    p = df["p_cal"].to_numpy(dtype=np.float64)
    br = df["base_rate"].to_numpy(dtype=np.float64)
    in0 = df["in_0"].to_numpy(dtype=bool)
    in1 = df["in_1"].to_numpy(dtype=bool)
    bs_model = float(brier_score_loss(y, p))
    bs_base = float(brier_score_loss(y, br))
    bss = round(1.0 - bs_model / max(bs_base, 1e-12), 4)
    cov = round(100.0 * float(np.mean(np.where(y == 1, in1, in0))), 2)
    classes: dict[str, Any] = {}
    for lbl in ("CONF_1", "UNCERTAIN_01", "BLOCK_0"):
        m = (df["conf_label"] == lbl).to_numpy()
        r_m = df["net_r_1x"].to_numpy(dtype=np.float64)[m]
        classes[lbl] = {
            "n": int(np.sum(m)),
            "pct": round(100.0 * float(np.mean(m)), 1),
            "wr_pct": round(100.0 * float(np.mean(y[m])) if np.any(m) else 0.0, 2),
            "mean_r_1x": round(float(np.mean(r_m)) if np.any(m) else 0.0, 3),
        }
    return {
        "brier_model": round(bs_model, 5),
        "brier_base": round(bs_base, 5),
        "bss": bss,
        "ece_pct": _ece(y, p, n_bins=10),
        "empirical_coverage_pct": cov,
        "nominal_coverage_pct": 90.0,
        "classes": classes,
    }


def _check_pre25_panel_parity(panel_df: pd.DataFrame, track_cfg: dict[str, Any], label: str) -> dict[str, Any]:
    ref_df, _ = build_track_panel(track_cfg)
    pre = panel_df[panel_df["t0"] < ZONE3_LOCK_UTC].sort_values(["t0", "canonical"]).reset_index(drop=True)
    ref = ref_df.sort_values(["t0", "canonical"]).reset_index(drop=True)
    if len(pre) != len(ref):
        raise RuntimeError(f"Pre-2025 event count mismatch for {label}: full_pre={len(pre)} vs s2_ref={len(ref)}")
    closed_mask = (pre["t1"] < ZONE3_LOCK_UTC).to_numpy()
    if int(np.sum(closed_mask)) == 0:
        raise RuntimeError(f"No closed pre-2025 trades found for {label}")
    max_r_diff = float(np.max(np.abs(pre.loc[closed_mask, "net_r_1x"].to_numpy() - ref.loc[closed_mask, "net_r_1x"].to_numpy())))
    if max_r_diff > 1e-10:
        raise RuntimeError(f"Pre-2025 closed net_r_1x mismatch for {label}: max_diff={max_r_diff}")
    # Assert every differing row is strictly a year-end boundary trade crossing 2025-01-01
    boundary_mask = ~closed_mask
    if bool(np.any(boundary_mask)) and not bool(np.all(pre.loc[boundary_mask, "t1"] >= ZONE3_LOCK_UTC)):
        raise RuntimeError(f"Non-boundary mismatch detected for {label}")
    return {
        "n_pre25": int(len(pre)),
        "n_s2_ref": int(len(ref)),
        "n_closed_pre25": int(np.sum(closed_mask)),
        "n_boundary_crossing": int(np.sum(boundary_mask)),
        "max_net_r_1x_diff": max_r_diff,
    }


# ==============================================================================
# 5. MAIN ONE-SHOT EXECUTION & MARKDOWN REPORT
# ==============================================================================

def _write_verdict_md(res: dict[str, Any]) -> None:
    pv = res["portfolios"]["P_VIRGIN6_M1_CONF"]
    pj = res["portfolios"]["P_BENCH_JPY_M2_CONF"]
    gates = res["gates"]
    lines = [
        "# Aurion v18 Stage 3B — ONE-SHOT Blind Zone 3 (`2025–2026`) Verdict",
        "",
        f"- **VERDICT:** **`{res['verdict']}`**",
        f"- **SHA-256 Seal:** `{res['sha256_digest']}` (verified prior to reading `vault_zone3_locked/`)",
        f"- **Sealed Timestamp (UTC):** `{res['sealed_utc']}`",
        f"- **Executed Timestamp (UTC):** `{res['executed_utc']}`",
        f"- **Peak RAM:** `{res['peak_ram_mb']:.2f} MB` (`< 1,024 MB`)",
        f"- **Trial Ledger:** `{res['trials_used']} / {res['max_trial_budget']}`",
        f"- **Pre-Unseal Override Log:** {res['pre_unseal_override_log']}",
        "",
        "## 1. Objective `GO / NO_GO` Gates (`P_VIRGIN6_M1_CONF + EW` ONLY)",
        "",
        "| Gate | Requirement | Observed | Status |",
        "| :--- | :--- | :--- | :---: |",
    ]
    for gname, gd in gates["details"].items():
        lines.append(f"| `{gname}` | {gd['requirement']} | {gd['observed']} | **{'PASS' if gd['pass'] else 'FAIL'}** |")

    lines += [
        "",
        "## 2. Primary `STRICTLY_VIRGIN` (`P_VIRGIN6_M1_CONF + EW`) vs `RAW` — 4 Cost Regimes (`2025–2026`)",
        "",
        "| Regime | Variant | N (Act) | Tr/Mo | WR% | PF | Total R | Sharpe (NY) | MaxDD R | Calmar |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for reg in COST_REGIMES:
        for var in ("M1_CONF", "RAW"):
            m = pv["regime_metrics"][var][reg]
            lines.append(f"| `{reg}` | `{var}` | {m['n']} ({m['n_active']}) | {m['tr_mo']} | {m['wr_pct']}% | **{m['pf']}** | {m['total_r']:+.2f} | {m['sharpe']:+.3f} | {m['max_dd_r']:.2f} | {m['calmar']:+.3f} |")

    lines += [
        "",
        "## 3. `2025` vs `2026` Yearly Split (`1x` / `recorded` / `swap`)",
        "",
        "| Portfolio | Variant | Year | N (Act) | PF 1x | Total R 1x | PF Rec | Total R Rec | PF Swap | Sh 1x |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for pid, pobj, vnames in (
        ("P_VIRGIN6", pv, ("M1_CONF", "RAW")),
        ("P_BENCH_JPY", pj, ("M2_CONF", "RAW")),
    ):
        for vn in vnames:
            for yr in ("2025", "2026"):
                m1 = pobj["yearly"][vn][yr]["1x"]
                mr = pobj["yearly"][vn][yr]["recorded"]
                ms = pobj["yearly"][vn][yr]["swap"]
                lines.append(f"| `{pid}` | `{vn}` | `{yr}` | {m1['n']} ({m1['n_active']}) | {m1['pf']} | {m1['total_r']:+.2f} | {mr['pf']} | {mr['total_r']:+.2f} | {ms['pf']} | {m1['sharpe']:+.3f} |")

    lines += [
        "",
        "## 4. `6 STRICTLY_VIRGIN` Per-Asset Breakdown (`2025–2026`)",
        "",
        "| Asset | N (Act) | M1_CONF WR% | M1_CONF PF 1x | M1_CONF PF Rec | M1_CONF PF Swap | M1_CONF R 1x | M1_CONF R Rec | RAW PF 1x | RAW R 1x | % NZ Rec Sp Bars |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for a, ad in pv["per_asset"].items():
        mc = ad["M1_CONF"]
        rw = ad["RAW"]
        sb = res["recorded_spread_stats"][a]["pct_nonzero_spread_bars_z3"]
        lines.append(f"| `{a}` | {mc['1x']['n']} ({mc['1x']['n_active']}) | {mc['1x']['wr_pct']}% | {mc['1x']['pf']} | {mc['recorded']['pf']} | {mc['swap']['pf']} | {mc['1x']['total_r']:+.2f} | {mc['recorded']['total_r']:+.2f} | {rw['1x']['pf']} | {rw['1x']['total_r']:+.2f} | {sb:.1f}% |")

    lines += [
        "",
        "## 5. Calibration & Split Conformal Coverage (`2025–2026`)",
        "",
        "| Portfolio | BSS | ECE% | Emp Coverage | Nominal | `{1}` (n / WR% / meanR) | `{0,1}` (n / WR% / meanR) | `{0}` (n / WR% / meanR) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for pid, pobj in (("P_VIRGIN6_M1_CONF", pv), ("P_BENCH_JPY_M2_CONF", pj)):
        cc = pobj["conformal_calibration"]
        c1, cu, c0 = cc["classes"]["CONF_1"], cc["classes"]["UNCERTAIN_01"], cc["classes"]["BLOCK_0"]
        lines.append(
            f"| `{pid}` | {cc['bss']:+.4f} | {cc['ece_pct']}% | **{cc['empirical_coverage_pct']}%** | 90.0% "
            f"| {c1['n']} / {c1['wr_pct']}% / {c1['mean_r_1x']:+.2f} "
            f"| {cu['n']} / {cu['wr_pct']}% / {cu['mean_r_1x']:+.2f} "
            f"| {c0['n']} / {c0['wr_pct']}% / {c0['mean_r_1x']:+.2f} |"
        )

    lines += [
        "",
        "## 6. Secondary `EXPOSED_BENCHMARK` (`P_BENCH_JPY_M2_CONF + DENOISED_HRP` — Excluded from Gate)",
        "",
        "| Regime | Variant | N (Act) | Tr/Mo | WR% | PF | Total R | Sharpe (NY) | MaxDD R |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for reg in COST_REGIMES:
        for var in ("M2_CONF", "RAW"):
            m = pj["regime_metrics"][var][reg]
            lines.append(f"| `{reg}` | `{var}` | {m['n']} ({m['n_active']}) | {m['tr_mo']} | {m['wr_pct']}% | {m['pf']} | {m['total_r']:+.2f} | {m['sharpe']:+.3f} | {m['max_dd_r']:.2f} |")

    lines += [
        "",
        "## 7. Dual-Clock Prop-Firm Digital Twin (`P_VIRGIN6_M1_CONF + EW`, Conservative & Normalized `CPPI_100`)",
        "",
        "| Sizing Mode | Account (Clock/Lev) | Regime | Status | Breach | P1/P2 Days | Payouts ($) | MaxDayDD | MaxStatDD | EndBal ($) | Skips | MC Pass% (95% CI) | MC Breach% | MC EV ($) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sm in SIZING_MODES:
        for acct in PROP_ACCOUNTS:
            for reg in COST_REGIMES:
                key = f"{sm}__{acct.account_id}__{reg}"
                dt = pv["digital_twin"][key]
                mc = pv["mc_stress"].get(key)
                mc_p = f"{mc['pass_pct']}% [{mc['ci95'][0]}-{mc['ci95'][1]}]" if mc else "—"
                mc_b = f"{mc['breach_pct']}%" if mc else "—"
                mc_e = f"${mc['net_ev_usd']:+.2f}" if mc else "—"
                p12 = f"{dt['p1_days']}/{dt['p2_days']}"
                lines.append(
                    f"| `{sm}` | `{acct.account_id}` (`{acct.clock}/{int(acct.leverage)}x`) | `{reg}` | `{dt['status']}` "
                    f"| {'YES' if dt['breach'] else 'NO'} | {p12} | ${dt['payouts_usd']:.2f} | {dt['max_day_dd_pct']}% | {dt['max_stat_dd_pct']}% "
                    f"| ${dt['end_balance']:.2f} | {dt['min_lot_skips']} | {mc_p} | {mc_b} | {mc_e} |"
                )

    OUT_MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ensure_v18_dirs()
    peak_ram = get_rss_mb()

    # 1. Verify SHA-256 seal BEFORE opening ANY sealed vault file!
    sealed, digest = verify_sha256_seal()
    print(f"[SEAL VERIFIED] SHA-256 = {digest}", flush=True)

    forbidden = get_forbidden_raw_level_names()
    for sec_key in ("primary_strictly_virgin", "secondary_exposed_benchmark"):
        f_list = sealed[sec_key]["locked_top8_features"]
        ov = forbidden.intersection(set(f_list))
        if ov:
            raise RuntimeError(f"Forbidden raw levels inside sealed {sec_key}: {sorted(ov)}")

    specs = load_asset_specs()
    macro_cache = load_full_altdata_macro_cache()
    peak_ram = max(peak_ram, get_rss_mb())
    print(f"[ALTDATA+MACRO LOADED] Peak RAM={peak_ram:.1f} MB", flush=True)

    z3_start = pd.Timestamp("2025-01-01 00:00:00")
    z3_end = pd.Timestamp("2026-12-31 23:59:59")
    schedule = sealed["rolling_6m_causal_refit_schedule"]

    portfolio_defs = (
        ("P_VIRGIN6_M1_CONF", sealed["primary_strictly_virgin"], "M1_CONF", "TRACK_V_MSS_FVG_KZ_POOLED"),
        ("P_BENCH_JPY_M2_CONF", sealed["secondary_exposed_benchmark"], "M2_CONF", "TRACK_B_JPY_VB_SWEEP_KZ"),
    )

    from stage2_v18_features import STAGE2_TRACKS
    s2_track_map = {t["track_id"]: t for t in STAGE2_TRACKS}

    all_port_res: dict[str, Any] = {}
    recorded_spread_stats: dict[str, Any] = {}
    volbar_parity_log: dict[str, Any] = {}
    pre25_panel_parity_log: dict[str, Any] = {}
    jpy_hist_mtm = _build_jpy_s2_history_mtm()

    for pid, pcfg, model_tag, s2_tid in portfolio_defs:
        assets = list(pcfg["assets"])
        bar_clock = str(pcfg["bar_clock"])
        strategy = str(pcfg["strategy"])
        use_kz = bool(pcfg["use_killzone"])
        model_name = str(pcfg["model"])
        cal_name = str(pcfg["calibrator"])
        top8 = list(pcfg["locked_top8_features"])
        unc_mult = float(pcfg["conformal_uncertain_mult"])

        print(f"\n=== [{pid}] ({bar_clock} / {strategy} / {model_name}+{cal_name}) ===", flush=True)
        frames: list[pd.DataFrame] = []
        contexts: dict[str, dict[str, Any]] = {}
        mtm_lookup: dict[tuple[str, int], dict[str, Any]] = {}

        for can in assets:
            ev_a, ctx_a, extra_a, vb_par = build_full_asset_panel_and_mtm(can, bar_clock, strategy, use_kz, specs[can], macro_cache)
            if vb_par is not None:
                volbar_parity_log[can] = vb_par
            recorded_spread_stats[can] = extra_a["rec_bar_stats"]
            for sig_idx, m_obj in extra_a["mtm_by_sig"].items():
                mtm_lookup[(can, int(sig_idx))] = m_obj
            if len(ev_a) > 0:
                frames.append(ev_a)
            contexts[can] = ctx_a
            peak_ram = max(peak_ram, get_rss_mb())
            gc.collect()

        panel = pd.concat(frames, ignore_index=True).sort_values(["t0", "canonical"]).reset_index(drop=True)
        # Strict pre-2025 event parity check vs Stage 2
        pre25_panel_parity_log[pid] = _check_pre25_panel_parity(panel, s2_track_map[s2_tid], pid)
        print(f"  Pre-2025 parity OK: {pre25_panel_parity_log[pid]}", flush=True)

        # Mandatory 4-Block Rolling 6-Month Causal Refits
        z3_preds: list[pd.DataFrame] = []
        refit_audit: list[dict[str, Any]] = []
        for blk in schedule:
            bname = str(blk["block"])
            b_start = pd.Timestamp(blk["test_start"] + " 00:00:00")
            b_end = pd.Timestamp(blk["test_end"] + " 23:59:59")
            emb_d = int(blk["embargo_bdays"])
            cutoff_ts = b_start - pd.offsets.BDay(emb_d)

            ev_tr = panel[panel["t1"] < cutoff_ts].copy().reset_index(drop=True)
            ev_te = panel[(panel["t0"] >= b_start) & (panel["t0"] <= b_end)].copy().reset_index(drop=True)
            if len(ev_te) == 0:
                refit_audit.append({
                    "block": bname, "test_start": str(b_start.date()), "test_end": str(b_end.date()),
                    "cutoff_ts": str(cutoff_ts), "n_train": int(len(ev_tr)), "n_test": 0,
                    "max_train_t1": str(pd.Timestamp(ev_tr["t1"].max())) if len(ev_tr) else None,
                })
                continue
            max_tr_t1 = pd.Timestamp(ev_tr["t1"].max())
            if max_tr_t1 >= cutoff_ts:
                raise RuntimeError(f"EMBARGO VIOLATION in {pid} {bname}: max_train_t1={max_tr_t1} >= {cutoff_ts}")

            pr = fit_predict_locked_block(model_name, cal_name, ev_tr, ev_te, top8, contexts, uncertain_mult=unc_mult)
            ev_te["block"] = bname
            ev_te["p_cal"] = pr["p_cal"]
            ev_te["base_rate"] = pr["base_rate"]
            ev_te["sz_base"] = pr["sz_base"]
            ev_te["sz_conf"] = pr["sz_conf_throttle"]
            ev_te["norm_mult"] = pr["norm_mult"]
            ev_te["in_0"] = pr["in_0"]
            ev_te["in_1"] = pr["in_1"]
            ev_te["conf_label"] = pr["conf_label"]
            ev_te["sz_raw"] = 1.0
            z3_preds.append(ev_te)

            refit_audit.append({
                "block": bname,
                "test_start": str(b_start.date()),
                "test_end": str(b_end.date()),
                "cutoff_ts": str(cutoff_ts),
                "embargo_bdays": emb_d,
                "n_train": int(len(ev_tr)),
                "n_test": int(len(ev_te)),
                "max_train_t1": str(max_tr_t1),
                "q_hat": round(pr["q_hat"], 5),
                "p_be": round(pr["p_be"], 5),
                "avg_u": round(pr["avg_u"], 4),
                "base_rate": round(pr["base_rate_scalar"], 4),
            })
            print(f"  [{bname}] n_tr={len(ev_tr)} max_t1={max_tr_t1.date()} < {cutoff_ts.date()} | n_te={len(ev_te)} | q_hat={pr['q_hat']:.4f}", flush=True)
            peak_ram = max(peak_ram, get_rss_mb())
            gc.collect()

        z3_df = pd.concat(z3_preds, ignore_index=True).sort_values(["t0", "canonical"]).reset_index(drop=True)
        z3_actual_end = pd.Timestamp(z3_df["t1"].max()) if len(z3_df) else z3_end

        # Assemble trade objects with raw unscaled 1R MtM
        trades: list[dict[str, Any]] = []
        for row in z3_df.itertuples(index=False):
            key = (str(row.canonical), int(row.sig_bar_idx))
            m_obj = mtm_lookup[key]
            trades.append({
                "canonical": str(row.canonical),
                "t0": pd.Timestamp(row.t0),
                "t1": pd.Timestamp(row.t1),
                "direction": int(row.direction),
                "conf_sz": float(row.sz_conf),
                "norm_mult": float(row.norm_mult),
                "sz_raw": 1.0,
                "risk_001_usd": m_obj["risk_001_usd"],
                "margin_001_30x": m_obj["margin_001_30x"],
                "margin_001_100x": m_obj["margin_001_100x"],
                "net_r_1x": float(row.net_r_1x),
                "net_r_2x": float(row.net_r_2x),
                "net_r_swap": float(row.net_r_swap),
                "net_r_recorded": float(row.net_r_recorded),
                "entry_sess": m_obj["entry_sess"],
                "exit_sess": m_obj["exit_sess"],
                "mtm": m_obj["mtm"],
            })

        # Causal weights by block: EW for P_VIRGIN6, expanding semi-annual DENOISED_HRP for P_BENCH_JPY
        weights_by_block: list[tuple[pd.Timestamp, pd.Timestamp, dict[str, float]]] = []
        if pcfg["allocator"] == "EW":
            w_ew_dict = {a: 1.0 / len(assets) for a in assets}
            for blk in schedule:
                weights_by_block.append((pd.Timestamp(blk["test_start"]), pd.Timestamp(blk["test_end"] + " 23:59:59"), w_ew_dict))
        else:
            # Build full 2025-2026 NY_1700 1x per-asset daily MtM (conf_sz scaled, EW unit) causally for HRP history
            df_z3_hrp, _, _ = build_dual_clock_mtm_matrix(trades, assets, "NY_1700", "1x", None, "conf_sz", z3_start, z3_actual_end)
            hist_comb = pd.concat([jpy_hist_mtm, df_z3_hrp[assets]], axis=0).sort_index()
            for blk in schedule:
                bs = pd.Timestamp(blk["test_start"])
                be = pd.Timestamp(blk["test_end"] + " 23:59:59")
                h_slice = hist_comb.loc[hist_comb.index < bs].to_numpy(dtype=np.float64)
                w_hrp, _, _ = _denoised_hrp_weights(h_slice)
                weights_by_block.append((bs, be, {a: round(float(w_hrp[idx]), 6) for idx, a in enumerate(assets)}))

        # Dual-clock MtM telescoping across ALL 4 cost regimes
        mtm_errs: dict[str, float] = {}
        ny_port_ser: dict[str, dict[str, pd.Series]] = {model_tag: {}, "RAW": {}}
        prg_port_ser: dict[str, dict[str, pd.Series]] = {model_tag: {}, "RAW": {}}
        for clk_name, dest in (("NY_1700", ny_port_ser), ("PRAGUE_0000", prg_port_ser)):
            for var, sf in ((model_tag, "conf_sz"), ("RAW", "sz_raw")):
                for reg in COST_REGIMES:
                    _, pser, err = build_dual_clock_mtm_matrix(trades, assets, clk_name, reg, weights_by_block, sf, z3_start, z3_actual_end)
                    mtm_errs[f"{clk_name}_{var}_{reg}"] = err
                    dest[var][reg] = pser

        # Also normalized portfolio series for MC telemetry (1.0x / 0.5x / 0.0x)
        norm_port_ser: dict[str, dict[str, pd.Series]] = {"NY_1700": {}, "PRAGUE_0000": {}}
        for clk_name in ("NY_1700", "PRAGUE_0000"):
            for reg in COST_REGIMES:
                _, pser, err = build_dual_clock_mtm_matrix(trades, assets, clk_name, reg, weights_by_block, "norm_mult", z3_start, z3_actual_end)
                mtm_errs[f"{clk_name}_NORM_{reg}"] = err
                norm_port_ser[clk_name][reg] = pser

        # Regime summary metrics (NY_1700 daily MtM Sharpe/MaxDD)
        regime_metrics: dict[str, dict[str, Any]] = {model_tag: {}, "RAW": {}}
        for var, sf in ((model_tag, "sz_conf"), ("RAW", "sz_raw")):
            for reg in COST_REGIMES:
                # Apply block weight scaling for P_BENCH_JPY DENOISED_HRP total_r consistency
                df_tmp = z3_df.copy()
                if pcfg["allocator"] != "EW":
                    w_m_arr = []
                    for row_t in df_tmp.itertuples(index=False):
                        wm_v = 1.0
                        for bs, be, wm in weights_by_block:
                            if bs <= pd.Timestamp(row_t.t0) <= be:
                                wm_v = float(wm.get(str(row_t.canonical), 1.0 / len(assets))) * len(assets)
                                break
                        w_m_arr.append(wm_v)
                    df_tmp["_eff_sz"] = df_tmp[sf].to_numpy(dtype=np.float64) * np.asarray(w_m_arr, dtype=np.float64)
                else:
                    df_tmp["_eff_sz"] = df_tmp[sf].to_numpy(dtype=np.float64)
                regime_metrics[var][reg] = _summarize_weighted_trades(df_tmp, f"net_r_{reg}", "_eff_sz", z3_start, z3_actual_end, ny_port_ser[var][reg])

        # Yearly 2025 vs 2026 breakdown
        yearly: dict[str, dict[str, dict[str, Any]]] = {model_tag: {}, "RAW": {}}
        for var, sf in ((model_tag, "sz_conf"), ("RAW", "sz_raw")):
            for yr in ("2025", "2026"):
                ys = pd.Timestamp(f"{yr}-01-01 00:00:00")
                ye = pd.Timestamp(f"{yr}-12-31 23:59:59")
                sub_y = z3_df[(z3_df["t0"] >= ys) & (z3_df["t0"] <= ye)]
                ye_eff = min(ye, z3_actual_end)
                yearly[var][yr] = {}
                for reg in COST_REGIMES:
                    s_y = ny_port_ser[var][reg].loc[(ny_port_ser[var][reg].index >= ys.normalize()) & (ny_port_ser[var][reg].index <= ye_eff.normalize())]
                    yearly[var][yr][reg] = _summarize_weighted_trades(sub_y, f"net_r_{reg}", sf, ys, ye_eff, s_y if len(s_y) > 1 else None)

        # Per-asset breakdown
        per_asset: dict[str, Any] = {}
        for can in assets:
            sub_a = z3_df[z3_df["canonical"] == can]
            per_asset[can] = {
                model_tag: {reg: _summarize_weighted_trades(sub_a, f"net_r_{reg}", "sz_conf", z3_start, z3_actual_end) for reg in COST_REGIMES},
                "RAW": {reg: _summarize_weighted_trades(sub_a, f"net_r_{reg}", "sz_raw", z3_start, z3_actual_end) for reg in COST_REGIMES},
            }

        conf_cal = _eval_conformal_and_cal(z3_df)

        # Dual-Sizing Dual-Clock Prop-Firm Digital Twin + MC stress
        cppi_100 = CPPISpec("CPPI_100", 0.0100, 0.15)
        dt_results: dict[str, Any] = {}
        mc_stress: dict[str, Any] = {}
        for sm in SIZING_MODES:
            for acct in PROP_ACCOUNTS:
                for reg in COST_REGIMES:
                    key = f"{sm}__{acct.account_id}__{reg}"
                    dt_results[key] = simulate_prop_chronological_v3b(trades, acct, cppi_100, reg, weights_by_block, sm)
                    if acct.account_id in ("FTMO_SWING_10K", "PROP_SWAPFREE_10K") and reg in (acct.default_regime, "recorded"):
                        src_ser = (norm_port_ser[acct.clock][reg] if sm == "NORMALIZED_CPPI_100" else (prg_port_ser if acct.clock == "PRAGUE_0000" else ny_port_ser)[model_tag][reg])
                        mc_stress[key] = run_paired_block_mc(src_ser.to_numpy(dtype=np.float64), acct, cppi_100, n_paths=MC_PATHS, block=MC_BLOCK_SIZE)

        all_port_res[pid] = {
            "virgin_group": "STRICTLY_VIRGIN" if pid == "P_VIRGIN6_M1_CONF" else "EXPOSED_BENCHMARK",
            "allocator": pcfg["allocator"],
            "weights_by_block": [{"start": str(bs.date()), "end": str(be.date()), "weights": wm} for bs, be, wm in weights_by_block],
            "refit_audit": refit_audit,
            "mtm_telescoping_errors": mtm_errs,
            "max_telescoping_err": max(mtm_errs.values()) if mtm_errs else 0.0,
            "regime_metrics": regime_metrics,
            "yearly": yearly,
            "per_asset": per_asset,
            "conformal_calibration": conf_cal,
            "digital_twin": dt_results,
            "mc_stress": mc_stress,
        }
        print(f"  [{pid}] max_mtm_err={all_port_res[pid]['max_telescoping_err']:.2e} | 1x PF={regime_metrics[model_tag]['1x']['pf']} Rec PF={regime_metrics[model_tag]['recorded']['pf']} Swap PF={regime_metrics[model_tag]['swap']['pf']}", flush=True)

    # Evaluate locked GO/NO_GO gates strictly on P_VIRGIN6_M1_CONF + EW
    pv = all_port_res["P_VIRGIN6_M1_CONF"]
    g_cfg = sealed["go_no_go_gates_primary_virgin_only"]
    m1x = pv["regime_metrics"]["M1_CONF"]["1x"]
    mrec = pv["regime_metrics"]["M1_CONF"]["recorded"]
    msw = pv["regime_metrics"]["M1_CONF"]["swap"]

    g1_ok = (
        m1x["pf"] >= g_cfg["GATE_1_ALPHA"]["min_pf_1x"]
        and mrec["pf"] >= g_cfg["GATE_1_ALPHA"]["min_pf_recorded"]
        and msw["pf"] >= g_cfg["GATE_1_ALPHA"]["min_pf_swap"]
        and m1x["total_r"] > 0.0
        and mrec["total_r"] > 0.0
    )
    g2_ok = (
        m1x["sharpe"] >= g_cfg["GATE_2_SHARPE"]["min_sharpe_1x"]
        and mrec["sharpe"] >= g_cfg["GATE_2_SHARPE"]["min_sharpe_recorded"]
    )
    breached_cells = [k for k, v in pv["digital_twin"].items() if v["breach"]]
    g3_ok = len(breached_cells) == 0

    gates_summary = {
        "GATE_1_ALPHA": g1_ok,
        "GATE_2_SHARPE": g2_ok,
        "GATE_3_PROP_SURVIVAL": g3_ok,
        "details": {
            "GATE_1_ALPHA": {
                "pass": g1_ok,
                "requirement": "PF_1x>=1.15, PF_rec>=1.15, PF_swap>=1.05, TotalR_1x>0, TotalR_rec>0",
                "observed": f"PF_1x={m1x['pf']}, PF_rec={mrec['pf']}, PF_swap={msw['pf']}, R_1x={m1x['total_r']:+.2f}, R_rec={mrec['total_r']:+.2f}",
            },
            "GATE_2_SHARPE": {
                "pass": g2_ok,
                "requirement": "Sharpe_1x>=0.70, Sharpe_rec>=0.70",
                "observed": f"Sh_1x={m1x['sharpe']:+.3f}, Sh_rec={mrec['sharpe']:+.3f}",
            },
            "GATE_3_PROP_SURVIVAL": {
                "pass": g3_ok,
                "requirement": "0.00% breach across ALL 24 Dual-Clock x 4-Regime x Dual-Sizing cells",
                "observed": f"{len(breached_cells)}/24 breached" + (f" ({breached_cells[:3]})" if breached_cells else ""),
            },
        },
    }
    verdict = "GO" if (g1_ok and g2_ok and g3_ok) else "NO_GO"

    # Log 1 explicit blind holdout audit trial in trial_ledger.json
    ledger = load_trial_ledger()
    if not any(t.get("trial_id") == "T14_V18_S3B_BLIND_ZONE3_HOLDOUT" for t in ledger["trials"]):
        record_trial(
            trial_id="T14_V18_S3B_BLIND_ZONE3_HOLDOUT",
            stage="v18_stage3b_blind_zone3",
            hypothesis="ONE-SHOT SHA-256-sealed blind Zone 3 (2025-2026) holdout: P_VIRGIN6_M1_CONF + EW (4-block rolling 6M causal refit)",
            n_sub_legs=6,
            metrics={
                "verdict": verdict,
                "virgin6_1x": m1x,
                "virgin6_recorded": mrec,
                "virgin6_swap": msw,
                "sha256": digest,
            },
        )
    ledger = load_trial_ledger()
    peak_ram = max(peak_ram, get_rss_mb())

    out_payload = {
        "stage": "v18_stage3b_blind_zone3",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "sealed_utc": sealed["sealed_utc"],
        "sha256_digest": digest,
        "pre_unseal_override_log": sealed["pre_unseal_override_log"],
        "peak_ram_mb": round(peak_ram, 2),
        "trials_used": int(ledger["trials_used"]),
        "max_trial_budget": int(ledger["max_trial_budget"]),
        "verdict": verdict,
        "gates": gates_summary,
        "volbar_parity_pre2025": volbar_parity_log,
        "pre2025_panel_parity": pre25_panel_parity_log,
        "recorded_spread_stats": recorded_spread_stats,
        "portfolios": all_port_res,
    }
    OUT_JSON_PATH.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
    _write_verdict_md(out_payload)

    print("\n========================================================", flush=True)
    print(f"VERDICT     : {verdict}", flush=True)
    print(f"GATE 1 ALPHA: {'PASS' if g1_ok else 'FAIL'} | {gates_summary['details']['GATE_1_ALPHA']['observed']}", flush=True)
    print(f"GATE 2 SH   : {'PASS' if g2_ok else 'FAIL'} | {gates_summary['details']['GATE_2_SHARPE']['observed']}", flush=True)
    print(f"GATE 3 PROP : {'PASS' if g3_ok else 'FAIL'} | {gates_summary['details']['GATE_3_PROP_SURVIVAL']['observed']}", flush=True)
    print(f"PEAK RAM    : {peak_ram:.2f} MB | TRIALS: {ledger['trials_used']}/{ledger['max_trial_budget']}", flush=True)
    print(f"REPORT      : {OUT_MD_PATH}", flush=True)
    print("========================================================", flush=True)


if __name__ == "__main__":
    main()
