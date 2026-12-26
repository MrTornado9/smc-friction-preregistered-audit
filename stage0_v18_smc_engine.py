"""
Aurion v18 AltData + SMC/ICT AI Lab — Module B: Deterministic Zero-Repaint SMC/ICT Engine.

Replicates and upgrades Oukhouya, Aboutabit & Hafidi (Informatica, Vol. 50, No. 13, 2026)
with 100% causal, closed-bar-only, zero-look-ahead primitives:
1. Confirmed swing pivots published STRICTLY at bar t = p + R (never stamped back at p).
2. Liquidity sweeps: swing pool (paper Sec. 3.2 exact formula) + PDH/PDL + Asian 00:00-07:00 UTC.
3. Displacement ratio |C-O|/ATR and sweep displacement gate.
4. Causal BOS / CHoCH with explicit 1-bar confirmation lag (paper Sec. 3.2: I_BOS,t+1 <- I_BOS,t).
5. Unmitigated Fair Value Gaps (FVG) + exact exponential freshness decay f_t^FVG = exp(-la*a_t)*exp(-ld*d_t).
6. Causal Order Blocks (OB) + exact exponential freshness decay f_t^OB = exp(-ea*a_t)*exp(-ed*d_t).
7. Dealing Range & OTE_t [0.62, 0.79] retracement zone (paper Sec. 3.5).
8. DST-aware Kill-Zones (America/New_York & Europe/London) + 16:50-17:15 NY rollover blackout
   + Europe/Prague (00:00 CET/CEST) FTMO 2-Step Swing trading-day reset.

Strictly ZERO .bfill(), ZERO ML, ZERO future information.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from v18_config import (
    NY_TZ,
    PRAGUE_TZ,
    assert_zone3_locked,
    get_ny_trading_day,
    get_prague_trading_day,
    utc_naive_to_tz,
)


@dataclass(frozen=True)
class SMCConfig:
    atr_period: int = 14
    pivot_left: int = 3          # CONFIGURABLE_DEFAULT
    pivot_right: int = 3         # CONFIGURABLE_DEFAULT (confirmed strictly at t = p + R)
    disp_tau: float = 1.0        # CONFIGURABLE_DEFAULT (|C-O|/ATR >= tau)
    body_ratio_min: float = 0.60 # CONFIGURABLE_DEFAULT (sweep displacement gate)
    range_atr_min: float = 1.10  # CONFIGURABLE_DEFAULT (sweep displacement gate)
    fvg_min_atr: float = 0.25    # CONFIGURABLE_DEFAULT
    fvg_max_age_bars: int = 48   # CONFIGURABLE_DEFAULT
    ob_max_age_bars: int = 48    # CONFIGURABLE_DEFAULT
    ob_lookback_bars: int = 6    # CONFIGURABLE_DEFAULT
    lambda_a: float = 1.0 / 24.0 # CONFIGURABLE_DEFAULT (age decay per hour)
    lambda_d: float = 0.50       # CONFIGURABLE_DEFAULT (ATR-normalized distance decay)
    eta_a: float = 1.0 / 24.0    # CONFIGURABLE_DEFAULT
    eta_d: float = 0.50          # CONFIGURABLE_DEFAULT
    ote_lo: float = 0.62         # VERIFIED_FROM_PAPER (Sec. 3.5)
    ote_hi: float = 0.79         # VERIFIED_FROM_PAPER (Sec. 3.5)


def compute_causal_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    pc = df["close"].astype(float).shift(1)
    tr = pd.concat([(h - l), (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def _best_freshness(
    zones: list[tuple[float, float, int, float]],
    close_px: float,
    atr_px: float,
    cur_ts_s: float,
    decay_a: float,
    decay_d: float,
) -> tuple[float, float, float]:
    """Return (max_freshness, lo_of_freshest, hi_of_freshest) across active unmitigated zones."""
    if not zones or not math.isfinite(atr_px) or atr_px <= 0.0:
        return 0.0, np.nan, np.nan
    best_f = 0.0
    best_lo = np.nan
    best_hi = np.nan
    for lo, hi, _born_idx, born_ts_s in zones:
        age_h = max(0.0, (cur_ts_s - born_ts_s) / 3600.0)
        mid = 0.5 * (lo + hi)
        dist_atr = abs(close_px - mid) / atr_px
        score = math.exp(-decay_a * age_h) * math.exp(-decay_d * dist_atr)
        if score >= best_f:
            best_f = score
            best_lo = lo
            best_hi = hi
    return best_f, best_lo, best_hi


def extract_smc_primitives(df: pd.DataFrame, cfg: SMCConfig | None = None, enforce_dev_lock: bool = True) -> pd.DataFrame:
    """Extract deterministic, strictly causal, zero-repaint SMC/ICT primitives from OHLC bars."""
    c_cfg = cfg or SMCConfig()
    if enforce_dev_lock:
        assert_zone3_locked(df, "smc_engine_input")

    work = df.copy()
    work["time"] = pd.to_datetime(work["time"])
    if getattr(work["time"].dt, "tz", None) is not None:
        work["time"] = work["time"].dt.tz_convert("UTC").dt.tz_localize(None)
    work = work.sort_values("time").reset_index(drop=True)

    n = len(work)
    if n == 0:
        return work

    o = work["open"].to_numpy(dtype=np.float64)
    h = work["high"].to_numpy(dtype=np.float64)
    l = work["low"].to_numpy(dtype=np.float64)
    c = work["close"].to_numpy(dtype=np.float64)
    atr_s = compute_causal_atr(work, c_cfg.atr_period)
    atr = atr_s.to_numpy(dtype=np.float64)

    ts_utc = work["time"]
    ts_s = (ts_utc - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy(dtype=np.float64)
    utc_days = ts_utc.dt.strftime("%Y-%m-%d").to_numpy()
    utc_hours = ts_utc.dt.hour.to_numpy()

    # DST-aware Kill-Zones & blackout windows
    ny_dt = utc_naive_to_tz(ts_utc, NY_TZ)
    ny_hhmm = (ny_dt.dt.hour * 100 + ny_dt.dt.minute).to_numpy()
    kz_london_open = (ny_hhmm >= 200) & (ny_hhmm < 500)
    kz_ny_am = (ny_hhmm >= 700) & (ny_hhmm < 1100)
    kz_overlap = (ny_hhmm >= 800) & (ny_hhmm < 1100)
    in_killzone = kz_london_open | kz_ny_am
    is_ny_rollover_blackout = (ny_hhmm >= 1650) & (ny_hhmm < 1715)
    ny_trading_day = get_ny_trading_day(ts_utc).to_numpy()
    prague_trading_day = get_prague_trading_day(ts_utc).to_numpy()

    # Output arrays
    conf_sh = np.full(n, np.nan)
    conf_sl = np.full(n, np.nan)
    pivot_high_event = np.zeros(n, dtype=np.int8)
    pivot_low_event = np.zeros(n, dtype=np.int8)

    pdh_arr = np.full(n, np.nan)
    pdl_arr = np.full(n, np.nan)
    asian_h_arr = np.full(n, np.nan)
    asian_l_arr = np.full(n, np.nan)

    swp_swing_bull = np.zeros(n, dtype=np.int8)
    swp_swing_bear = np.zeros(n, dtype=np.int8)
    swp_pdhl_bull = np.zeros(n, dtype=np.int8)
    swp_pdhl_bear = np.zeros(n, dtype=np.int8)
    swp_asian_bull = np.zeros(n, dtype=np.int8)
    swp_asian_bear = np.zeros(n, dtype=np.int8)
    sweep_ref_bull = np.full(n, np.nan)
    sweep_ref_bear = np.full(n, np.nan)

    bos_bull_raw = np.zeros(n, dtype=np.int8)
    bos_bear_raw = np.zeros(n, dtype=np.int8)
    choch_bull_raw = np.zeros(n, dtype=np.int8)
    choch_bear_raw = np.zeros(n, dtype=np.int8)
    ms_dir = np.zeros(n, dtype=np.int8)

    fvg_bull_new = np.zeros(n, dtype=np.int8)
    fvg_bear_new = np.zeros(n, dtype=np.int8)
    f_fvg_bull = np.zeros(n, dtype=np.float64)
    f_fvg_bear = np.zeros(n, dtype=np.float64)
    active_fvg_bull_lo = np.full(n, np.nan)
    active_fvg_bull_hi = np.full(n, np.nan)
    active_fvg_bear_lo = np.full(n, np.nan)
    active_fvg_bear_hi = np.full(n, np.nan)
    n_active_fvg_bull = np.zeros(n, dtype=np.int32)
    n_active_fvg_bear = np.zeros(n, dtype=np.int32)
    fvg_bull_retest = np.zeros(n, dtype=np.int8)
    fvg_bear_retest = np.zeros(n, dtype=np.int8)
    fvg_bull_retest_lo = np.full(n, np.nan)
    fvg_bear_retest_hi = np.full(n, np.nan)

    ob_bull_new = np.zeros(n, dtype=np.int8)
    ob_bear_new = np.zeros(n, dtype=np.int8)
    f_ob_bull = np.zeros(n, dtype=np.float64)
    f_ob_bear = np.zeros(n, dtype=np.float64)
    n_active_ob_bull = np.zeros(n, dtype=np.int32)
    n_active_ob_bear = np.zeros(n, dtype=np.int32)

    ote_bull = np.zeros(n, dtype=np.int8)
    ote_bear = np.zeros(n, dtype=np.int8)
    prem_disc_pos = np.full(n, np.nan)

    # Bar-level displacement metrics (strictly bar t closed)
    body = np.abs(c - o)
    rng = h - l
    with np.errstate(divide="ignore", invalid="ignore"):
        body_to_range = np.where(rng > 0.0, body / rng, 0.0)
        disp_ratio = np.where(np.isfinite(atr) & (atr > 0.0), body / atr, np.nan)
    paper_disp_flag = (np.isfinite(disp_ratio) & (disp_ratio >= c_cfg.disp_tau)).astype(np.int8)
    has_displacement = (
        (body_to_range >= c_cfg.body_ratio_min)
        | (np.isfinite(atr) & (atr > 0.0) & (rng >= c_cfg.range_atr_min * atr))
    ).astype(np.int8)

    # Running strictly causal states
    cur_sh = np.nan
    cur_sl = np.nan
    last_broken_sh = np.nan
    last_broken_sl = np.nan
    cur_ms_dir = 0

    cur_utc_day = ""
    day_h = -np.inf
    day_l = np.inf
    prev_day_h = np.nan
    prev_day_l = np.nan
    as_h = -np.inf
    as_l = np.inf
    has_asian = False

    bull_fvgs: list[tuple[float, float, int, float]] = []
    bear_fvgs: list[tuple[float, float, int, float]] = []
    bull_obs: list[tuple[float, float, int, float]] = []
    bear_obs: list[tuple[float, float, int, float]] = []

    L = c_cfg.pivot_left
    R = c_cfg.pivot_right

    for t in range(n):
        ht = h[t]
        lt = l[t]
        ct = c[t]
        ot = o[t]
        at = atr[t]
        ts_t = ts_s[t]
        day_t = utc_days[t]
        hr_t = utc_hours[t]

        # 1) Causal daily rollover for PDH/PDL and Asian pool (00:00-07:00 UTC)
        if day_t != cur_utc_day:
            if cur_utc_day != "":
                prev_day_h = day_h
                prev_day_l = day_l
            cur_utc_day = day_t
            day_h = ht
            day_l = lt
            as_h = -np.inf
            as_l = np.inf
            has_asian = False
        else:
            if ht > day_h:
                day_h = ht
            if lt < day_l:
                day_l = lt

        if hr_t < 7:
            if ht > as_h:
                as_h = ht
            if lt < as_l:
                as_l = lt
            has_asian = True
            cur_as_h = np.nan
            cur_as_l = np.nan
        else:
            cur_as_h = as_h if has_asian and math.isfinite(as_h) else np.nan
            cur_as_l = as_l if has_asian and math.isfinite(as_l) else np.nan

        pdh_arr[t] = prev_day_h
        pdl_arr[t] = prev_day_l
        asian_h_arr[t] = cur_as_h
        asian_l_arr[t] = cur_as_l

        # Prior confirmed swings available BEFORE bar t updates
        prev_sh = cur_sh
        prev_sl = cur_sl

        # 2) Check liquidity sweeps against strictly prior causal pools
        bull_refs: list[float] = []
        bear_refs: list[float] = []
        if math.isfinite(prev_sl) and lt < prev_sl and ct > prev_sl:
            swp_swing_bull[t] = 1
            bull_refs.append(prev_sl)
        if math.isfinite(prev_sh) and ht > prev_sh and ct < prev_sh:
            swp_swing_bear[t] = 1
            bear_refs.append(prev_sh)

        if math.isfinite(prev_day_l) and lt < prev_day_l and ct > prev_day_l:
            swp_pdhl_bull[t] = 1
            bull_refs.append(prev_day_l)
        if math.isfinite(prev_day_h) and ht > prev_day_h and ct < prev_day_h:
            swp_pdhl_bear[t] = 1
            bear_refs.append(prev_day_h)

        if math.isfinite(cur_as_l) and lt < cur_as_l and ct > cur_as_l:
            swp_asian_bull[t] = 1
            bull_refs.append(cur_as_l)
        if math.isfinite(cur_as_h) and ht > cur_as_h and ct < cur_as_h:
            swp_asian_bear[t] = 1
            bear_refs.append(cur_as_h)

        if bull_refs:
            sweep_ref_bull[t] = min(bull_refs)
        if bear_refs:
            sweep_ref_bear[t] = max(bear_refs)

        # 3) BOS / CHoCH body-close break beyond already-confirmed prior swing
        if math.isfinite(prev_sh) and ct > prev_sh and (not math.isfinite(last_broken_sh) or prev_sh != last_broken_sh):
            if cur_ms_dir == -1:
                choch_bull_raw[t] = 1
            else:
                bos_bull_raw[t] = 1
            cur_ms_dir = 1
            last_broken_sh = prev_sh
        elif math.isfinite(prev_sl) and ct < prev_sl and (not math.isfinite(last_broken_sl) or prev_sl != last_broken_sl):
            if cur_ms_dir == 1:
                choch_bear_raw[t] = 1
            else:
                bos_bear_raw[t] = 1
            cur_ms_dir = -1
            last_broken_sl = prev_sl
        ms_dir[t] = cur_ms_dir

        # 4) Mitigate/expire existing unmitigated FVGs & detect retests strictly BEFORE adding new bar-t FVG
        new_bull_fvgs: list[tuple[float, float, int, float]] = []
        best_ret_bull_lo = np.nan
        for lo_z, hi_z, born_i, born_ts in bull_fvgs:
            if (t - born_i) > c_cfg.fvg_max_age_bars:
                continue
            if lt <= hi_z and ct >= lo_z and ct > ot:
                fvg_bull_retest[t] = 1
                if not math.isfinite(best_ret_bull_lo) or lo_z < best_ret_bull_lo:
                    best_ret_bull_lo = lo_z
            if lt <= lo_z:
                # Fully mitigated / invalidated
                continue
            new_bull_fvgs.append((lo_z, hi_z, born_i, born_ts))
        bull_fvgs = new_bull_fvgs
        fvg_bull_retest_lo[t] = best_ret_bull_lo

        new_bear_fvgs: list[tuple[float, float, int, float]] = []
        best_ret_bear_hi = np.nan
        for lo_z, hi_z, born_i, born_ts in bear_fvgs:
            if (t - born_i) > c_cfg.fvg_max_age_bars:
                continue
            if ht >= lo_z and ct <= hi_z and ct < ot:
                fvg_bear_retest[t] = 1
                if not math.isfinite(best_ret_bear_hi) or hi_z > best_ret_bear_hi:
                    best_ret_bear_hi = hi_z
            if ht >= hi_z:
                continue
            new_bear_fvgs.append((lo_z, hi_z, born_i, born_ts))
        bear_fvgs = new_bear_fvgs
        fvg_bear_retest_hi[t] = best_ret_bear_hi

        # Detect new 3-bar FVG strictly at close of bar t
        if t >= 2 and math.isfinite(at) and at > 0.0:
            if lt > h[t - 2] and (lt - h[t - 2]) >= c_cfg.fvg_min_atr * at:
                bull_fvgs.append((float(h[t - 2]), float(lt), t, ts_t))
                fvg_bull_new[t] = 1
            elif ht < l[t - 2] and (l[t - 2] - ht) >= c_cfg.fvg_min_atr * at:
                bear_fvgs.append((float(ht), float(l[t - 2]), t, ts_t))
                fvg_bear_new[t] = 1

        n_active_fvg_bull[t] = len(bull_fvgs)
        n_active_fvg_bear[t] = len(bear_fvgs)
        fb, blo, bhi = _best_freshness(bull_fvgs, ct, at, ts_t, c_cfg.lambda_a, c_cfg.lambda_d)
        f_fvg_bull[t] = fb
        active_fvg_bull_lo[t] = blo
        active_fvg_bull_hi[t] = bhi

        fs, slo, shi = _best_freshness(bear_fvgs, ct, at, ts_t, c_cfg.lambda_a, c_cfg.lambda_d)
        f_fvg_bear[t] = fs
        active_fvg_bear_lo[t] = slo
        active_fvg_bear_hi[t] = shi

        # 5) Mitigate/expire existing OBs & detect new OB on displacement candle t (Oukhouya Sec. 3.4)
        bull_obs = [
            z for z in bull_obs
            if (t - z[2]) <= c_cfg.ob_max_age_bars and lt > z[0]
        ]
        bear_obs = [
            z for z in bear_obs
            if (t - z[2]) <= c_cfg.ob_max_age_bars and ht < z[1]
        ]
        if paper_disp_flag[t] == 1 and t >= 1:
            if ct > ot:  # Bullish displacement -> last bearish candle before t
                for j in range(t - 1, max(-1, t - 1 - c_cfg.ob_lookback_bars), -1):
                    if c[j] < o[j]:
                        bull_obs.append((float(min(o[j], c[j])), float(max(o[j], c[j])), t, ts_t))
                        ob_bull_new[t] = 1
                        break
            elif ct < ot:  # Bearish displacement -> last bullish candle before t
                for j in range(t - 1, max(-1, t - 1 - c_cfg.ob_lookback_bars), -1):
                    if c[j] > o[j]:
                        bear_obs.append((float(min(o[j], c[j])), float(max(o[j], c[j])), t, ts_t))
                        ob_bear_new[t] = 1
                        break

        n_active_ob_bull[t] = len(bull_obs)
        n_active_ob_bear[t] = len(bear_obs)
        f_ob_bull[t], _, _ = _best_freshness(bull_obs, ct, at, ts_t, c_cfg.eta_a, c_cfg.eta_d)
        f_ob_bear[t], _, _ = _best_freshness(bear_obs, ct, at, ts_t, c_cfg.eta_a, c_cfg.eta_d)

        # 6) Causal confirmed pivot publication STRICTLY at t = p + R (using only [p-L .. p+R], all <= t!)
        p = t - R
        if p >= L:
            hp = h[p]
            lp = l[p]
            is_ph = True
            is_pl = True
            for k in range(p - L, t + 1):
                if k == p:
                    continue
                if h[k] >= hp:
                    is_ph = False
                if l[k] <= lp:
                    is_pl = False
                if not is_ph and not is_pl:
                    break
            if is_ph:
                cur_sh = float(hp)
                pivot_high_event[t] = 1
            if is_pl:
                cur_sl = float(lp)
                pivot_low_event[t] = 1

        conf_sh[t] = cur_sh
        conf_sl[t] = cur_sl

        # 7) Causal Dealing Range & OTE_t [0.62, 0.79] (Oukhouya Sec. 3.5)
        if math.isfinite(cur_sh) and math.isfinite(cur_sl) and cur_sh > cur_sl:
            span = cur_sh - cur_sl
            prem_disc_pos[t] = (ct - cur_sl) / span
            bull_lo = cur_sh - c_cfg.ote_hi * span
            bull_hi = cur_sh - c_cfg.ote_lo * span
            bear_lo = cur_sl + c_cfg.ote_lo * span
            bear_hi = cur_sl + c_cfg.ote_hi * span
            if bull_lo <= ct <= bull_hi:
                ote_bull[t] = 1
            if bear_lo <= ct <= bear_hi:
                ote_bear[t] = 1

    # Explicit 1-bar confirmation lag for BOS/CHoCH eligibility (Oukhouya Sec. 3.2: I_BOS,t+1 <- I_BOS,t)
    bos_bull_eligible = np.zeros(n, dtype=np.int8)
    bos_bear_eligible = np.zeros(n, dtype=np.int8)
    choch_bull_eligible = np.zeros(n, dtype=np.int8)
    choch_bear_eligible = np.zeros(n, dtype=np.int8)
    if n > 1:
        bos_bull_eligible[1:] = bos_bull_raw[:-1]
        bos_bear_eligible[1:] = bos_bear_raw[:-1]
        choch_bull_eligible[1:] = choch_bull_raw[:-1]
        choch_bear_eligible[1:] = choch_bear_raw[:-1]
    ms_break_eligible = ((bos_bull_eligible | bos_bear_eligible | choch_bull_eligible | choch_bear_eligible) > 0).astype(np.int8)

    work["atr14"] = atr_s
    work["body_to_range"] = body_to_range
    work["disp_ratio"] = disp_ratio
    work["paper_disp_flag"] = paper_disp_flag
    work["has_displacement"] = has_displacement

    work["conf_swing_high"] = conf_sh
    work["conf_swing_low"] = conf_sl
    work["pivot_high_event"] = pivot_high_event
    work["pivot_low_event"] = pivot_low_event

    work["pdh"] = pdh_arr
    work["pdl"] = pdl_arr
    work["asian_high"] = asian_h_arr
    work["asian_low"] = asian_l_arr

    work["swp_swing_bull"] = swp_swing_bull
    work["swp_swing_bear"] = swp_swing_bear
    work["swp_pdhl_bull"] = swp_pdhl_bull
    work["swp_pdhl_bear"] = swp_pdhl_bear
    work["swp_asian_bull"] = swp_asian_bull
    work["swp_asian_bear"] = swp_asian_bear
    work["bull_sweep"] = ((swp_swing_bull | swp_pdhl_bull | swp_asian_bull) > 0).astype(np.int8)
    work["bear_sweep"] = ((swp_swing_bear | swp_pdhl_bear | swp_asian_bear) > 0).astype(np.int8)
    work["sweep_ref_bull"] = sweep_ref_bull
    work["sweep_ref_bear"] = sweep_ref_bear

    work["bos_bull_raw"] = bos_bull_raw
    work["bos_bear_raw"] = bos_bear_raw
    work["choch_bull_raw"] = choch_bull_raw
    work["choch_bear_raw"] = choch_bear_raw
    work["bos_bull_eligible"] = bos_bull_eligible
    work["bos_bear_eligible"] = bos_bear_eligible
    work["choch_bull_eligible"] = choch_bull_eligible
    work["choch_bear_eligible"] = choch_bear_eligible
    work["ms_break_eligible"] = ms_break_eligible
    work["ms_dir"] = ms_dir

    work["fvg_bull_new"] = fvg_bull_new
    work["fvg_bear_new"] = fvg_bear_new
    work["f_fvg_bull"] = f_fvg_bull
    work["f_fvg_bear"] = f_fvg_bear
    work["active_fvg_bull_lo"] = active_fvg_bull_lo
    work["active_fvg_bull_hi"] = active_fvg_bull_hi
    work["active_fvg_bear_lo"] = active_fvg_bear_lo
    work["active_fvg_bear_hi"] = active_fvg_bear_hi
    work["n_active_fvg_bull"] = n_active_fvg_bull
    work["n_active_fvg_bear"] = n_active_fvg_bear
    work["fvg_bull_retest"] = fvg_bull_retest
    work["fvg_bear_retest"] = fvg_bear_retest
    work["fvg_bull_retest_lo"] = fvg_bull_retest_lo
    work["fvg_bear_retest_hi"] = fvg_bear_retest_hi

    work["ob_bull_new"] = ob_bull_new
    work["ob_bear_new"] = ob_bear_new
    work["f_ob_bull"] = f_ob_bull
    work["f_ob_bear"] = f_ob_bear
    work["n_active_ob_bull"] = n_active_ob_bull
    work["n_active_ob_bear"] = n_active_ob_bear

    work["ote_bull"] = ote_bull
    work["ote_bear"] = ote_bear
    work["premium_discount_pos"] = prem_disc_pos

    work["kz_london_open"] = kz_london_open.astype(np.int8)
    work["kz_ny_am"] = kz_ny_am.astype(np.int8)
    work["kz_overlap"] = kz_overlap.astype(np.int8)
    work["in_killzone"] = in_killzone.astype(np.int8)
    work["is_ny_rollover_blackout"] = is_ny_rollover_blackout.astype(np.int8)
    work["ny_trading_day"] = ny_trading_day
    work["prague_trading_day"] = prague_trading_day

    if enforce_dev_lock:
        assert_zone3_locked(work, "smc_engine_output")
    return work
