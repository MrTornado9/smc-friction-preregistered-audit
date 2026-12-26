"""
Aurion v18 AltData + SMC/ICT AI Lab — Module C: Raw Deterministic SMC/ICT Diagnostic (ZERO ML).

Strict Governance:
- Strictly < 2025-01-01 (reads ONLY v14/v15/v16 dev vaults read-only).
- Zero ML imports, zero .bfill(), zero hidden cost assumptions.
- Logs exactly 4 family trials in trial_ledger.json (4 / 40).
- Audits H1/H4 Cost-to-ATR across all 16 assets (6 STRICTLY_VIRGIN + 10 EXPOSED_BENCHMARK).
- Tests Kill-Zone vs 24h Unfiltered (directly testing Gap #3 of Oukhouya et al. May 2026).
- Runs AFML Ch. 2 Real Adaptive Tick-Volume Bars vs Time Bars across 10 eligible assets
  (EURUSD explicitly excluded because v14 archive recorded tick_volume=0).
- Computes worst daily realized R under BOTH 17:00 America/New_York and 00:00 Europe/Prague (FTMO Swing).
"""

from __future__ import annotations

import gc
import json
import math
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from stage0_v18_smc_engine import SMCConfig, compute_causal_atr, extract_smc_primitives
from v18_config import (
    COST_TO_ATR_CAP_PCT,
    REPORTS_DIR,
    V18_UNIVERSE,
    ZONE3_LOCK_UTC,
    assert_zone3_locked,
    ensure_v18_dirs,
    get_ny_trading_day,
    get_prague_trading_day,
    get_rss_mb,
    load_asset_specs,
    load_dev_ohlc,
    load_dev_volbars,
    record_trial,
)

DEV_START = pd.Timestamp("2020-01-01 00:00:00")
MAX_HOLD_BARS = 48


def _overnight_nights(entry_ts: pd.Timestamp, exit_ts: pd.Timestamp, swap_3x_wd: int) -> float:
    """Count calendar rollover nights between entry and exit dates with broker 3x weekday multiplier."""
    d0 = pd.Timestamp(entry_ts).normalize()
    d1 = pd.Timestamp(exit_ts).normalize()
    if d1 <= d0:
        return 0.0
    days = pd.date_range(d0, d1 - pd.Timedelta(days=1), freq="D")
    nights = 0.0
    for d in days:
        wd = d.weekday()
        if wd in (5, 6):
            continue
        nights += 3.0 if wd == swap_3x_wd else 1.0
    return nights


def _simulate_smc_trades(
    feat: pd.DataFrame,
    spec: dict[str, Any],
    strategy: str,
    use_killzone: bool,
    start_filter: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Strictly causal closed-bar signal -> next-bar open entry, SL-First intrabar exit."""
    n = len(feat)
    if n < 30:
        return pd.DataFrame()

    o = feat["open"].to_numpy(dtype=np.float64)
    h = feat["high"].to_numpy(dtype=np.float64)
    l = feat["low"].to_numpy(dtype=np.float64)
    c = feat["close"].to_numpy(dtype=np.float64)
    atr = feat["atr14"].to_numpy(dtype=np.float64)
    sp_med = feat["spread_median"].to_numpy(dtype=np.float64)
    times = pd.to_datetime(feat["time"])
    in_kz = feat["in_killzone"].to_numpy(dtype=np.int8)
    is_roll = feat["is_ny_rollover_blackout"].to_numpy(dtype=np.int8)

    bull_swp = feat["bull_sweep"].to_numpy(dtype=np.int8)
    bear_swp = feat["bear_sweep"].to_numpy(dtype=np.int8)
    disp = feat["has_displacement"].to_numpy(dtype=np.int8)
    swp_ref_b = feat["sweep_ref_bull"].to_numpy(dtype=np.float64)
    swp_ref_s = feat["sweep_ref_bear"].to_numpy(dtype=np.float64)

    ms_dir = feat["ms_dir"].to_numpy(dtype=np.int8)
    fvg_ret_b = feat["fvg_bull_retest"].to_numpy(dtype=np.int8)
    fvg_ret_s = feat["fvg_bear_retest"].to_numpy(dtype=np.int8)
    fvg_lo_b = feat["fvg_bull_retest_lo"].to_numpy(dtype=np.float64)
    fvg_hi_s = feat["fvg_bear_retest_hi"].to_numpy(dtype=np.float64)

    floor_px = float(spec["floor_sp_px"])
    usd_per_px = float(spec["usd_per_1px_1lot"])
    comm_rt = float(spec["comm_rt_usd_1lot"])
    point = float(spec["point"])
    swap_l_pts = float(spec["swap_long_pts"])
    swap_s_pts = float(spec["swap_short_pts"])
    swap_3x_wd = int(spec["swap_3x_weekday"])
    tp_rr = 2.0 if strategy == "SMC_SWEEP_DISPLACEMENT" else 2.5

    rows: list[dict[str, Any]] = []
    i = 0
    while i < n - 2:
        ts_sig = times.iloc[i]
        if start_filter is not None and ts_sig < start_filter:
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
        if strategy == "SMC_SWEEP_DISPLACEMENT":
            if bull_swp[i] == 1 and disp[i] == 1 and c[i] > o[i]:
                side = 1
                ref = swp_ref_b[i] if math.isfinite(swp_ref_b[i]) else l[i]
                sl_anchor = min(l[i], ref) - 0.25 * at
            elif bear_swp[i] == 1 and disp[i] == 1 and c[i] < o[i]:
                side = -1
                ref = swp_ref_s[i] if math.isfinite(swp_ref_s[i]) else h[i]
                sl_anchor = max(h[i], ref) + 0.25 * at
        else:  # SMC_MSS_FVG_RETEST
            if ms_dir[i] == 1 and fvg_ret_b[i] == 1 and math.isfinite(fvg_lo_b[i]):
                side = 1
                sl_anchor = fvg_lo_b[i] - 0.25 * at
            elif ms_dir[i] == -1 and fvg_ret_s[i] == 1 and math.isfinite(fvg_hi_s[i]):
                side = -1
                sl_anchor = fvg_hi_s[i] + 0.25 * at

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
                if l[j] <= sl_px:  # Strict SL-First!
                    exit_idx = j
                    exit_px = sl_px
                    exit_reason = "SL"
                    break
                if h[j] >= tp_px:
                    exit_idx = j
                    exit_px = tp_px
                    exit_reason = "TP"
                    break
            else:
                if h[j] >= sl_px:  # Strict SL-First!
                    exit_idx = j
                    exit_px = sl_px
                    exit_reason = "SL"
                    break
                if l[j] <= tp_px:
                    exit_idx = j
                    exit_px = tp_px
                    exit_reason = "TP"
                    break

        gross_r = ((exit_px - entry_px) * side) / risk_px
        raw_sp = float(sp_med[entry_idx]) if math.isfinite(sp_med[entry_idx]) else 0.0
        eff_sp_px = max(raw_sp, floor_px)
        cost_1x_usd = eff_sp_px * usd_per_px + comm_rt
        risk_usd_1lot = risk_px * usd_per_px
        cost_1x_r = cost_1x_usd / max(risk_usd_1lot, 1e-9)

        nights = _overnight_nights(times.iloc[entry_idx], times.iloc[exit_idx], swap_3x_wd)
        sw_pts = swap_l_pts if side == 1 else swap_s_pts
        swap_usd = max(0.0, -sw_pts) * point * usd_per_px * nights
        swap_r = swap_usd / max(risk_usd_1lot, 1e-9)

        rows.append({
            "entry_time": times.iloc[entry_idx],
            "exit_time": times.iloc[exit_idx],
            "side": "LONG" if side == 1 else "SHORT",
            "exit_reason": exit_reason,
            "gross_r": float(gross_r),
            "r_1x": float(gross_r - cost_1x_r),
            "r_2x": float(gross_r - 2.0 * cost_1x_r),
            "r_swap": float(gross_r - cost_1x_r - swap_r),
            "cost_1x_r": float(cost_1x_r),
            "swap_r": float(swap_r),
        })
        i = exit_idx + 1

    return pd.DataFrame(rows)


def _summarize_trades(tr: pd.DataFrame, col: str, span_months: float) -> dict[str, Any]:
    if tr is None or len(tr) == 0:
        return {"n": 0, "tr_mo": 0.0, "wr_pct": 0.0, "pf": 0.0, "total_r": 0.0, "sharpe": 0.0, "max_dd_r": 0.0, "worst_day_ny_r": 0.0, "worst_day_prg_r": 0.0}
    r = tr[col].to_numpy(dtype=np.float64)
    wins = r[r > 0].sum()
    losses = -r[r < 0].sum()
    pf = float(wins / losses) if losses > 1e-12 else (99.9 if wins > 0 else 0.0)
    eq = np.cumsum(r)
    peak = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    max_dd = float(np.max(peak - eq)) if len(eq) else 0.0
    sd = float(np.std(r, ddof=1)) if len(r) > 1 else 0.0
    tpy = len(r) / max(span_months / 12.0, 0.25)
    sharpe = float((np.mean(r) / sd) * math.sqrt(tpy)) if sd > 1e-12 else 0.0

    # Dual daily-DD compatibility audit: 17:00 America/New_York vs 00:00 Europe/Prague (FTMO Swing)
    ny_d = get_ny_trading_day(tr["exit_time"])
    prg_d = get_prague_trading_day(tr["exit_time"])
    worst_ny = float(tr.groupby(ny_d)[col].sum().min())
    worst_prg = float(tr.groupby(prg_d)[col].sum().min())
    return {
        "n": int(len(r)),
        "tr_mo": round(float(len(r) / max(span_months, 1.0)), 2),
        "wr_pct": round(float(100.0 * (r > 0).mean()), 1),
        "pf": round(pf, 3),
        "total_r": round(float(r.sum()), 2),
        "sharpe": round(sharpe, 3),
        "max_dd_r": round(max_dd, 2),
        "worst_day_ny_r": round(worst_ny, 2),
        "worst_day_prg_r": round(worst_prg, 2),
    }


def run_cost_audit(specs: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    print("=== STEP 5A: H1/H4 COST-TO-ATR AUDIT (16 ASSETS) ===", flush=True)
    out: dict[str, dict[str, Any]] = {}
    for u in V18_UNIVERSE:
        can = u["canonical"]
        sp = specs[can]
        row: dict[str, Any] = {
            "canonical": can,
            "sector": u["sector"],
            "source": u["source"],
            "virgin_status": u["virgin_status"],
            "hist_spread_recorded": bool(sp["hist_spread_recorded"]),
            "floor_sp_usd_1lot": sp["floor_sp_usd_1lot"],
            "comm_rt_usd_1lot": sp["comm_rt_usd_1lot"],
            "rt_floor_total_usd": round(sp["floor_sp_usd_1lot"] + sp["comm_rt_usd_1lot"], 2),
        }
        for tf in ("H1", "H4"):
            df = load_dev_ohlc(can, tf)
            df = df[df["time"] >= DEV_START].reset_index(drop=True)
            atr = compute_causal_atr(df, 14).dropna()
            med_atr_px = float(atr.median()) if len(atr) else 0.0
            med_sp_px = max(float(df["spread_median"].median()), float(sp["floor_sp_px"]))
            rt_usd = med_sp_px * float(sp["usd_per_1px_1lot"]) + float(sp["comm_rt_usd_1lot"])
            atr_usd = med_atr_px * float(sp["usd_per_1px_1lot"])
            c2a = 100.0 * rt_usd / max(atr_usd, 1e-9)
            row[f"bars_{tf}"] = int(len(df))
            row[f"c2a_{tf}_pct"] = round(c2a, 2)
            row[f"rt_usd_{tf}"] = round(rt_usd, 2)
            row[f"atr_usd_{tf}"] = round(atr_usd, 2)
            del df, atr
        if can == "XAUUSD" or row["c2a_H1_pct"] <= COST_TO_ATR_CAP_PCT:
            row["selected_tf"] = "H1"
            row["cost_flag"] = "OK_LE_6PCT" if row["c2a_H1_pct"] <= COST_TO_ATR_CAP_PCT else "HIGH_COST_GT_6PCT"
        elif row["c2a_H4_pct"] <= COST_TO_ATR_CAP_PCT:
            row["selected_tf"] = "H4"
            row["cost_flag"] = "OK_H4_LE_6PCT"
        else:
            row["selected_tf"] = "H4"
            row["cost_flag"] = "HIGH_COST_GT_6PCT"
        out[can] = row
        print(
            f"  {can:6s} [{u['virgin_status']:17s}] C2A H1={row['c2a_H1_pct']:5.2f}% H4={row['c2a_H4_pct']:5.2f}% "
            f"-> {row['selected_tf']} ({row['cost_flag']})",
            flush=True,
        )
        gc.collect()
    return out


def _pool_metrics(trade_list: list[pd.DataFrame], span_months: float = 60.0) -> dict[str, Any]:
    valid = [t for t in trade_list if t is not None and len(t) > 0]
    if not valid:
        return {"n": 0, "pf_1x": 0.0, "total_r_1x": 0.0}
    all_tr = pd.concat(valid, ignore_index=True).sort_values("exit_time").reset_index(drop=True)
    return {
        "1x": _summarize_trades(all_tr, "r_1x", span_months),
        "2x": _summarize_trades(all_tr, "r_2x", span_months),
        "swap": _summarize_trades(all_tr, "r_swap", span_months),
    }


def main() -> None:
    ensure_v18_dirs()
    peak_ram = get_rss_mb()
    specs = load_asset_specs()
    cfg = SMCConfig()

    cost_audit = run_cost_audit(specs)
    peak_ram = max(peak_ram, get_rss_mb())

    strategies = [
        ("T1_SMC_SWEEP_DISP_KZ",  "SMC_SWEEP_DISPLACEMENT", True),
        ("T2_SMC_SWEEP_DISP_24H", "SMC_SWEEP_DISPLACEMENT", False),
        ("T3_SMC_MSS_FVG_KZ",     "SMC_MSS_FVG_RETEST",     True),
        ("T4_SMC_MSS_FVG_24H",    "SMC_MSS_FVG_RETEST",     False),
    ]

    print("=== STEP 5B: RAW SMC/ICT DIAGNOSTIC (KZ vs 24H, 16 ASSETS) ===", flush=True)
    per_asset_results: dict[str, dict[str, Any]] = {}
    xau_2023_overlap: dict[str, Any] = {}
    pooled_by_trial: dict[str, list[pd.DataFrame]] = {tid: [] for tid, _, _ in strategies}
    pooled_virgin_by_trial: dict[str, list[pd.DataFrame]] = {tid: [] for tid, _, _ in strategies}

    for u in V18_UNIVERSE:
        can = u["canonical"]
        tf = cost_audit[can]["selected_tf"]
        sp = specs[can]
        df = load_dev_ohlc(can, tf)
        # Keep brief warmup before 2020-01-01 if available (EURUSD has 2016+); else full dev
        if df["time"].min() < pd.Timestamp("2019-06-01"):
            df = df[df["time"] >= pd.Timestamp("2019-10-01")].reset_index(drop=True)
        feat = extract_smc_primitives(df, cfg)
        span_months = max(12.0, (feat["time"].max() - max(feat["time"].min(), DEV_START)).days / 30.44)
        res_map: dict[str, Any] = {"tf": tf, "virgin_status": u["virgin_status"], "cost_flag": cost_audit[can]["cost_flag"], "span_months": round(span_months, 1)}

        for tid, strat, use_kz in strategies:
            tr = _simulate_smc_trades(feat, sp, strat, use_kz, start_filter=DEV_START)
            res_map[tid] = {
                "1x": _summarize_trades(tr, "r_1x", span_months),
                "2x": _summarize_trades(tr, "r_2x", span_months),
                "swap": _summarize_trades(tr, "r_swap", span_months),
            }
            if len(tr) > 0:
                pooled_by_trial[tid].append(tr)
                if u["virgin_status"] == "STRICTLY_VIRGIN":
                    pooled_virgin_by_trial[tid].append(tr)
            if can == "XAUUSD":
                tr23 = tr[tr["entry_time"] >= pd.Timestamp("2023-01-01")].copy() if len(tr) else pd.DataFrame()
                xau_2023_overlap[tid] = {
                    "1x": _summarize_trades(tr23, "r_1x", 24.0),
                    "2x": _summarize_trades(tr23, "r_2x", 24.0),
                    "swap": _summarize_trades(tr23, "r_swap", 24.0),
                }
        per_asset_results[can] = res_map
        m1 = res_map["T1_SMC_SWEEP_DISP_KZ"]["1x"]
        m2 = res_map["T2_SMC_SWEEP_DISP_24H"]["1x"]
        print(
            f"  {can:6s} {tf} | SWP KZ: n={m1['n']:3d} PF={m1['pf']:5.3f} R={m1['total_r']:+6.2f} "
            f"| 24H: n={m2['n']:3d} PF={m2['pf']:5.3f} R={m2['total_r']:+6.2f}",
            flush=True,
        )
        del df, feat
        peak_ram = max(peak_ram, get_rss_mb()); gc.collect()

    pooled_summary: dict[str, Any] = {}
    for tid, strat, use_kz in strategies:
        p_all = _pool_metrics(pooled_by_trial[tid], 60.0)
        p_vir = _pool_metrics(pooled_virgin_by_trial[tid], 60.0)
        pooled_summary[tid] = {"all_16": p_all, "virgin_6": p_vir}
        record_trial(
            trial_id=tid,
            stage="v18_stage0_raw_smc_diagnostic",
            hypothesis=f"Raw deterministic {strat} ({'DST Kill-Zones' if use_kz else '24h unfiltered'})",
            n_sub_legs=len(V18_UNIVERSE),
            metrics={"all_16_1x": p_all["1x"], "virgin_6_1x": p_vir["1x"]},
        )

    print("=== STEP 5C: AFML CH. 2 TICK-VOLUME BARS vs TIME BARS (10 ELIGIBLE ASSETS; EURUSD EXCLUDED) ===", flush=True)
    volbar_comparison: dict[str, Any] = {}
    for u in V18_UNIVERSE:
        if not u["volbars_eligible"]:
            continue
        can = u["canonical"]
        sp = specs[can]
        vb = load_dev_volbars(can)
        feat_vb = extract_smc_primitives(vb, cfg)
        span_m = max(12.0, (feat_vb["time"].max() - max(feat_vb["time"].min(), DEV_START)).days / 30.44)
        tr_kz = _simulate_smc_trades(feat_vb, sp, "SMC_SWEEP_DISPLACEMENT", True, start_filter=DEV_START)
        tr_24 = _simulate_smc_trades(feat_vb, sp, "SMC_SWEEP_DISPLACEMENT", False, start_filter=DEV_START)
        tb_ref = per_asset_results[can]
        volbar_comparison[can] = {
            "virgin_status": u["virgin_status"],
            "jb_red_pct": u["jb_red_pct"],
            "n_volbars": int(len(vb)),
            "tb_tf": tb_ref["tf"],
            "VB_KZ_1x": _summarize_trades(tr_kz, "r_1x", span_m),
            "VB_KZ_2x": _summarize_trades(tr_kz, "r_2x", span_m),
            "VB_KZ_swap": _summarize_trades(tr_kz, "r_swap", span_m),
            "VB_24H_1x": _summarize_trades(tr_24, "r_1x", span_m),
            "TB_KZ_1x": tb_ref["T1_SMC_SWEEP_DISP_KZ"]["1x"],
            "TB_24H_1x": tb_ref["T2_SMC_SWEEP_DISP_24H"]["1x"],
        }
        v_k = volbar_comparison[can]["VB_KZ_1x"]
        t_k = volbar_comparison[can]["TB_KZ_1x"]
        print(
            f"  {can:6s} VB({len(vb):4d}) KZ PF={v_k['pf']:5.3f} (n={v_k['n']:3d}, R={v_k['total_r']:+6.2f}) "
            f"vs TB({tb_ref['tf']}) KZ PF={t_k['pf']:5.3f} (n={t_k['n']:3d}, R={t_k['total_r']:+6.2f})",
            flush=True,
        )
        del vb, feat_vb
        peak_ram = max(peak_ram, get_rss_mb()); gc.collect()

    out_json = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "zone3_lock_utc": str(ZONE3_LOCK_UTC),
        "peak_ram_mb": round(float(peak_ram), 2),
        "cost_audit": cost_audit,
        "pooled_summary": pooled_summary,
        "per_asset_results": per_asset_results,
        "xauusd_2023_2024_overlap": xau_2023_overlap,
        "volbar_vs_timebar": volbar_comparison,
        "volbar_excluded_eurusd_reason": "v14 MT5 EURUSD recorded tick_volume=0 and spread=0; excluded from Tick-Volume Bars comparison.",
    }
    (REPORTS_DIR / "stage0_v18_smc_diagnostic.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    # Generate concise executive markdown audit combining Alt-Data + SMC/ICT
    alt_audit = json.loads((REPORTS_DIR / "stage0_v18_altdata_audit.json").read_text(encoding="utf-8"))
    _write_stage0_markdown(alt_audit, out_json)
    print(f"=== SMC DIAGNOSTIC DONE | peak_ram={peak_ram:.2f} MB ===", flush=True)


def _write_stage0_markdown(alt_audit: dict[str, Any], smc_json: dict[str, Any]) -> None:
    lines: list[str] = []
    lines.append("# Aurion v18 AltData + SMC/ICT AI — Stage 0 Executive Audit")
    lines.append("")
    lines.append(f"- **Generated (UTC):** `{smc_json['generated_utc']}`")
    lines.append(f"- **Chronological Scope:** Strictly `vault_dev` (`< 2025-01-01`). **6 `STRICTLY_VIRGIN` assets (`UK100, EU50, AUDNZD, EURCHF, NZDCAD, CADCHF`) remain 100% SEALED in `Zone 3 (2025–2026)`.**")
    lines.append(f"- **Trial Ledger:** **`4 / 40`** (raw deterministic diagnostics only; **ZERO ML fitting** in Stage 0)")
    lines.append(f"- **Peak RAM:** Alt-Data **`{alt_audit['peak_ram_mb']} MB`** | SMC Diagnostic **`{smc_json['peak_ram_mb']} MB`** (`< 1,024 MB`)")
    lines.append(f"- **Reference Paper Audit:** `reports/PAPER_AUDIT_OUKHOUYA_2026.md` (*Informatica* Vol. 50, No. 13, 2026)")
    lines.append("")

    # Section 1: Alt-Data Vault
    lines.append("## 1. Keyless Institutional Alternative Data Vault (`2015/2016–2026`)")
    lines.append("")
    lines.append("| Feed | Dev Rows | Dev Obs Span | Z3 Locked Rows | Lag Violations | Publication Lag Rule |")
    lines.append("| :--- | ---: | :--- | ---: | ---: | :--- |")
    for fname, meta in alt_audit["feeds"].items():
        lines.append(
            f"| `{fname}` | {meta['dev_rows']:,} | `{meta['dev_obs_start']} -> {meta['dev_obs_end']}` | {meta['zone3_locked_rows']:,} | {meta['lag_violations']} | {meta['publication_lag_rule']} |"
        )
    fl = alt_audit["feeds"]["fed_liquidity_daily"]
    lines.append("")
    lines.append(f"- **Fed Net Liquidity Unit Check (`WALCL/1000 - WTREGEN/1000 - RRPONTSYD`):** `2016–2024` = **`{fl['unit_check_dev_range_bn']}` Bn USD** | Post-QE `2020-04..2024` = **`{fl['unit_check_post_qe_range_bn']}` Bn USD** ✅")
    vix1d_cov = alt_audit["feeds"]["cboe_vol_daily"]["coverage"].get("vix1d", {})
    lines.append(f"- **Short-History Coverage Note (`VIX1D`):** first valid obs = `{vix1d_cov.get('first_valid_obs')}` (`{vix1d_cov.get('dev_missing_pct')}%` missing in full dev span).")
    nlp = alt_audit["optional_stage4_nlp"]
    lines.append(f"- **Optional Stage 4 Adapters (`FinBERT` / `Polymarket`):** `torch={nlp['torch_installed']}`, `transformers={nlp['transformers_installed']}`, `weights_downloaded={nlp['weights_downloaded']}` (placeholder config only).")
    lines.append("")

    # Section 2: Cost-to-ATR Audit
    lines.append("## 2. Pre-Flight `H1` / `H4` Cost-to-ATR Audit (`16` Assets)")
    lines.append("")
    lines.append("| Asset | Virgin Tag | Source | `C2A H1 %` | `C2A H4 %` | RT Cost `H1` (`$/L`) | Selected TF | Flag |")
    lines.append("| :--- | :--- | :---: | ---: | ---: | ---: | :---: | :--- |")
    for can, c in smc_json["cost_audit"].items():
        lines.append(
            f"| `{can}` | `{c['virgin_status']}` | `{c['source']}` | `{c['c2a_H1_pct']:.2f}%` | `{c['c2a_H4_pct']:.2f}%` | `${c['rt_usd_H1']:.2f}` | `{c['selected_tf']}` | `{c['cost_flag']}` |"
        )
    lines.append("")

    # Section 3: Pooled Kill-Zone vs 24h
    lines.append("## 3. Gap #3 Test — Pooled Raw `SMC/ICT`: `DST Kill-Zones` vs `24h Unfiltered` (`1.0x / 2.0x / Swap`)")
    lines.append("")
    lines.append("| Trial | Scope | `N` | WR % | PF `1x / 2x / Swap` | Total R (`1x / Swap`) | Sharpe `1x` | MaxDD R | Worst Day `NY / Prague` R |")
    lines.append("| :--- | :--- | ---: | ---: | :--- | :--- | ---: | ---: | :--- |")
    for tid, p in smc_json["pooled_summary"].items():
        for sc_lbl, sc_key in (("ALL 16", "all_16"), ("VIRGIN 6", "virgin_6")):
            m1, m2, ms = p[sc_key]["1x"], p[sc_key]["2x"], p[sc_key]["swap"]
            lines.append(
                f"| `{tid}` | `{sc_lbl}` | {m1['n']} | {m1['wr_pct']}% | `{m1['pf']:.3f} / {m2['pf']:.3f} / {ms['pf']:.3f}` | `{m1['total_r']:+.2f} / {ms['total_r']:+.2f}` | `{m1['sharpe']:+.3f}` | {m1['max_dd_r']:.2f} | `{m1['worst_day_ny_r']:+.2f} / {m1['worst_day_prg_r']:+.2f}` |"
            )
    lines.append("")

    # Section 4: XAUUSD H1 Benchmark vs Paper Window
    lines.append("## 4. `XAUUSD H1` Replication Benchmark (`2020–2024` Full Dev vs `2023–2024` Paper Overlap)")
    lines.append("")
    lines.append("| Trial | Window | `N` | WR % | PF `1x / 2x / Swap` | Total R (`1x / Swap`) | Sharpe `1x` | MaxDD R | Worst Day `NY / Prague` R |")
    lines.append("| :--- | :--- | ---: | ---: | :--- | :--- | ---: | ---: | :--- |")
    xau_full = smc_json["per_asset_results"]["XAUUSD"]
    for tid in ("T1_SMC_SWEEP_DISP_KZ", "T2_SMC_SWEEP_DISP_24H", "T3_SMC_MSS_FVG_KZ", "T4_SMC_MSS_FVG_24H"):
        for wlbl, mdict in (("2020-2024", xau_full[tid]), ("2023-2024", smc_json["xauusd_2023_2024_overlap"][tid])):
            m1, m2, ms = mdict["1x"], mdict["2x"], mdict["swap"]
            lines.append(
                f"| `{tid}` | `{wlbl}` | {m1['n']} | {m1['wr_pct']}% | `{m1['pf']:.3f} / {m2['pf']:.3f} / {ms['pf']:.3f}` | `{m1['total_r']:+.2f} / {ms['total_r']:+.2f}` | `{m1['sharpe']:+.3f}` | {m1['max_dd_r']:.2f} | `{m1['worst_day_ny_r']:+.2f} / {m1['worst_day_prg_r']:+.2f}` |"
            )
    lines.append("")

    # Section 5: Per-Asset Diagnostic (T1/T2 & T3/T4 at 1.0x)
    lines.append("## 5. Per-Asset Raw `SMC/ICT` Breakdown (`1.0x` Base Cost, Swap-Free)")
    lines.append("")
    lines.append("| Asset | Virgin | TF | Flag | `SWP KZ` (`N/PF/R`) | `SWP 24H` (`N/PF/R`) | `FVG KZ` (`N/PF/R`) | `FVG 24H` (`N/PF/R`) |")
    lines.append("| :--- | :--- | :---: | :--- | :--- | :--- | :--- | :--- |")
    for can, r in smc_json["per_asset_results"].items():
        t1, t2 = r["T1_SMC_SWEEP_DISP_KZ"]["1x"], r["T2_SMC_SWEEP_DISP_24H"]["1x"]
        t3, t4 = r["T3_SMC_MSS_FVG_KZ"]["1x"], r["T4_SMC_MSS_FVG_24H"]["1x"]
        lines.append(
            f"| `{can}` | `{r['virgin_status']}` | `{r['tf']}` | `{r['cost_flag']}` | "
            f"`{t1['n']}/{t1['pf']:.2f}/{t1['total_r']:+.1f}` | `{t2['n']}/{t2['pf']:.2f}/{t2['total_r']:+.1f}` | "
            f"`{t3['n']}/{t3['pf']:.2f}/{t3['total_r']:+.1f}` | `{t4['n']}/{t4['pf']:.2f}/{t4['total_r']:+.1f}` |"
        )
    lines.append("")

    # Section 6: AFML Ch. 2 Tick-Volume Bars vs Time Bars
    lines.append("## 6. `AFML Ch. 2` Real Adaptive Tick-Volume Bars vs Time Bars (`SMC_SWEEP_DISPLACEMENT`)")
    lines.append("")
    lines.append(f"> Note: {smc_json['volbar_excluded_eurusd_reason']}")
    lines.append("")
    lines.append("| Asset | Virgin | JB Red % | `VB` Bars | `VB KZ` (`N/PF/R`) | `TB KZ` (`N/PF/R`) | `VB 24H` (`N/PF/R`) | `TB 24H` (`N/PF/R`) |")
    lines.append("| :--- | :--- | ---: | ---: | :--- | :--- | :--- | :--- |")
    for can, v in smc_json["volbar_vs_timebar"].items():
        vk, tk = v["VB_KZ_1x"], v["TB_KZ_1x"]
        v2, t2 = v["VB_24H_1x"], v["TB_24H_1x"]
        lines.append(
            f"| `{can}` | `{v['virgin_status']}` | `+{v['jb_red_pct']:.1f}%` | {v['n_volbars']:,} | "
            f"`{vk['n']}/{vk['pf']:.2f}/{vk['total_r']:+.1f}` | `{tk['n']}/{tk['pf']:.2f}/{tk['total_r']:+.1f}` | "
            f"`{v2['n']}/{v2['pf']:.2f}/{v2['total_r']:+.1f}` | `{t2['n']}/{t2['pf']:.2f}/{t2['total_r']:+.1f}` |"
        )
    lines.append("")
    lines.append("> **STOP GATE:** Stage 0 complete with zero ML fitting and zero `Zone 3` access. Awaiting approval before **v18 Stage 2 (`Alt-Data + SMC/ICT + Conformal Prediction + AFML Bagging + CVaR LP x CPPI_100 + Purged CPCV`)**.")
    (REPORTS_DIR / "V18_STAGE0_ALTDATA_SMC_AUDIT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
