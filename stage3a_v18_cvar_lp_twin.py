"""
Aurion v18 AltData + SMC/ICT AI Lab — Stage 3A:
Rockafellar-Uryasev CVaR Linear Program x CPPI_100 Portfolio & Dual Prop-Firm Digital Twin
(FTMO 2-Step Swing 00:00 Europe/Prague 1:30 Full-Swap + FundedNext-style Swap-Free 17:00 NY 1:100).

Strict Governance:
- Strictly < 2025-01-01 (reads vault_dev ONLY + Stage 2 2022-2024 OOS streams).
- ZERO sealed-vault references anywhere in this file.
- ZERO .bfill(), ZERO class_weight="balanced", ZERO intraday look-ahead in SOD_HWM.
- Dual-clock MtM telescoping verified (< 1e-4) on BOTH 17:00 America/New_York and 00:00 Europe/Prague.
- Logs exactly 4 allocator trials (T10..T13 -> total 13 / 40).
- Writes UNSEALED reports/v18_stage3b_preregistration_draft.json (NO .sha256 yet!) and STOPS.
"""

from __future__ import annotations

import gc
import itertools
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import linprog
from scipy.spatial.distance import squareform
from scipy.stats import kurtosis, norm, skew

from stage0_v18_smc_engine import SMCConfig, extract_smc_primitives
from v18_config import (
    REPORTS_DIR,
    assert_zone3_locked,
    ensure_v18_dirs,
    get_ny_trading_day,
    get_prague_trading_day,
    get_rss_mb,
    load_asset_specs,
    load_dev_ohlc,
    load_dev_volbars,
    load_trial_ledger,
    record_trial,
)

RANDOM_SEED = 42
MC_PATHS = 2000
MC_BLOCK_SIZE = 5
FUNDED_EV_HORIZON_DAYS = 90
RETAINED_BUFFER_PCT = 0.05
PROFIT_SPLIT = 0.80
PAYOUT_CYCLE_DAYS = 14

ALLOCATORS = ("EW", "INV_VOL", "DENOISED_HRP", "CVAR_LP_CONFORMAL")
COST_REGIMES = ("1x", "2x", "swap")

# Expanding semi-annual OOS evaluation blocks (2022 calibrates initial weights -> 2023-2024 OOS; 2022 uses EW)
REBALANCE_BLOCKS: list[tuple[str, str]] = [
    ("2023-01-01", "2023-06-30"),
    ("2023-07-01", "2023-12-31"),
    ("2024-01-01", "2024-06-30"),
    ("2024-07-01", "2024-12-31"),
]

# Global 9-Layer Shield Constants
DAILY_DD_LIMIT_PCT = 0.05
SOFT_DAILY_DD_PCT = 0.025
HARD_DAILY_DD_PCT = 0.040
STATIC_DD_LIMIT_PCT = 0.10
STATIC_GUARD_PCT = 0.09
MAX_TOTAL_OPEN_RISK_PCT = 0.035
MAX_TOTAL_CUSHION_MULT = 0.40
MAX_MARGIN_PCT = 0.60
MAX_LOSSES_PER_ASSET_DAY = 1
FINISH_LINE_CAP_MULT = 0.50

# Factor Cluster Caps for P_VIRGIN6
VIRGIN6_ASSETS = ["UK100", "EU50", "AUDNZD", "EURCHF", "NZDCAD", "CADCHF"]
JPY2_ASSETS = ["USDJPY", "GBPJPY"]


@dataclass(frozen=True)
class PropAccountSpec:
    account_id: str
    start_balance: float
    p1_target: float
    p2_target: float
    static_floor: float
    floor_guard: float
    retained_buffer: float
    min_trading_days: int
    leverage: float
    clock: str              # "PRAGUE_0000" or "NY_1700"
    fee_usd: float
    default_regime: str     # "swap" for FTMO Swing, "1x" for Swap-Free


PROP_ACCOUNTS: tuple[PropAccountSpec, ...] = (
    PropAccountSpec("FTMO_SWING_10K",    10000.0, 11000.0, 10500.0, 9000.0, 9100.0, 10500.0, 4,  30.0, "PRAGUE_0000", 155.0, "swap"),
    PropAccountSpec("PROP_SWAPFREE_10K", 10000.0, 10800.0, 10500.0, 9000.0, 9100.0, 10500.0, 3, 100.0, "NY_1700",      59.0, "1x"),
    PropAccountSpec("PROP_SWAPFREE_5K",   5000.0,  5400.0,  5250.0, 4500.0, 4550.0,  5250.0, 3, 100.0, "NY_1700",      32.0, "1x"),
)


@dataclass(frozen=True)
class CPPISpec:
    engine_id: str
    cap_pct: float
    k: float


CPPI_SPECS: tuple[CPPISpec, ...] = (
    CPPISpec("CPPI_100", 0.0100, 0.15),
    CPPISpec("CPPI_075", 0.0075, 0.15),
)


# ==============================================================================
# 1. TRADE RECONSTRUCTION & DUAL-CLOCK MtM (17:00 NY & 00:00 EUROPE/PRAGUE)
# ==============================================================================

def _build_asset_bar_map(canonical: str, bar_clock: str) -> pd.DataFrame:
    raw = load_dev_volbars(canonical, allow_real_tick_vol=True) if bar_clock == "VOLBARS" else load_dev_ohlc(canonical, bar_clock)
    if bar_clock != "VOLBARS" and raw["time"].min() < pd.Timestamp("2019-06-01"):
        raw = raw[raw["time"] >= pd.Timestamp("2019-10-01")].reset_index(drop=True)
    feat = extract_smc_primitives(raw, SMCConfig())
    feat["ny_sess"] = get_ny_trading_day(feat["time"])
    feat["prg_sess"] = get_prague_trading_day(feat["time"])
    return feat


def reconstruct_portfolio_trades(
    oos_df: pd.DataFrame,
    track_id: str,
    assets: list[str],
    bar_clock: str,
    size_col: str,
    strategy: str,
) -> list[dict[str, Any]]:
    specs = load_asset_specs()
    sub = oos_df[(oos_df["track_id"] == track_id) & (oos_df[size_col] > 0.0)].copy().reset_index(drop=True)
    assert_zone3_locked(sub, f"s3a_sub_{track_id}")
    bar_cache = {can: _build_asset_bar_map(can, bar_clock) for can in assets}

    records: list[dict[str, Any]] = []
    for can in assets:
        sp = specs[can]
        feat = bar_cache[can]
        bt_ns = pd.to_datetime(feat["time"]).to_numpy(dtype="datetime64[ns]")
        op = feat["open"].to_numpy(dtype=np.float64)
        hi = feat["high"].to_numpy(dtype=np.float64)
        lo = feat["low"].to_numpy(dtype=np.float64)
        cl = feat["close"].to_numpy(dtype=np.float64)
        atr = feat["atr14"].to_numpy(dtype=np.float64)
        sp_m = feat["spread_median"].to_numpy(dtype=np.float64)
        swp_b = feat["sweep_ref_bull"].to_numpy(dtype=np.float64)
        swp_s = feat["sweep_ref_bear"].to_numpy(dtype=np.float64)
        fvg_lb = feat["fvg_bull_retest_lo"].to_numpy(dtype=np.float64)
        fvg_hs = feat["fvg_bear_retest_hi"].to_numpy(dtype=np.float64)
        ny_arr = feat["ny_sess"].to_numpy()
        prg_arr = feat["prg_sess"].to_numpy()

        floor_px = float(sp["floor_sp_px"])
        usd_per_px = float(sp["usd_per_1px_1lot"])
        comm_rt = float(sp["comm_rt_usd_1lot"])
        # Approximate USD notional per 0.01 lot for leverage-based margin calc
        c_sub = sub[sub["canonical"] == can]
        for row in c_sub.itertuples(index=False):
            t0 = pd.Timestamp(row.t0)
            t1 = pd.Timestamp(row.t1)
            side = int(row.direction)
            conf_sz = float(getattr(row, size_col))
            i0 = int(np.searchsorted(bt_ns, np.datetime64(t0, "ns"), side="left"))
            i1 = int(np.searchsorted(bt_ns, np.datetime64(t1, "ns"), side="right")) - 1
            i0 = max(1, min(i0, len(bt_ns) - 1))
            i1 = max(i0, min(i1, len(bt_ns) - 1))
            i_sig = max(0, i0 - 1)
            at = float(atr[i_sig]) if np.isfinite(atr[i_sig]) and atr[i_sig] > 0 else float(np.nanmedian(atr))
            entry_px = float(op[i0])

            if strategy == "SMC_SWEEP_DISPLACEMENT":
                if side == 1:
                    ref = float(swp_b[i_sig]) if np.isfinite(swp_b[i_sig]) else float(lo[i_sig])
                    sl_px = min(float(lo[i_sig]), ref) - 0.25 * at
                else:
                    ref = float(swp_s[i_sig]) if np.isfinite(swp_s[i_sig]) else float(hi[i_sig])
                    sl_px = max(float(hi[i_sig]), ref) + 0.25 * at
            else:
                if side == 1:
                    ref = float(fvg_lb[i_sig]) if np.isfinite(fvg_lb[i_sig]) else float(lo[i_sig])
                    sl_px = ref - 0.25 * at
                else:
                    ref = float(fvg_hs[i_sig]) if np.isfinite(fvg_hs[i_sig]) else float(hi[i_sig])
                    sl_px = ref + 0.25 * at

            risk_px = abs(entry_px - sl_px)
            if not math.isfinite(risk_px) or risk_px <= 1e-12:
                risk_px = max(at, 1e-6)
            risk_usd_1lot = max(risk_px * usd_per_px, 1e-6)
            risk_001_usd = risk_usd_1lot * 0.01

            # Realistic notional USD per 0.01 lot
            if sp["sector"] == "Equity_Indices":
                notional_001 = entry_px * usd_per_px * 0.01
            else:
                notional_001 = 1000.0  # 0.01 FX standard lot = 1,000 units (~$1,000-$1,280)
                if can.startswith(("EUR", "GBP")):
                    notional_001 = 1200.0
            margin_001_30x = max(1.0, notional_001 / 30.0)
            margin_001_100x = max(0.5, notional_001 / 100.0)

            raw_sp = float(sp_m[i0]) if np.isfinite(sp_m[i0]) else 0.0
            eff_sp_usd = max(raw_sp, floor_px) * usd_per_px
            cost_1x_r = (eff_sp_usd + comm_rt) / risk_usd_1lot
            cost_2x_r = (2.0 * (eff_sp_usd + comm_rt)) / risk_usd_1lot

            # Base net R (scaled by conformal size conf_sz so portfolio R matches Stage 2!)
            r_1x_raw = float(row.net_r_1x)
            r_2x_raw = float(row.net_r_2x)
            r_sw_raw = float(row.net_r_swap)
            gross_exit_r = r_1x_raw + cost_1x_r
            swap_r_tot = r_1x_raw - r_sw_raw

            mtm_clocks: dict[str, dict[str, list[tuple[pd.Timestamp, float, float]]]] = {}
            entry_sess_map: dict[str, pd.Timestamp] = {}
            exit_sess_map: dict[str, pd.Timestamp] = {}

            for clk_name, s_arr in (("NY_1700", ny_arr), ("PRAGUE_0000", prg_arr)):
                slc = s_arr[i0 : i1 + 1]
                uniq_s = pd.unique(slc)
                entry_sess_map[clk_name] = pd.Timestamp(uniq_s[0])
                exit_sess_map[clk_name] = pd.Timestamp(uniq_s[-1])
                n_s = len(uniq_s)
                eod_g: list[float] = []
                wst_g: list[float] = []
                for s_i, s_val in enumerate(uniq_s):
                    pos = np.where(slc == s_val)[0] + i0
                    if s_i == n_s - 1:
                        prev_p = pos[pos < i1]
                        if len(prev_p) > 0:
                            adv = lo[prev_p] if side == 1 else hi[prev_p]
                            pw = float(np.min(side * (adv - entry_px) / risk_px))
                            w_r = min(pw, gross_exit_r)
                        else:
                            w_r = gross_exit_r
                        eod_g.append(gross_exit_r)
                        wst_g.append(w_r)
                    else:
                        last_j = int(pos[-1])
                        e_r = float(side * (cl[last_j] - entry_px) / risk_px)
                        adv = lo[pos] if side == 1 else hi[pos]
                        w_r = float(np.min(side * (adv - entry_px) / risk_px))
                        eod_g.append(e_r)
                        wst_g.append(min(w_r, e_r))

                reg_map: dict[str, list[tuple[pd.Timestamp, float, float]]] = {}
                for reg, c_r, sw_t, targ in (
                    ("1x", cost_1x_r, 0.0, r_1x_raw),
                    ("2x", cost_2x_r, 0.0, r_2x_raw),
                    ("swap", cost_1x_r, swap_r_tot, r_sw_raw),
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
                        seq.append((sd, float(c_eod * conf_sz), float(c_wst * conf_sz)))
                    reg_map[reg] = seq
                mtm_clocks[clk_name] = reg_map

            records.append({
                "canonical": can,
                "t0": t0,
                "t1": t1,
                "direction": side,
                "conf_sz": conf_sz,
                "risk_001_usd": risk_001_usd,
                "margin_001_30x": margin_001_30x,
                "margin_001_100x": margin_001_100x,
                "net_r_1x": r_1x_raw * conf_sz,
                "net_r_2x": r_2x_raw * conf_sz,
                "net_r_swap": r_sw_raw * conf_sz,
                "entry_sess": entry_sess_map,
                "exit_sess": exit_sess_map,
                "mtm": mtm_clocks,
            })

    records.sort(key=lambda d: (d["t0"], d["canonical"]))
    return records


def build_daily_mtm_matrix(
    trades: list[dict[str, Any]],
    assets: list[str],
    clock: str,
    regime: str,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> tuple[pd.DataFrame, float]:
    cal = pd.date_range(start_date.normalize(), end_date.normalize(), freq="B")
    mat: dict[str, dict[pd.Timestamp, float]] = {a: {} for a in assets}
    sum_tr = 0.0
    for tr in trades:
        a = tr["canonical"]
        sum_tr += float(tr[f"net_r_{regime}"])
        prev_cum = 0.0
        for sd, cum_eod, _ in tr["mtm"][clock][regime]:
            mat[a][sd] = mat[a].get(sd, 0.0) + (cum_eod - prev_cum)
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
    err = abs(float(df.to_numpy().sum()) - sum_tr)
    if err >= 1e-4:
        raise RuntimeError(f"MtM telescoping violated ({clock}, {regime}): err={err:.8f}")
    return df, float(err)


# ==============================================================================
# 2. 4 ALLOCATORS: EW, INV_VOL, MARCHENKO-PASTUR DENOISED HRP, CVaR LP
# ==============================================================================

def _cluster_constraints_matrix(assets: list[str]) -> tuple[np.ndarray, np.ndarray, list[tuple[float, float]]]:
    n = len(assets)
    idx = {a: i for i, a in enumerate(assets)}
    rows: list[np.ndarray] = []
    rhs: list[float] = []
    if n == 6 and all(a in idx for a in VIRGIN6_ASSETS):
        bounds = [(0.05, 0.25) for _ in assets]
        for grp, cap in (
            (["UK100", "EU50"], 0.35),          # EU_Indices
            (["EURCHF", "CADCHF"], 0.35),       # CHF
            (["NZDCAD", "CADCHF"], 0.35),       # CAD
            (["AUDNZD", "NZDCAD"], 0.35),       # NZD
            (["AUDNZD"], 0.35),                 # AUD
            (["EURCHF"], 0.35),                 # EUR_FX
        ):
            r = np.zeros(n, dtype=np.float64)
            for g in grp:
                r[idx[g]] = 1.0
            rows.append(r)
            rhs.append(cap)
    else:
        bounds = [(0.25, 0.75) for _ in assets]
    A_cl = np.vstack(rows) if rows else np.zeros((0, n), dtype=np.float64)
    b_cl = np.asarray(rhs, dtype=np.float64)
    return A_cl, b_cl, bounds


def _ew_weights(assets: list[str]) -> np.ndarray:
    return np.full(len(assets), 1.0 / len(assets), dtype=np.float64)


def _inv_vol_weights(ret_mat: np.ndarray) -> np.ndarray:
    sd = np.std(ret_mat, axis=0, ddof=1)
    inv = np.divide(1.0, np.maximum(sd, 1e-6), out=np.ones(len(sd)), where=np.isfinite(sd))
    return inv / np.sum(inv)


def _marchenko_pastur_denoise_cov(ret_mat: np.ndarray) -> tuple[np.ndarray, float, int]:
    t_len, n = ret_mat.shape
    cov_raw = np.cov(ret_mat, rowvar=False, ddof=1)
    if cov_raw.ndim == 0:
        return np.array([[float(cov_raw)]]), 0.0, 0
    sd = np.sqrt(np.maximum(np.diag(cov_raw), 1e-12))
    corr = cov_raw / np.outer(sd, sd)
    corr = np.clip(0.5 * (corr + corr.T), -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    eigvals, eigvecs = np.linalg.eigh(corr)
    order = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]
    q = max(float(t_len) / max(float(n), 1.0), 1.01)
    e_max = float((1.0 + math.sqrt(1.0 / q)) ** 2)
    noisy = eigvals <= e_max
    n_noisy = int(np.sum(noisy))
    ev_clean = eigvals.copy()
    if n_noisy > 0 and n_noisy < n:
        ev_clean[noisy] = float(np.mean(eigvals[noisy]))
    corr_clean = eigvecs @ np.diag(ev_clean) @ eigvecs.T
    d_c = np.sqrt(np.maximum(np.diag(corr_clean), 1e-12))
    corr_clean = corr_clean / np.outer(d_c, d_c)
    np.fill_diagonal(corr_clean, 1.0)
    cov_clean = corr_clean * np.outer(sd, sd)
    return cov_clean, round(e_max, 4), n_noisy


def _denoised_hrp_weights(ret_mat: np.ndarray) -> tuple[np.ndarray, float, int]:
    n = ret_mat.shape[1]
    cov, e_max, n_noisy = _marchenko_pastur_denoise_cov(ret_mat)
    if n <= 2:
        iv = np.divide(1.0, np.maximum(np.diag(cov), 1e-12))
        return iv / np.sum(iv), e_max, n_noisy
    sd = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    corr = np.clip(cov / np.outer(sd, sd), -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    dist = np.sqrt(np.maximum(0.5 * (1.0 - corr), 0.0))
    np.fill_diagonal(dist, 0.0)
    link = linkage(squareform(dist, checks=False), method="single")
    sort_ix = list(leaves_list(link))

    w = np.ones(n, dtype=np.float64)
    clusters = [sort_ix]
    while clusters:
        next_cl: list[list[int]] = []
        for cl in clusters:
            if len(cl) <= 1:
                continue
            mid = len(cl) // 2
            left, right = cl[:mid], cl[mid:]
            def _cl_var(ids: list[int]) -> float:
                sub = cov[np.ix_(ids, ids)]
                ivp = 1.0 / np.maximum(np.diag(sub), 1e-12)
                ivp /= np.sum(ivp)
                return float(ivp @ sub @ ivp)
            vl, vr = _cl_var(left), _cl_var(right)
            alpha = 1.0 - vl / max(vl + vr, 1e-12)
            w[left] *= alpha
            w[right] *= (1.0 - alpha)
            next_cl.extend([left, right])
        clusters = next_cl
    return w / np.sum(w), e_max, n_noisy


def _empirical_cvar(losses: np.ndarray, alpha: float = 0.95) -> float:
    if len(losses) == 0:
        return 0.0
    var = float(np.quantile(losses, alpha))
    tail = losses[losses >= var]
    return float(np.mean(tail)) if len(tail) else var


def solve_cvar_lp_weights(
    ret_mat: np.ndarray,
    assets: list[str],
    w_prev: np.ndarray | None = None,
    alpha: float = 0.95,
    c_turn: float = 0.002,
    t_max: float = 0.75,
    gamma_mult: float = 0.95,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Exact Rockafellar-Uryasev CVaR_alpha Linear Program (scipy.optimize.linprog, HiGHS).
    Decision vars: x = [w (n), z (1), xi (S), u (n)].
    """
    R = np.asarray(ret_mat, dtype=np.float64)
    if len(R) > 250:
        R = R[-250:]
    S, n = R.shape
    w0 = _ew_weights(assets) if w_prev is None else np.asarray(w_prev, dtype=np.float64)
    ew_losses = -(R @ w0)
    ew_cvar = _empirical_cvar(ew_losses, alpha=alpha)
    gamma = max(ew_cvar * gamma_mult, 1e-5)

    # James-Stein shrinkage of daily means toward grand mean
    mu_raw = np.mean(R, axis=0)
    mu_hat = 0.5 * mu_raw + 0.5 * float(np.mean(mu_raw))

    A_cl, b_cl, w_bounds = _cluster_constraints_matrix(assets)
    n_vars = n + 1 + S + n
    iz = n
    ixi = n + 1
    iu = n + 1 + S

    # Inequality constraints: A_ub x <= b_ub
    ub_rows: list[np.ndarray] = []
    ub_rhs: list[float] = []

    # 1) Cluster caps
    for r_i in range(A_cl.shape[0]):
        row = np.zeros(n_vars, dtype=np.float64)
        row[:n] = A_cl[r_i]
        ub_rows.append(row)
        ub_rhs.append(float(b_cl[r_i]))

    # 2) Turnover |w_i - w0_i| <= u_i and sum(u) <= t_max
    for i in range(n):
        r1 = np.zeros(n_vars, dtype=np.float64)
        r1[i], r1[iu + i] = 1.0, -1.0
        ub_rows.append(r1); ub_rhs.append(float(w0[i]))
        r2 = np.zeros(n_vars, dtype=np.float64)
        r2[i], r2[iu + i] = -1.0, -1.0
        ub_rows.append(r2); ub_rhs.append(float(-w0[i]))
    rt = np.zeros(n_vars, dtype=np.float64)
    rt[iu : iu + n] = 1.0
    ub_rows.append(rt); ub_rhs.append(float(t_max))

    # 3) Epigraph: -R_s^T w - z - xi_s <= 0
    epi = np.zeros((S, n_vars), dtype=np.float64)
    epi[:, :n] = -R
    epi[:, iz] = -1.0
    epi[np.arange(S), ixi + np.arange(S)] = -1.0

    # 4) CVaR budget row
    rc = np.zeros(n_vars, dtype=np.float64)
    rc[iz] = 1.0
    rc[ixi : ixi + S] = 1.0 / ((1.0 - alpha) * float(S))

    A_ub_base = np.vstack([np.vstack(ub_rows), epi])
    b_ub_base = np.concatenate([np.asarray(ub_rhs, dtype=np.float64), np.zeros(S, dtype=np.float64)])
    A_ub_full = np.vstack([A_ub_base, rc[None, :]])
    b_ub_full = np.concatenate([b_ub_base, np.array([gamma], dtype=np.float64)])

    A_eq = np.zeros((1, n_vars), dtype=np.float64)
    A_eq[0, :n] = 1.0
    b_eq = np.array([1.0], dtype=np.float64)

    bounds = list(w_bounds) + [(None, None)] + [(0.0, None)] * S + [(0.0, None)] * n

    c_obj = np.zeros(n_vars, dtype=np.float64)
    c_obj[:n] = -mu_hat
    c_obj[iu : iu + n] = c_turn

    res = linprog(c_obj, A_ub=A_ub_full, b_ub=b_ub_full, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    mode = "CONSTRAINED_MAX_RETURN"
    if not res.success:
        # Exact minimum-CVaR LP fallback under identical weight/cluster/turnover polytope
        c_min = rc.copy()
        c_min[iu : iu + n] = 1e-4
        res = linprog(c_min, A_ub=A_ub_base, b_ub=b_ub_base, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        mode = "MIN_CVAR_FALLBACK"
        if not res.success:
            raise RuntimeError(f"CVaR LP infeasible even in min-CVaR fallback: {res.message}")

    w = np.clip(res.x[:n], 0.0, 1.0)
    w = w / np.sum(w)
    port_cvar = _empirical_cvar(-(R @ w), alpha=alpha)
    return w, {
        "mode": mode,
        "ew_cvar95": round(ew_cvar, 5),
        "gamma": round(gamma, 5),
        "achieved_cvar95": round(port_cvar, 5),
        "turnover": round(float(np.sum(np.abs(w - w0))), 4),
    }


def _perf_stats(ser: pd.Series) -> dict[str, Any]:
    r = ser.to_numpy(dtype=np.float64)
    tot = float(np.sum(r))
    ny = max(len(r) / 252.0, 0.25)
    sd = float(np.std(r, ddof=1)) if len(r) > 1 else 0.0
    sh = float((np.mean(r) / sd) * math.sqrt(252.0)) if sd > 1e-12 else 0.0
    neg = r[r < 0.0]
    dsd = float(np.sqrt(np.mean(neg * neg))) if len(neg) else 0.0
    sortino = float((np.mean(r) / dsd) * math.sqrt(252.0)) if dsd > 1e-12 else 0.0
    eq = np.cumsum(r)
    pk = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    mdd = float(np.max(pk - eq)) if len(eq) else 0.0
    cal = (tot / ny) / max(mdd, 0.25)
    es95 = _empirical_cvar(-r, alpha=0.95)
    return {
        "total_r": round(tot, 2),
        "sharpe": round(sh, 3),
        "sortino": round(sortino, 3),
        "max_dd_r": round(mdd, 2),
        "calmar": round(cal, 3),
        "es_095": round(es95, 4),
    }


def _compute_dsr(daily_rets: np.ndarray, trial_srs: list[float], n_trials: int) -> float:
    t_len = len(daily_rets)
    if t_len < 30:
        return 0.0
    sd = float(np.std(daily_rets, ddof=1))
    if sd <= 1e-12:
        return 0.0
    sr_obs = float(np.mean(daily_rets) / sd)
    v_tr = max(float(np.var(trial_srs, ddof=1)) if len(trial_srs) > 1 else 0.0025, 1e-6)
    eg = 0.5772156649015329
    nt = max(int(n_trials), 2)
    sr_star = math.sqrt(v_tr) * ((1.0 - eg) * norm.ppf(1.0 - 1.0 / nt) + eg * norm.ppf(1.0 - 1.0 / (nt * math.e)))
    g3 = float(skew(daily_rets))
    g4 = float(kurtosis(daily_rets, fisher=False))
    denom_sq = max(1.0 - g3 * sr_obs + ((g4 - 1.0) / 4.0) * (sr_obs ** 2), 1e-8)
    return round(float(norm.cdf((sr_obs - sr_star) * math.sqrt(t_len - 1) / math.sqrt(denom_sq))), 4)


def _compute_cscv_pbo(mtm_map: dict[str, pd.Series], n_groups: int = 6) -> float:
    keys = list(mtm_map.keys())
    idx = mtm_map[keys[0]].index
    mat = np.column_stack([mtm_map[k].reindex(idx, fill_value=0.0).to_numpy(dtype=np.float64) for k in keys])
    groups = np.array_split(np.arange(len(idx)), n_groups)
    def _sr(a: np.ndarray) -> np.ndarray:
        sd = np.std(a, axis=0, ddof=1)
        return np.divide(np.mean(a, axis=0), sd, out=np.zeros(a.shape[1]), where=sd > 1e-12)
    ov = 0
    tot = 0
    for combo in itertools.combinations(range(n_groups), 2):
        oos = np.concatenate([groups[g] for g in combo])
        ins = np.concatenate([groups[g] for g in range(n_groups) if g not in combo])
        is_s, oo_s = _sr(mat[ins]), _sr(mat[oos])
        b = int(np.argmax(is_s))
        if (float(np.sum(oo_s <= oo_s[b])) / len(keys)) <= 0.5:
            ov += 1
        tot += 1
    return round(float(ov) / max(tot, 1), 4)


def run_allocator_shootout(mtm_df: pd.DataFrame, assets: list[str]) -> dict[str, Any]:
    """Causal expanding semi-annual rebalance: 2022 uses EW; 2023-H1..2024-H2 use strictly prior data."""
    n = len(assets)
    w_ew = _ew_weights(assets)
    port_series: dict[str, pd.Series] = {k: pd.Series(0.0, index=mtm_df.index) for k in ALLOCATORS}
    # 2022 baseline EW for all
    m22 = mtm_df.index < pd.Timestamp("2023-01-01")
    r22 = mtm_df.loc[m22].to_numpy(dtype=np.float64) @ (w_ew * n)  # sum-weighted R (= portfolio equal-risk sum)
    for k in ALLOCATORS:
        port_series[k].loc[m22] = r22

    latest_weights: dict[str, dict[str, float]] = {}
    cvar_meta: dict[str, Any] = {}
    mp_meta: dict[str, Any] = {}
    w_prev_cvar = w_ew.copy()

    for bs, be in REBALANCE_BLOCKS:
        b_s, b_e = pd.Timestamp(bs), pd.Timestamp(be)
        hist = mtm_df.loc[mtm_df.index < b_s].to_numpy(dtype=np.float64)
        blk_m = (mtm_df.index >= b_s) & (mtm_df.index <= b_e)
        blk = mtm_df.loc[blk_m].to_numpy(dtype=np.float64)
        if len(blk) == 0:
            continue
        w_iv = _inv_vol_weights(hist)
        w_hrp, e_max, n_noisy = _denoised_hrp_weights(hist)
        w_cv, cinfo = solve_cvar_lp_weights(hist, assets, w_prev=w_prev_cvar)
        w_prev_cvar = w_cv.copy()
        mp_meta = {"e_max": e_max, "n_noisy_eigenvalues": n_noisy, "n_assets": n}
        cvar_meta = cinfo

        w_map = {"EW": w_ew, "INV_VOL": w_iv, "DENOISED_HRP": w_hrp, "CVAR_LP_CONFORMAL": w_cv}
        for k, wv in w_map.items():
            # Scale by n so total risk matches EW (1.0 per asset average) for apples-to-apples R comparison
            port_series[k].loc[blk_m] = blk @ (wv * n)
            latest_weights[k] = {a: round(float(wv[i]), 4) for i, a in enumerate(assets)}

    # Compute metrics on BOTH 2023-2024 pure-OOS rebalance window AND full 2022-2024
    m_oos = mtm_df.index >= pd.Timestamp("2023-01-01")
    sr_pool = [
        float(np.mean(port_series[k].loc[m_oos].to_numpy()) / max(np.std(port_series[k].loc[m_oos].to_numpy(), ddof=1), 1e-12))
        for k in ALLOCATORS
    ]
    res: dict[str, Any] = {
        "latest_weights": latest_weights,
        "mp_denoise": mp_meta,
        "cvar_lp_latest": cvar_meta,
        "allocators": {},
        "cscv_pbo_23_24": _compute_cscv_pbo({k: port_series[k].loc[m_oos] for k in ALLOCATORS}),
    }
    for k in ALLOCATORS:
        res["allocators"][k] = {
            "oos_23_24": _perf_stats(port_series[k].loc[m_oos]),
            "full_22_24": _perf_stats(port_series[k]),
            "dsr_13_trials": _compute_dsr(port_series[k].loc[m_oos].to_numpy(), sr_pool, n_trials=13),
        }
    res["series_full"] = port_series
    return res


# ==============================================================================
# 3. DUAL PROP-FIRM DIGITAL TWIN (ZERO-LOOKAHEAD SOD_HWM, PRAGUE & NY)
# ==============================================================================

def _wilson_ci(k: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = k / n
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / den
    hlf = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / den
    return round(100.0 * max(0.0, ctr - hlf), 2), round(100.0 * min(1.0, ctr + hlf), 2)


def simulate_prop_chronological(
    trades: list[dict[str, Any]],
    acct: PropAccountSpec,
    cppi: CPPISpec,
    regime: str,
    weights: dict[str, float],
    start_ts: pd.Timestamp | None = None,
) -> dict[str, Any]:
    """
    Exact zero-intraday-lookahead SOD_HWM Digital Twin supporting BOTH 00:00 Europe/Prague & 17:00 NY resets.
    """
    clk = acct.clock
    n_assets = max(len(weights), 1)
    tr_list = [t for t in trades if start_ts is None or t["entry_sess"][clk] >= start_ts]
    if not tr_list:
        return {"status": "NO_TRADES", "breach": False, "payouts_usd": 0.0, "n_payouts": 0}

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
    open_pos: list[dict[str, Any]] = []
    daily_loss_by_asset: dict[str, int] = {}

    for sd in all_sess:
        day_counter += 1
        daily_loss_by_asset.clear()
        halted_today = False
        day_floor_daily = sod_hwm * (1.0 - DAILY_DD_LIMIT_PCT)
        day_soft_thr = sod_hwm * (1.0 - SOFT_DAILY_DD_PCT)
        day_hard_thr = sod_hwm * (1.0 - HARD_DAILY_DD_PCT)

        # Open new trades arriving in session sd
        for tr in by_entry.get(sd, []):
            if halted_today or bal <= acct.floor_guard:
                break
            can = tr["canonical"]
            if daily_loss_by_asset.get(can, 0) >= MAX_LOSSES_PER_ASSET_DAY:
                continue
            # Estimate open equity at entry using previous close (NO lookahead!)
            cur_open_risk = sum(p["risk_usd"] for p in open_pos)
            cur_open_mgn = sum(p["margin_usd"] for p in open_pos)
            eq_est = bal + sum(p["last_eod_usd"] for p in open_pos)
            cushion = max(0.0, eq_est - acct.floor_guard)
            if cushion <= 0.0:
                break

            w_mult = float(weights.get(can, 1.0 / n_assets)) * n_assets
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
            targ_risk *= float(tr["conf_sz"])

            risk_001 = float(tr["risk_001_usd"])
            mgn_001 = float(tr["margin_001_30x"] if acct.leverage <= 30.0 else tr["margin_001_100x"])
            units = math.floor(targ_risk / max(risk_001, 1e-9))
            if units < 1:
                min_lot_skips += 1
                continue
            avail_mgn = max(0.0, MAX_MARGIN_PCT * eq_est - cur_open_mgn)
            max_u_mgn = math.floor(avail_mgn / max(mgn_001, 1e-9))
            units = min(units, max_u_mgn)
            if units < 1:
                min_lot_skips += 1
                continue

            # Divide by conf_sz because tr["mtm"] already stores conf_sz-multiplied R
            eff_risk_usd = units * risk_001 / max(float(tr["conf_sz"]), 1e-9)
            mtm_dict = {d: (ce, cw) for d, ce, cw in tr["mtm"][clk][regime]}
            open_pos.append({
                "tr": tr,
                "canonical": can,
                "risk_usd": units * risk_001,
                "scale_r_usd": eff_risk_usd,
                "margin_usd": units * mgn_001,
                "exit_sd": tr["exit_sess"][clk],
                "mtm_dict": mtm_dict,
                "last_eod_usd": 0.0,
            })
            trading_days.add(sd)

        # Evaluate intraday worst equity strictly on session sd
        worst_pnl = 0.0
        for p in open_pos:
            if sd in p["mtm_dict"]:
                _, cw = p["mtm_dict"][sd]
                worst_pnl += cw * p["scale_r_usd"]
            else:
                worst_pnl += p["last_eod_usd"]
        eq_worst = bal + worst_pnl
        d_dd = max(0.0, (sod_hwm - eq_worst) / max(sod_hwm, 1e-9))
        s_dd = max(0.0, (acct.start_balance - eq_worst) / max(acct.start_balance, 1e-9))
        max_day_dd_pct = max(max_day_dd_pct, d_dd)
        max_stat_dd_pct = max(max_stat_dd_pct, s_dd)

        if eq_worst < day_floor_daily or eq_worst < acct.static_floor:
            breach = True
            phase = "BREACHED"
            break
        if eq_worst <= day_hard_thr:
            hard_hits += 1
            halted_today = True

        # Close trades ending on session sd; mark remaining open trades to EOD BEFORE advancing SOD_HWM!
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

        # Phase transitions & payouts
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
                wd = (bal - acct.retained_buffer) * PROFIT_SPLIT
                payouts_usd += wd
                bal = acct.retained_buffer
                eq_close = bal
                n_payouts += 1
            payout_clock_start = sd

        # ZERO-LOOKAHEAD SOD_HWM UPDATE AT SESSION CLOSE (strictly before next session begins!)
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
    }


def run_paired_block_mc(
    daily_r: np.ndarray,
    acct: PropAccountSpec,
    cppi: CPPISpec,
    n_paths: int = MC_PATHS,
    block: int = MC_BLOCK_SIZE,
    max_days: int = 360,
) -> dict[str, Any]:
    rng = np.random.default_rng(RANDOM_SEED)
    arr = np.asarray(daily_r, dtype=np.float64)
    n_obs = len(arr)
    if n_obs < block + 2:
        return {"pass_pct": 0.0, "ci95": [0.0, 0.0], "breach_pct": 0.0, "median_days": None, "ev_usd": -acct.fee_usd}

    n_blk = math.ceil(max_days / block)
    passes = 0
    breaches = 0
    pass_days: list[int] = []
    payout_list: list[float] = []

    for _ in range(n_paths):
        starts = rng.integers(0, n_obs - block + 1, size=n_blk)
        seq = np.concatenate([arr[s : s + block] for s in starts])[:max_days]
        bal = acct.start_balance
        sod = acct.start_balance
        phase = "P1"
        t_days = 0
        passed_d: int | None = None
        f_days = 0
        pay = 0.0
        for d_i, r_val in enumerate(seq, start=1):
            cushion = max(0.0, bal - acct.floor_guard)
            if cushion <= 0.0:
                breaches += 1
                phase = "BREACH"
                break
            risk_usd = min(cppi.cap_pct * bal, cppi.k * cushion)
            if abs(r_val) > 1e-12:
                t_days += 1
            pnl = r_val * risk_usd
            bal += pnl
            if bal < sod * (1.0 - DAILY_DD_LIMIT_PCT) or bal < acct.static_floor:
                breaches += 1
                phase = "BREACH"
                break
            if phase == "P1" and bal >= acct.p1_target and t_days >= acct.min_trading_days:
                phase = "P2"; bal = acct.start_balance; sod = acct.start_balance; t_days = 0
                continue
            if phase == "P2" and bal >= acct.p2_target and t_days >= acct.min_trading_days:
                phase = "FUNDED"; bal = acct.start_balance; sod = acct.start_balance; passed_d = d_i; passes += 1; pass_days.append(d_i)
                continue
            if phase == "FUNDED":
                f_days += 1
                if f_days >= FUNDED_EV_HORIZON_DAYS:
                    if bal > acct.retained_buffer:
                        pay = (bal - acct.retained_buffer) * PROFIT_SPLIT
                    break
            sod = bal
        payout_list.append(pay)

    ci_lo, ci_hi = _wilson_ci(passes, n_paths)
    mean_pay = float(np.mean(payout_list))
    return {
        "pass_pct": round(100.0 * passes / n_paths, 2),
        "ci95": [ci_lo, ci_hi],
        "breach_pct": round(100.0 * breaches / n_paths, 2),
        "median_days": int(np.median(pass_days)) if pass_days else None,
        "mean_90d_payout_usd": round(mean_pay, 2),
        "net_ev_usd": round(mean_pay - acct.fee_usd, 2),
    }


def run_rolling_weekly_starts(
    trades: list[dict[str, Any]],
    acct: PropAccountSpec,
    cppi: CPPISpec,
    regime: str,
    weights: dict[str, float],
) -> dict[str, Any]:
    clk = acct.clock
    all_sess = sorted({t["entry_sess"][clk] for t in trades})
    if len(all_sess) < 10:
        return {"n_starts": 0, "pass_pct": 0.0, "breach_pct": 0.0, "median_days": None}
    starts = all_sess[::5]
    passes = 0
    breaches = 0
    p_days: list[int] = []
    for st in starts:
        res = simulate_prop_chronological(trades, acct, cppi, regime, weights, start_ts=st)
        if res["breach"]:
            breaches += 1
        if res["status"] == "FUNDED":
            passes += 1
            p_days.append(int((res["p1_days"] or 0) + (res["p2_days"] or 0)))
    return {
        "n_starts": len(starts),
        "pass_pct": round(100.0 * passes / len(starts), 1),
        "breach_pct": round(100.0 * breaches / len(starts), 1),
        "median_days": int(np.median(p_days)) if p_days else None,
    }


# ==============================================================================
# 4. MAIN PIPELINE & UNSEALED STAGE 3B DRAFT PRE-REGISTRATION
# ==============================================================================

def main() -> None:
    ensure_v18_dirs()
    peak_ram = get_rss_mb()
    oos_df = pd.read_parquet(REPORTS_DIR / "stage2_v18_oos_streams.parquet")
    assert_zone3_locked(oos_df, "s3a_oos_streams")
    s2_rep = json.loads((REPORTS_DIR / "stage2_v18_meta_conformal.json").read_text(encoding="utf-8"))
    s2_by_id = {t["track_id"]: t for t in s2_rep["tracks"]}

    s_date = pd.Timestamp("2022-01-01")
    e_date = pd.Timestamp("2024-12-31")

    portfolios = (
        ("P_VIRGIN6_M1_CONF",  "TRACK_V_MSS_FVG_KZ_POOLED", VIRGIN6_ASSETS, "H4",      "sz_cthr_m1", "SMC_MSS_FVG_RETEST",     "STRICTLY_VIRGIN"),
        ("P_BENCH_JPY_M2_CONF", "TRACK_B_JPY_VB_SWEEP_KZ",   JPY2_ASSETS,    "VOLBARS", "sz_cthr_m2", "SMC_SWEEP_DISPLACEMENT", "EXPOSED_BENCHMARK"),
    )

    all_res: dict[str, Any] = {}
    max_tel_err = 0.0

    for pid, tid, assets, clk_bar, sz_col, strat, vgroup in portfolios:
        print(f"=== [{pid}] ({vgroup}) ===", flush=True)
        trades = reconstruct_portfolio_trades(oos_df, tid, assets, clk_bar, sz_col, strat)
        mtm_errs: dict[str, float] = {}
        mtm_mats: dict[str, dict[str, pd.DataFrame]] = {}
        for clock in ("NY_1700", "PRAGUE_0000"):
            mtm_mats[clock] = {}
            for reg in COST_REGIMES:
                df_m, err = build_daily_mtm_series_wrap(trades, assets, clock, reg, s_date, e_date)
                mtm_mats[clock][reg] = df_m
                mtm_errs[f"{clock}_{reg}"] = round(err, 14)
                max_tel_err = max(max_tel_err, err)

        alloc_ny_1x = run_allocator_shootout(mtm_mats["NY_1700"]["1x"], assets)
        alloc_prg_swap = run_allocator_shootout(mtm_mats["PRAGUE_0000"]["swap"], assets)

        # Select winning allocator strictly by 2023-2024 NY_1700 OOS Calmar + 0.5*Sharpe
        best_alloc = max(
            ALLOCATORS,
            key=lambda k: alloc_ny_1x["allocators"][k]["oos_23_24"]["calmar"] + 0.5 * alloc_ny_1x["allocators"][k]["oos_23_24"]["sharpe"],
        )
        print(f"  Max MtM err={max(mtm_errs.values()):.2e} | Winner Alloc={best_alloc} | PBO={alloc_ny_1x['cscv_pbo_23_24']}", flush=True)
        for k in ALLOCATORS:
            m = alloc_ny_1x["allocators"][k]["oos_23_24"]
            print(f"    {k:18s}: R={m['total_r']:+5.2f} Sh={m['sharpe']:+5.3f} DD={m['max_dd_r']:.2f} Cal={m['calmar']:+5.3f} ES95={m['es_095']:.4f}", flush=True)

        # Prop-Firm Digital Twin Matrix
        twin_rows: list[dict[str, Any]] = []
        w_win = alloc_ny_1x["latest_weights"][best_alloc]
        w_ew = alloc_ny_1x["latest_weights"]["EW"]

        for acct in PROP_ACCOUNTS:
            regs = ("1x", "2x", "swap") if acct.account_id == "FTMO_SWING_10K" else (acct.default_regime, "swap")
            for cppi in CPPI_SPECS:
                for reg in regs:
                    chrono = simulate_prop_chronological(trades, acct, cppi, reg, w_win)
                    roll_wk = run_rolling_weekly_starts(trades, acct, cppi, reg, w_win)
                    d_r = alloc_ny_1x["series_full"][best_alloc].to_numpy(dtype=np.float64) if acct.clock == "NY_1700" else alloc_prg_swap["series_full"][best_alloc].to_numpy(dtype=np.float64)
                    if reg != ("1x" if acct.clock == "NY_1700" else "swap"):
                        # Re-weight actual daily series for that exact clock & regime
                        w_vec = np.array([w_win[a] for a in assets], dtype=np.float64) * len(assets)
                        d_r = mtm_mats[acct.clock][reg].to_numpy(dtype=np.float64) @ w_vec
                    mc = run_paired_block_mc(d_r, acct, cppi)
                    twin_rows.append({
                        "account": acct.account_id,
                        "clock": acct.clock,
                        "leverage": f"1:{int(acct.leverage)}",
                        "cppi": cppi.engine_id,
                        "regime": reg,
                        "allocator": best_alloc,
                        "chrono": chrono,
                        "rolling_weekly": roll_wk,
                        "mc_2000": mc,
                    })
                    print(
                        f"    TWIN {acct.account_id:17s} {cppi.engine_id} {reg:4s} | "
                        f"Chrono={chrono['status']:7s} Pay=${chrono['payouts_usd']:.0f} DD={chrono['max_day_dd_pct']}%/{chrono['max_stat_dd_pct']}% Br={chrono['breach']} | "
                        f"MC Pass={mc['pass_pct']}% Br={mc['breach_pct']}% EV=${mc['net_ev_usd']}",
                        flush=True,
                    )

        # Strip raw pandas Series before JSON serialization
        alloc_ny_clean = {k: v for k, v in alloc_ny_1x.items() if k != "series_full"}
        alloc_prg_clean = {k: v for k, v in alloc_prg_swap.items() if k != "series_full"}
        all_res[pid] = {
            "portfolio_id": pid,
            "track_id": tid,
            "virgin_group": vgroup,
            "assets": assets,
            "n_active_trades_22_24": len(trades),
            "mtm_telescoping_errors": mtm_errs,
            "best_allocator": best_alloc,
            "allocators_ny_1x": alloc_ny_clean,
            "allocators_prague_swap": alloc_prg_clean,
            "digital_twin": twin_rows,
            "ew_weights": w_ew,
            "winning_weights": w_win,
        }
        peak_ram = max(peak_ram, get_rss_mb())
        gc.collect()

    # Log exactly 4 portfolio allocator trials (T10..T13 -> 13 / 40)
    v6_ny = all_res["P_VIRGIN6_M1_CONF"]["allocators_ny_1x"]["allocators"]
    for idx_t, ak in enumerate(ALLOCATORS, start=10):
        record_trial(
            trial_id=f"T{idx_t}_S3A_{ak}",
            stage="v18_stage3a_cvar_lp_twin",
            hypothesis=f"Stage 3A allocator {ak} on P_VIRGIN6_M1_CONF (strictly <2025)",
            n_sub_legs=6,
            metrics=v6_ny[ak]["oos_23_24"],
        )

    ledger = load_trial_ledger()
    out_json = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "peak_ram_mb": round(float(peak_ram), 2),
        "max_telescoping_err": float(max_tel_err),
        "trial_ledger": {"trials_used": ledger["trials_used"], "max_trial_budget": ledger["max_trial_budget"]},
        "portfolios": all_res,
    }
    (REPORTS_DIR / "stage3a_v18_cvar_lp_twin.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    # Write UNSEALED Stage 3B pre-registration DRAFT (NO .sha256 file yet!)
    v6 = all_res["P_VIRGIN6_M1_CONF"]
    jpy = all_res["P_BENCH_JPY_M2_CONF"]
    draft = {
        "status": "DRAFT_UNSEALED_AWAITING_USER_APPROVAL",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "zone3_window": ["2025-01-01", "2026-12-31"],
        "rolling_6m_causal_refit_schedule": [
            {"block": "2025-H1", "test_start": "2025-01-01", "test_end": "2025-06-30", "embargo_bdays": 5},
            {"block": "2025-H2", "test_start": "2025-07-01", "test_end": "2025-12-31", "embargo_bdays": 5},
            {"block": "2026-H1", "test_start": "2026-01-01", "test_end": "2026-06-30", "embargo_bdays": 5},
            {"block": "2026-H2", "test_start": "2026-07-01", "test_end": "2026-12-31", "embargo_bdays": 5},
        ],
        "pre_unseal_override_log": (
            "Explicit user-authorized override prior to touching Zone 3: "
            "TRACK_V_MSS_FVG_KZ_POOLED M1_BAGGED_RF+Isotonic+Conformal_0.5x had CPCV PBO=0.267 (4/15 splits) "
            "vs strict 0.250 threshold (1 split), while delivering 6/6 profitable virgin assets, PF=1.561, Sh=+1.370, BSS=+0.0145."
        ),
        "primary_strictly_virgin": {
            "portfolio_id": "P_VIRGIN6_M1_CONF",
            "assets": VIRGIN6_ASSETS,
            "bar_clock": "H4",
            "strategy": "SMC_MSS_FVG_RETEST",
            "use_killzone": True,
            "model": "M1_BAGGED_RF",
            "calibrator": "ISOTONIC",
            "conformal_uncertain_mult": 0.50,
            "locked_top8_features": s2_by_id["TRACK_V_MSS_FVG_KZ_POOLED"]["selected_features"],
            "allocator": v6["best_allocator"],
            "frozen_weights_reference": v6["winning_weights"],
            "cluster_caps": {"EU_Indices": 0.35, "CHF": 0.35, "CAD": 0.35, "NZD": 0.35, "AUD": 0.35, "EUR_FX": 0.35, "single_max": 0.25, "single_min": 0.05},
            "cppi_primary": "CPPI_100",
            "cppi_secondary": "CPPI_075",
        },
        "secondary_exposed_benchmark": {
            "portfolio_id": "P_BENCH_JPY_M2_CONF",
            "assets": JPY2_ASSETS,
            "bar_clock": "VOLBARS",
            "strategy": "SMC_SWEEP_DISPLACEMENT",
            "use_killzone": True,
            "model": "M2_BAGGED_ELASTICNET",
            "calibrator": "PLATT",
            "conformal_uncertain_mult": 0.50,
            "locked_top8_features": s2_by_id["TRACK_B_JPY_VB_SWEEP_KZ"]["selected_features"],
            "allocator": jpy["best_allocator"],
            "note": "EXPOSED_BENCHMARK ONLY — excluded from primary STRICTLY_VIRGIN GO/NO_GO decision.",
        },
        "go_no_go_gates_primary_virgin_only": {
            "min_pf_1x_and_recorded_spread": 1.15,
            "min_pf_full_swap": 1.05,
            "min_sharpe_1x": 0.70,
            "max_breach_pct_ftmo_prague": 0.0,
            "max_breach_pct_ny_1700": 0.0,
        },
    }
    (REPORTS_DIR / "v18_stage3b_preregistration_draft.json").write_text(json.dumps(draft, indent=2), encoding="utf-8")
    _write_stage3a_md(out_json)
    print(f"=== STAGE 3A DONE | trials={ledger['trials_used']}/{ledger['max_trial_budget']} | peak_ram={peak_ram:.2f} MB ===", flush=True)


def build_daily_mtm_series_wrap(
    trades: list[dict[str, Any]],
    assets: list[str],
    clock: str,
    regime: str,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> tuple[pd.DataFrame, float]:
    return build_daily_mtm_matrix(trades, assets, clock, regime, start_date, end_date)


def _write_stage3a_md(rep: dict[str, Any]) -> None:
    lines: list[str] = [
        "# Aurion v18 AltData + SMC/ICT AI — Stage 3A: `CVaR LP × CPPI_100` Portfolio & `FTMO 2-Step Swing` Digital Twin",
        "",
        f"- **Generated (UTC):** `{rep['generated_utc']}`",
        "- **Chronological Scope:** Strictly `vault_dev/` (`2022–2024`, `< 2025-01-01`). **ALL `6` `STRICTLY_VIRGIN` assets remain 100% SEALED.**",
        f"- **Max Dual-Clock MtM Telescoping Error (`NY_1700` & `PRAGUE_0000`):** **`{rep['max_telescoping_err']:.2e}`** (`< 1e-4`)",
        f"- **Trial Ledger:** **`{rep['trial_ledger']['trials_used']} / {rep['trial_ledger']['max_trial_budget']}`** | **Peak RAM:** **`{rep['peak_ram_mb']} MB`** (`< 1,024 MB`)",
        "",
    ]
    for pid, p in rep["portfolios"].items():
        lines.append(f"## Portfolio: `{pid}` (`{p['virgin_group']}`, Winner: **`{p['best_allocator']}`**, Active Trades: `{p['n_active_trades_22_24']}`)")
        lines.append("")
        mp = p["allocators_ny_1x"]["mp_denoise"]
        cv = p["allocators_ny_1x"]["cvar_lp_latest"]
        lines.append(f"- **MP Denoising:** `e_max = {mp['e_max']}`, noisy eigenvalues denoised = `{mp['n_noisy_eigenvalues']} / {mp['n_assets']}` | **CVaR LP:** `{cv['mode']}`, `CVaR95: {cv['ew_cvar95']} -> {cv['achieved_cvar95']}`, `turnover={cv['turnover']}` | **CSCV PBO (`23–24`):** `{p['allocators_ny_1x']['cscv_pbo_23_24']}`")
        lines.append(f"- **Latest Frozen Weights (`{p['best_allocator']}`):** `{p['winning_weights']}`")
        lines.append("")
        lines.append("### 1. 4-Allocator Shootout (`2023–2024` Causal Rebalanced OOS & `2022–2024` Full)")
        lines.append("")
        lines.append("| Allocator | `23–24 R` | `23–24 Sh` | `Sortino` | `MaxDD R` | `Calmar` | `ES_0.95` | `DSR(13)` | `22–24 R / Sh / Cal` |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")
        for ak in ALLOCATORS:
            m = p["allocators_ny_1x"]["allocators"][ak]["oos_23_24"]
            mf = p["allocators_ny_1x"]["allocators"][ak]["full_22_24"]
            dsr = p["allocators_ny_1x"]["allocators"][ak]["dsr_13_trials"]
            lines.append(
                f"| `{ak}` | `{m['total_r']:+.2f}` | **{m['sharpe']:+.3f}** | `{m['sortino']:+.3f}` | {m['max_dd_r']:.2f} | **{m['calmar']:+.3f}** | `{m['es_095']:.4f}` | `{dsr:.3f}` | `{mf['total_r']:+.2f} / {mf['sharpe']:+.2f} / {mf['calmar']:+.2f}` |"
            )
        lines.append("")
        lines.append("### 2. Dual Prop-Firm Digital Twin (`FTMO Swing 10K` + `Swap-Free 10K / 5K`)")
        lines.append("")
        lines.append("| Account (`Clock / Lev`) | Engine | Regime | Chrono Status (`P1/P2 d`) | Payouts (`#`) | Max D/S DD | Skip | Roll Wk Pass/Br | `MC 2,000` Pass `[95% CI]` | `MC` Breach | Med d | Net EV |")
        lines.append("| :--- | :---: | :---: | :--- | ---: | :--- | ---: | :--- | :--- | ---: | ---: | ---: |")
        for row in p["digital_twin"]:
            ch, rw, mc = row["chrono"], row["rolling_weekly"], row["mc_2000"]
            lines.append(
                f"| `{row['account']}` (`{row['clock']}/{row['leverage']}`) | `{row['cppi']}` | `{row['regime']}` | "
                f"`{ch['status']}` (`{ch['p1_days']}/{ch['p2_days']}`) | `${ch['payouts_usd']:.0f}` (`{ch['n_payouts']}`) | "
                f"`{ch['max_day_dd_pct']}%/{ch['max_stat_dd_pct']}%` | {ch['min_lot_skips']} | "
                f"`{rw['pass_pct']}%/{rw['breach_pct']}%` | **`{mc['pass_pct']}%`** `[{mc['ci95'][0]}, {mc['ci95'][1]}]` | **`{mc['breach_pct']}%`** | {mc['median_days']} | `${mc['net_ev_usd']}` |"
            )
        lines.append("")

    lines.append("> **STOP GATE:** Unsealed draft saved to `reports/v18_stage3b_preregistration_draft.json` (NO `.sha256` seal yet!). Zero `Zone 3` access. Awaiting explicit approval before sealing & executing ONE-SHOT Blind `Zone 3 (2025–2026)`.")
    (REPORTS_DIR / "V18_STAGE3A_CVAR_CPPI_TWIN_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
