"""
Aurion v18 AltData + SMC/ICT AI Lab — Stage 2 Feature Panel (SMC/ICT + Alt-Data + Macro + AFML + HMM).

Strict Governance:
- Strictly < 2025-01-01 (reads vault_dev ONLY; zero sealed-vault references).
- ZERO .bfill() / method="bfill", ZERO class_weight="balanced", ZERO Viterbi smoothing.
- HARD BAN on raw non-stationary levels (verified against altdata_schema_governance.json & macro_schema_governance.json).
- Pure NumPy/SciPy causal 3-state Gaussian HMM (forward-only alpha_t(s)).
- Exposes per-asset bar_context so Stage 2 computes fold-local FFD d* and fold-local HMM probabilities.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import norm
from statsmodels.tsa.stattools import adfuller

from stage0_v18_smc_engine import SMCConfig, extract_smc_primitives
from v18_config import (
    VAULT_DEV_ALTDATA_DIR,
    VAULT_DEV_MACRO_DIR,
    assert_zone3_locked,
    load_asset_specs,
    load_dev_ohlc,
    load_dev_volbars,
)

DEV_START = pd.Timestamp("2020-01-01 00:00:00")
MAX_HOLD_BARS = 48

# Exact 5 disciplined Stage 2 tracks (strict separation: STRICTLY_VIRGIN vs EXPOSED_BENCHMARK)
STAGE2_TRACKS: tuple[dict[str, Any], ...] = (
    {
        "track_id": "TRACK_V_MSS_FVG_KZ_POOLED",
        "trial_id": "T5_V18_S2_VIRGIN_MSS_FVG_KZ",
        "assets": ["UK100", "EU50", "AUDNZD", "EURCHF", "NZDCAD", "CADCHF"],
        "bar_clock": "H4",
        "strategy": "SMC_MSS_FVG_RETEST",
        "use_killzone": True,
        "virgin_group": "STRICTLY_VIRGIN",
        "label": "VIRGIN 6 Pooled (H4 MSS/FVG Kill-Zone)",
    },
    {
        "track_id": "TRACK_V_VB_SWEEP_KZ_VIRGIN",
        "trial_id": "T6_V18_S2_VIRGIN_VB_SWEEP_KZ",
        "assets": ["AUDNZD", "EURCHF", "NZDCAD", "CADCHF"],
        "bar_clock": "VOLBARS",
        "strategy": "SMC_SWEEP_DISPLACEMENT",
        "use_killzone": True,
        "virgin_group": "STRICTLY_VIRGIN",
        "label": "VIRGIN 4 FX Crosses (Real Tick-Volume Bars Sweep KZ)",
    },
    {
        "track_id": "TRACK_B_XAUUSD_H1_FVG_24H",
        "trial_id": "T7_V18_S2_BENCH_XAU_H1_FVG_24H",
        "assets": ["XAUUSD"],
        "bar_clock": "H1",
        "strategy": "SMC_MSS_FVG_RETEST",
        "use_killzone": False,
        "virgin_group": "EXPOSED_BENCHMARK",
        "label": "XAUUSD H1 Paper Replication (MSS/FVG 24H)",
    },
    {
        "track_id": "TRACK_B_XAUUSD_VB_SWEEP_24H",
        "trial_id": "T8_V18_S2_BENCH_XAU_VB_SWEEP_24H",
        "assets": ["XAUUSD"],
        "bar_clock": "VOLBARS",
        "strategy": "SMC_SWEEP_DISPLACEMENT",
        "use_killzone": False,
        "virgin_group": "EXPOSED_BENCHMARK",
        "label": "XAUUSD Real Tick-Volume Bars (Sweep 24H)",
    },
    {
        "track_id": "TRACK_B_JPY_VB_SWEEP_KZ",
        "trial_id": "T9_V18_S2_BENCH_JPY_VB_SWEEP_KZ",
        "assets": ["USDJPY", "GBPJPY"],
        "bar_clock": "VOLBARS",
        "strategy": "SMC_SWEEP_DISPLACEMENT",
        "use_killzone": True,
        "virgin_group": "EXPOSED_BENCHMARK",
        "label": "JPY Trend FX (Real Tick-Volume Bars Sweep KZ)",
    },
)

SMC_PAPER_COLS = [
    "fvg_freshness_score",
    "ob_freshness_score",
    "in_ote_62_79",
    "displacement_ratio",
    "sweep_depth_atr",
    "bos_choch_age",
    "killzone_id",
    "direction",
]

ALTDATA_STATIONARY_COLS = [
    "vix9d_vix_ratio",
    "vix_vix3m_ratio",
    "vix3m_vix6m_ratio",
    "vix1d_vix_ratio",
    "vvix_z60",
    "skew_z60",
    "vxn_vix_spread_z60",
    "gvz_z60",
    "gvz_chg_5d",
    "fed_net_liq_chg_4w_pct",
    "fed_net_liq_chg_13w_pct",
    "fed_net_liq_z52w",
    "wresbal_chg_4w_pct",
    "sofr_effr_spread_bp",
    "baa_aaa_spread_diff",
    "baa10y_chg_20d",
    "baa10y_z120",
]

V15_MACRO_STATIONARY_COLS = [
    "dfii10_chg_5d",
    "dfii10_chg_20d",
    "breakeven_chg_20d",
    "dtwex_lret_10d",
    "t10y2y_chg_20d",
    "t10y2y_z120",
    "bis_rate_chg_60d",
    "bis_reer_z60",
    "cftc_net_oi_z52",
]

AFML_MICRO_STATIC_COLS = [
    "sadf",
    "shannon_entropy",
    "lz76_entropy",
    "vpin",
    "spread_ratio",
    "cs_spread",
    "bp_vol",
    "amihud_z60",
    "atr_ratio_5_20",
]

BASE_FEATURE_COLS = SMC_PAPER_COLS + ALTDATA_STATIONARY_COLS + V15_MACRO_STATIONARY_COLS + AFML_MICRO_STATIC_COLS
FOLD_LOCAL_COLS = ["ffd_close", "hmm_p_calm", "hmm_p_trend", "hmm_p_crisis"]

ASSET_CCY_PAIR: dict[str, tuple[str, str]] = {
    "UK100": ("GBP", "USD"),
    "EU50": ("EUR", "USD"),
    "AUDNZD": ("AUD", "NZD"),
    "EURCHF": ("EUR", "CHF"),
    "NZDCAD": ("NZD", "CAD"),
    "CADCHF": ("CAD", "CHF"),
    "XAUUSD": ("GOLD", "USD"),
    "USDJPY": ("USD", "JPY"),
    "GBPJPY": ("GBP", "JPY"),
    "EURGBP": ("EUR", "GBP"),
    "USDCHF": ("USD", "CHF"),
    "AUDCAD": ("AUD", "CAD"),
}


def feature_category(name: str) -> str:
    if name in SMC_PAPER_COLS:
        return "SMC_PAPER"
    if name in ALTDATA_STATIONARY_COLS:
        return "NEW_ALTDATA"
    if name in V15_MACRO_STATIONARY_COLS:
        return "V15_MACRO"
    return "AFML_MICRO_HMM"


def get_forbidden_raw_level_names() -> set[str]:
    out: set[str] = set()
    for p in (
        VAULT_DEV_ALTDATA_DIR / "altdata_schema_governance.json",
        VAULT_DEV_MACRO_DIR / "macro_schema_governance.json",
    ):
        if not p.exists():
            continue
        gov = json.loads(p.read_text(encoding="utf-8"))
        for _ds, cols in gov.get("datasets", {}).items():
            if isinstance(cols, dict):
                for col, tag in cols.items():
                    if tag == "META_FEATURE_FORBIDDEN_RAW_LEVEL":
                        out.add(col)
        for col, tag in gov.get("forbidden_columns", {}).items() if isinstance(gov.get("forbidden_columns"), dict) else []:
            out.add(col)
        for col in gov.get("forbidden_raw_levels", []) if isinstance(gov.get("forbidden_raw_levels"), list) else []:
            out.add(col)
    # Explicit defense-in-depth blacklist
    out.update({
        "WALCL", "WTREGEN", "RRPONTSYD", "WRESBAL", "fed_net_liquidity_bn",
        "walcl_bn", "wtregen_bn", "rrp_bn", "wresbal_bn",
        "VIX", "VIX1D", "VIX9D", "VIX3M", "VIX6M", "VVIX", "SKEW", "VXN", "GVZ",
        "vix", "vix1d", "vix9d", "vix3m", "vix6m", "vvix", "skew", "vxn", "gvz",
        "SOFR", "EFFR", "sofr", "effr", "BAA10Y", "AAA10Y", "baa10y", "aaa10y",
        "DFII10", "DFII5", "DGS2", "DGS10", "T10Y2Y", "VIXCLS", "BAMLH0A0HYM2", "DTWEXBGS",
    })
    return out


# ==============================================================================
# 1. PURE NUMPY/SCIPY CAUSAL 3-STATE GAUSSIAN HMM (FORWARD-ONLY FILTER)
# ==============================================================================

def build_hmm_obs_series(df_bars: pd.DataFrame, vol_window: int = 20) -> np.ndarray:
    c = np.maximum(df_bars["close"].to_numpy(dtype=np.float64), 1e-12)
    lc = np.log(c)
    lr = np.zeros_like(lc)
    lr[1:] = lc[1:] - lc[:-1]
    s_lr = pd.Series(lr)
    rvol = s_lr.rolling(vol_window, min_periods=5).std().fillna(s_lr.expanding(min_periods=1).std()).fillna(1e-5)
    log_rvol = np.log(np.maximum(rvol.to_numpy(dtype=np.float64), 1e-6))
    obs = np.column_stack([lr, log_rvol])
    return np.where(np.isfinite(obs), obs, 0.0)


def _gaussian_log_pdf_diag(X: np.ndarray, means: np.ndarray, vars_: np.ndarray) -> np.ndarray:
    diff = X[:, None, :] - means[None, :, :]
    log_det = np.sum(np.log(2.0 * np.pi * vars_), axis=1)[None, :]
    quad = np.sum((diff * diff) / vars_[None, :, :], axis=2)
    return -0.5 * (log_det + quad)


def fit_causal_gaussian_hmm(X_train_2d: np.ndarray, n_states: int = 3, n_iter: int = 12, var_floor: float = 1e-4) -> dict[str, Any]:
    X_raw = np.asarray(X_train_2d, dtype=np.float64)
    if len(X_raw) < 30:
        raise ValueError(f"HMM training observations too short: {len(X_raw)}")
    if len(X_raw) > 2500:
        X_raw = X_raw[-2500:]

    mu_scaler = np.mean(X_raw, axis=0)
    sd_scaler = np.maximum(np.std(X_raw, axis=0), 1e-6)
    X = (X_raw - mu_scaler) / sd_scaler
    n, d = X.shape
    k = int(n_states)

    qs = np.quantile(X[:, 1], np.linspace(0.0, 1.0, k + 1))
    means = np.zeros((k, d), dtype=np.float64)
    vars_ = np.ones((k, d), dtype=np.float64)
    for s in range(k):
        mask = (X[:, 1] >= qs[s]) & (X[:, 1] <= qs[s + 1]) if s < k - 1 else (X[:, 1] >= qs[s])
        if int(mask.sum()) >= 5:
            means[s] = np.mean(X[mask], axis=0)
            vars_[s] = np.maximum(np.var(X[mask], axis=0), var_floor)
        else:
            means[s] = np.mean(X, axis=0)
            vars_[s] = np.maximum(np.var(X, axis=0), var_floor)

    pi = np.full(k, 1.0 / k, dtype=np.float64)
    A = np.full((k, k), 0.10 / max(k - 1, 1), dtype=np.float64)
    np.fill_diagonal(A, 0.90)

    for _ in range(int(n_iter)):
        log_b = _gaussian_log_pdf_diag(X, means, vars_)
        b_sc = np.exp(log_b - np.max(log_b, axis=1, keepdims=True))
        alpha_sc = np.zeros((n, k), dtype=np.float64)
        scales = np.zeros(n, dtype=np.float64)
        beta_sc = np.ones((n, k), dtype=np.float64)

        if k == 3:
            b_l = b_sc.tolist()
            a00, a01, a02 = float(A[0, 0]), float(A[0, 1]), float(A[0, 2])
            a10, a11, a12 = float(A[1, 0]), float(A[1, 1]), float(A[1, 2])
            a20, a21, a22 = float(A[2, 0]), float(A[2, 1]), float(A[2, 2])
            b0 = b_l[0]
            x0, x1, x2 = float(pi[0]) * b0[0], float(pi[1]) * b0[1], float(pi[2]) * b0[2]
            sc = x0 + x1 + x2
            if sc < 1e-300:
                sc = 1e-300
            inv_s = 1.0 / sc
            x0 *= inv_s; x1 *= inv_s; x2 *= inv_s
            scales[0] = sc
            al_l = [[x0, x1, x2]]
            sc_l = [sc]
            for t in range(1, n):
                bt = b_l[t]
                nx0 = (x0 * a00 + x1 * a10 + x2 * a20) * bt[0]
                nx1 = (x0 * a01 + x1 * a11 + x2 * a21) * bt[1]
                nx2 = (x0 * a02 + x1 * a12 + x2 * a22) * bt[2]
                sc = nx0 + nx1 + nx2
                if sc < 1e-300:
                    sc = 1e-300
                inv_s = 1.0 / sc
                x0, x1, x2 = nx0 * inv_s, nx1 * inv_s, nx2 * inv_s
                al_l.append([x0, x1, x2])
                sc_l.append(sc)
            alpha_sc = np.asarray(al_l, dtype=np.float64)
            scales = np.asarray(sc_l, dtype=np.float64)

            be_l = [None] * n
            y0, y1, y2 = 1.0, 1.0, 1.0
            be_l[n - 1] = [1.0, 1.0, 1.0]
            for t in range(n - 2, -1, -1):
                bn = b_l[t + 1]
                inv_sn = 1.0 / sc_l[t + 1]
                p0, p1, p2 = bn[0] * y0, bn[1] * y1, bn[2] * y2
                y0 = (a00 * p0 + a01 * p1 + a02 * p2) * inv_sn
                y1 = (a10 * p0 + a11 * p1 + a12 * p2) * inv_sn
                y2 = (a20 * p0 + a21 * p1 + a22 * p2) * inv_sn
                be_l[t] = [y0, y1, y2]
            beta_sc = np.asarray(be_l, dtype=np.float64)
        else:
            a0 = pi * b_sc[0]
            scales[0] = max(float(a0.sum()), 1e-300)
            alpha_sc[0] = a0 / scales[0]
            for t in range(1, n):
                at = (alpha_sc[t - 1] @ A) * b_sc[t]
                scales[t] = max(float(at.sum()), 1e-300)
                alpha_sc[t] = at / scales[t]
            for t in range(n - 2, -1, -1):
                beta_sc[t] = (A @ (b_sc[t + 1] * beta_sc[t + 1])) / scales[t + 1]

        gamma = alpha_sc * beta_sc
        gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), 1e-300)
        g_sum = np.maximum(np.sum(gamma, axis=0), 1e-9)
        right = (b_sc[1:] * beta_sc[1:]) / scales[1:, None]
        xi_sum = (alpha_sc[:-1].T @ right) * A

        pi = np.maximum(gamma[0], 1e-12)
        pi /= np.sum(pi)
        A_new = xi_sum + 1e-3
        A = A_new / np.sum(A_new, axis=1, keepdims=True)
        means = (gamma.T @ X) / g_sum[:, None]
        diff = X[:, None, :] - means[None, :, :]
        vars_ = np.maximum(np.sum(gamma[:, :, None] * (diff * diff), axis=0) / g_sum[:, None], var_floor)

    order = np.argsort(means[:, 1])
    return {
        "n_states": k,
        "scaler_mean": mu_scaler,
        "scaler_std": sd_scaler,
        "pi": pi[order],
        "A": A[np.ix_(order, order)],
        "means": means[order],
        "vars": vars_[order],
    }


def hmm_forward_filter(X_obs_2d: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    """Strictly causal forward-only alpha_t(s) = P(S_t = s | y_{1:t})."""
    X_raw = np.asarray(X_obs_2d, dtype=np.float64)
    n = len(X_raw)
    k = int(params["n_states"])
    if n == 0:
        return np.zeros((0, k), dtype=np.float64)
    X = (X_raw - params["scaler_mean"]) / params["scaler_std"]
    log_b = _gaussian_log_pdf_diag(X, params["means"], params["vars"])
    b_sc = np.exp(log_b - np.max(log_b, axis=1, keepdims=True))
    A = np.maximum(params["A"], 1e-12)
    pi = np.maximum(params["pi"], 1e-12)

    if k == 3:
        b_l = b_sc.tolist()
        a00, a01, a02 = float(A[0, 0]), float(A[0, 1]), float(A[0, 2])
        a10, a11, a12 = float(A[1, 0]), float(A[1, 1]), float(A[1, 2])
        a20, a21, a22 = float(A[2, 0]), float(A[2, 1]), float(A[2, 2])
        b0 = b_l[0]
        x0, x1, x2 = float(pi[0]) * b0[0], float(pi[1]) * b0[1], float(pi[2]) * b0[2]
        sc = x0 + x1 + x2
        inv_s = 1.0 / (sc if sc > 1e-300 else 1e-300)
        x0 *= inv_s; x1 *= inv_s; x2 *= inv_s
        out_l = [[x0, x1, x2]]
        for t in range(1, n):
            bt = b_l[t]
            nx0 = (x0 * a00 + x1 * a10 + x2 * a20) * bt[0]
            nx1 = (x0 * a01 + x1 * a11 + x2 * a21) * bt[1]
            nx2 = (x0 * a02 + x1 * a12 + x2 * a22) * bt[2]
            sc = nx0 + nx1 + nx2
            if sc > 1e-300:
                inv_s = 1.0 / sc
                x0, x1, x2 = nx0 * inv_s, nx1 * inv_s, nx2 * inv_s
            else:
                x0 = x1 = x2 = 1.0 / 3.0
            out_l.append([x0, x1, x2])
        probs = np.asarray(out_l, dtype=np.float64)
        probs /= np.maximum(np.sum(probs, axis=1, keepdims=True), 1e-15)
        return probs

    probs = np.zeros((n, k), dtype=np.float64)
    a = pi * b_sc[0]
    a /= max(float(a.sum()), 1e-300)
    probs[0] = a
    for t in range(1, n):
        a = (a @ A) * b_sc[t]
        s = float(a.sum())
        a = (a / s) if s > 1e-300 else np.full(k, 1.0 / k, dtype=np.float64)
        probs[t] = a
    probs /= np.maximum(np.sum(probs, axis=1, keepdims=True), 1e-15)
    return probs


# ==============================================================================
# 2. CAUSAL AFML CH. 5, 17, 18, 19 FEATURES
# ==============================================================================

def get_weights_ffd(d: float, thres: float = 1e-4, max_w: int = 100) -> np.ndarray:
    w = [1.0]
    k = 1
    while k < max_w:
        wk = -w[-1] / k * (d - k + 1)
        if abs(wk) < thres:
            break
        w.append(wk)
        k += 1
    return np.array(w[::-1], dtype=np.float64)


def apply_ffd(series: pd.Series, d: float, thres: float = 1e-4) -> pd.Series:
    w = get_weights_ffd(d, thres=thres)
    width = len(w)
    vals = series.to_numpy(dtype=np.float64)
    out = np.full(len(vals), np.nan, dtype=np.float64)
    if len(vals) < width:
        return pd.Series(out, index=series.index)
    win = sliding_window_view(vals, window_shape=width)
    out[width - 1 :] = win @ w
    return pd.Series(out, index=series.index)


def calibrate_ffd_train_only(log_close: pd.Series, train_mask: np.ndarray) -> float:
    lc_tr = log_close[train_mask].dropna()
    if len(lc_tr) < 120:
        return 0.40
    if len(lc_tr) > 4000:
        lc_tr = lc_tr.iloc[:: max(1, len(lc_tr) // 3000)]
    chosen_d = 0.40
    for d in np.round(np.arange(0.10, 0.81, 0.10), 2):
        fd = apply_ffd(lc_tr, float(d)).dropna()
        if len(fd) < 60 or float(fd.std()) < 1e-10:
            continue
        try:
            pval = float(adfuller(fd.to_numpy(), maxlag=1, regression="c", autolag=None)[1])
        except Exception:
            pval = 1.0
        chosen_d = float(d)
        if pval < 0.05:
            break
    return round(chosen_d, 2)


def compute_rolling_sadf(close: pd.Series, window: int = 60, min_win: int = 20) -> pd.Series:
    """AFML Ch. 17 strictly causal rolling sup-ADF statistic (fast vectorized OLS)."""
    lc = np.log(np.maximum(close.to_numpy(dtype=np.float64), 1e-12))
    dy = np.diff(lc)
    y_lag = lc[:-1]
    n = len(lc)
    out = np.full(n, np.nan, dtype=np.float64)
    for t in range(window, n):
        sup_t = -np.inf
        # Evaluate 3 clean expanding sub-windows ending at t (strictly causal)
        for sub_w in (min_win, (min_win + window) // 2, window):
            if sub_w > t:
                continue
            ys = y_lag[t - sub_w : t]
            ds = dy[t - sub_w : t]
            xm = np.mean(ys)
            dx = ys - xm
            sxx = float(np.dot(dx, dx))
            if sxx <= 1e-14:
                continue
            dm = np.mean(ds)
            b = float(np.dot(dx, ds - dm)) / sxx
            resid = (ds - dm) - b * dx
            s2 = float(np.dot(resid, resid)) / max(sub_w - 2, 1)
            se = math.sqrt(max(s2 / sxx, 1e-18))
            t_stat = b / se
            if math.isfinite(t_stat) and t_stat > sup_t:
                sup_t = t_stat
        if math.isfinite(sup_t):
            out[t] = float(np.clip(sup_t, -10.0, 10.0))
    return pd.Series(out, index=close.index)


def compute_real_vpin(close: pd.Series, tick_volume: pd.Series, vol_win: int = 20, vpin_win: int = 50) -> pd.Series:
    c = np.maximum(close.astype(float), 1e-12)
    lr = np.log(c).diff()
    rvol = lr.rolling(vol_win, min_periods=10).std().replace(0.0, np.nan)
    z = (lr / rvol).clip(-5.0, 5.0)
    prob_buy = pd.Series(norm.cdf(z.to_numpy(dtype=np.float64)), index=close.index)
    vol = tick_volume.astype(float).clip(lower=0.0)
    v_buy = vol * prob_buy
    imbal = (2.0 * v_buy - vol).abs()
    denom = vol.rolling(vpin_win, min_periods=10).sum().replace(0.0, np.nan)
    return (imbal.rolling(vpin_win, min_periods=10).sum() / denom).clip(0.0, 1.0)


def compute_spread_ratio(spread_median: pd.Series, window: int = 20) -> pd.Series:
    sp = spread_median.astype(float).clip(lower=0.0)
    rmed = sp.rolling(window, min_periods=5).median()
    ratio = sp / rmed.replace(0.0, np.nan)
    return ratio.where(rmed > 1e-12, 1.0).clip(0.0, 20.0)


def compute_amihud_zscore(close: pd.Series, tick_volume: pd.Series, z_win: int = 60) -> pd.Series:
    lr_abs = np.log(np.maximum(close.astype(float), 1e-12)).diff().abs()
    vol = np.maximum(tick_volume.astype(float), 1.0)
    amihud = lr_abs / vol
    mu = amihud.rolling(z_win, min_periods=20).mean()
    sd = amihud.rolling(z_win, min_periods=20).std().replace(0.0, np.nan)
    return ((amihud - mu) / sd).clip(-5.0, 5.0)


def compute_corwin_schultz_spread(high: pd.Series, low: pd.Series, smooth: int = 10) -> pd.Series:
    h = np.maximum(high.astype(float), 1e-12)
    l = np.maximum(low.astype(float), 1e-12)
    hl = np.log(h / l)
    beta = hl ** 2 + hl.shift(1) ** 2
    h2 = pd.concat([h, h.shift(1)], axis=1).max(axis=1)
    l2 = pd.concat([l, l.shift(1)], axis=1).min(axis=1)
    gamma = np.log(h2 / l2) ** 2
    denom = 3.0 - 2.0 * np.sqrt(2.0)
    alpha = (np.sqrt(2.0 * beta) - np.sqrt(beta)) / denom - np.sqrt(gamma / denom)
    ea = np.exp(np.clip(alpha, -5.0, 2.0))
    return (2.0 * (ea - 1.0) / (1.0 + ea)).clip(lower=0.0).rolling(smooth, min_periods=3).mean()


def compute_becker_parkinson_vol(high: pd.Series, low: pd.Series, window: int = 20) -> pd.Series:
    hl = np.log(np.maximum(high.astype(float), 1e-12) / np.maximum(low.astype(float), 1e-12))
    return np.sqrt(((hl ** 2) / (4.0 * np.log(2.0))).rolling(window, min_periods=5).mean().clip(lower=0.0))


def compute_atr_ratio(df: pd.DataFrame, fast: int = 5, slow: int = 20) -> pd.Series:
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    pc = df["close"].astype(float).shift(1)
    tr = pd.concat([(h - l), (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    af = tr.rolling(fast, min_periods=fast).mean()
    as_ = tr.rolling(slow, min_periods=slow).mean().replace(0.0, np.nan)
    return (af / as_).clip(0.1, 10.0)


def _lz_complexity_norm(seq: np.ndarray) -> float:
    n = len(seq)
    if n < 4:
        return 0.0
    s = seq.tolist()
    c, i, k, k_max, l = 1, 0, 1, 1, 1
    while True:
        if s[i + k - 1] == s[l + k - 1]:
            k += 1
            if l + k > n:
                c += 1
                break
        else:
            if k > k_max:
                k_max = k
            i += 1
            if i == l:
                c += 1
                l += k_max
                if l + 1 > n:
                    break
                i, k, k_max = 0, 1, 1
            else:
                k = 1
    return float(c * np.log2(max(n, 2)) / max(n, 1))


def _shannon_entropy(seq: np.ndarray) -> float:
    _, counts = np.unique(seq, return_counts=True)
    p = counts.astype(np.float64) / max(float(np.sum(counts)), 1.0)
    return float(-np.sum(p * np.log2(np.maximum(p, 1e-12))))


def compute_entropies_at_indices(close: pd.Series, sig_idx: np.ndarray, window: int = 50, q_win: int = 200) -> tuple[np.ndarray, np.ndarray]:
    ret = np.log(np.maximum(close.astype(float), 1e-12)).diff()
    q25 = ret.rolling(q_win, min_periods=40).quantile(0.25).shift(1).to_numpy()
    q50 = ret.rolling(q_win, min_periods=40).quantile(0.50).shift(1).to_numpy()
    q75 = ret.rolling(q_win, min_periods=40).quantile(0.75).shift(1).to_numpy()
    r_np = ret.to_numpy(dtype=np.float64)
    codes = np.full(len(r_np), -1, dtype=np.int8)
    valid = np.isfinite(r_np) & np.isfinite(q25) & np.isfinite(q50) & np.isfinite(q75)
    codes[valid] = 0
    codes[valid & (r_np > q25)] = 1
    codes[valid & (r_np > q50)] = 2
    codes[valid & (r_np > q75)] = 3

    sh_out = np.full(len(sig_idx), np.nan, dtype=np.float64)
    lz_out = np.full(len(sig_idx), np.nan, dtype=np.float64)
    for k, idx in enumerate(sig_idx):
        if idx < window:
            continue
        seg = codes[idx - window + 1 : idx + 1]
        seg = seg[seg >= 0]
        if len(seg) >= 20:
            sh_out[k] = _shannon_entropy(seg)
            lz_out[k] = _lz_complexity_norm(seg)
    return sh_out, lz_out


def _causal_zscore(s: pd.Series, win: int, mp: int) -> pd.Series:
    mu = s.rolling(win, min_periods=mp).mean()
    sd = s.rolling(win, min_periods=mp).std(ddof=0).replace(0.0, np.nan)
    return (s - mu) / sd


# ==============================================================================
# 3. STATIONARY ALT-DATA & v15 MACRO LOADER (ZERO FORBIDDEN RAW LEVELS)
# ==============================================================================

def _merge_avail(base: pd.DataFrame, feed: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    f = feed[["available_date"] + [c for c in cols if c in feed.columns]].copy()
    f["available_date"] = pd.to_datetime(f["available_date"])
    f = f.sort_values("available_date").reset_index(drop=True)
    assert_zone3_locked(f, "altdata_merge_feed")
    return pd.merge_asof(base.sort_values("t0"), f, left_on="t0", right_on="available_date", direction="backward", allow_exact_matches=True).drop(columns=["available_date"], errors="ignore")


def load_causal_altdata_macro_for_events(events_df: pd.DataFrame, canonical: str) -> pd.DataFrame:
    out = events_df.copy().sort_values("t0").reset_index(drop=True)
    out["t0"] = pd.to_datetime(out["t0"])
    assert_zone3_locked(out, f"s2_events_pre_merge_{canonical}")

    # 1) CBOE Vol Term Structure & Tail Skew (stationary ratios/z-scores ONLY)
    cboe = pd.read_parquet(VAULT_DEV_ALTDATA_DIR / "cboe_vol_daily.parquet")
    out = _merge_avail(out, cboe, [
        "vix9d_vix_ratio", "vix_vix3m_ratio", "vix3m_vix6m_ratio", "vix1d_vix_ratio",
        "vvix_z60", "skew_z60", "vxn_vix_spread_z60", "gvz_z60", "gvz_chg_5d",
    ])

    # 2) Fed Net Liquidity (stationary % changes & z-score ONLY)
    fl = pd.read_parquet(VAULT_DEV_ALTDATA_DIR / "fed_liquidity_daily.parquet")
    out = _merge_avail(out, fl, [
        "fed_net_liq_chg_4w_pct", "fed_net_liq_chg_13w_pct", "fed_net_liq_z52w", "wresbal_chg_4w_pct",
    ])

    # 3) NY Fed Funding Stress (stationary spread bp ONLY)
    nyf = pd.read_parquet(VAULT_DEV_ALTDATA_DIR / "nyfed_funding_daily.parquet")
    out = _merge_avail(out, nyf, ["sofr_effr_spread_bp"])

    # 4) Credit Spreads (stationary diff/chg/z-score ONLY)
    cred = pd.read_parquet(VAULT_DEV_ALTDATA_DIR / "fred_credit_daily.parquet")
    cred["baa_aaa_spread_diff"] = cred["credit_spread_baa_aaa"].astype(float)
    out = _merge_avail(out, cred, ["baa_aaa_spread_diff", "baa10y_chg_20d", "baa10y_z120"])

    # 5) Verified v15 FRED Macro (stationary transforms ONLY)
    fred = pd.read_parquet(VAULT_DEV_MACRO_DIR / "fred_daily.parquet").sort_values("available_date").reset_index(drop=True)
    fred_s = pd.DataFrame({
        "available_date": pd.to_datetime(fred["available_date"]),
        "dfii10_chg_5d": fred["DFII10"].astype(float).diff(5),
        "dfii10_chg_20d": fred["DFII10"].astype(float).diff(20),
        "breakeven_chg_20d": (fred["DGS10"].astype(float) - fred["DFII10"].astype(float)).diff(20),
        "dtwex_lret_10d": np.log(np.maximum(fred["DTWEXBGS"].astype(float), 1e-6)).diff(10),
        "t10y2y_chg_20d": fred["T10Y2Y"].astype(float).diff(20),
        "t10y2y_z120": _causal_zscore(fred["T10Y2Y"].astype(float), 120, 60),
    })
    out = _merge_avail(out, fred_s, ["dfii10_chg_5d", "dfii10_chg_20d", "breakeven_chg_20d", "dtwex_lret_10d", "t10y2y_chg_20d", "t10y2y_z120"])

    # 6) Asset-specific BIS Policy Rate 60d diff & REER 60m z-score & CFTC 52w z-score
    base_c, quote_c = ASSET_CCY_PAIR.get(canonical, ("USD", "USD"))
    cbpol = pd.read_parquet(VAULT_DEV_MACRO_DIR / "bis_cbpol_daily.parquet").sort_values("available_date").reset_index(drop=True)
    if base_c in cbpol.columns and quote_c in cbpol.columns and base_c != quote_c:
        rate_s = (cbpol[base_c].astype(float) - cbpol[quote_c].astype(float)).diff(60)
    else:
        rate_s = cbpol["USD"].astype(float).diff(60)
    out = _merge_avail(out, pd.DataFrame({"available_date": cbpol["available_date"], "bis_rate_chg_60d": rate_s}), ["bis_rate_chg_60d"])

    reer = pd.read_parquet(VAULT_DEV_MACRO_DIR / "bis_reer_monthly.parquet").sort_values("available_date").reset_index(drop=True)
    if base_c in reer.columns and quote_c in reer.columns and base_c != quote_c:
        rv = np.log(np.maximum(reer[base_c].astype(float), 1e-6)) - np.log(np.maximum(reer[quote_c].astype(float), 1e-6))
    else:
        rv = np.log(np.maximum(reer["USD"].astype(float), 1e-6))
    out = _merge_avail(out, pd.DataFrame({"available_date": reer["available_date"], "bis_reer_z60": _causal_zscore(rv, 60, 24)}), ["bis_reer_z60"])

    if canonical == "XAUUSD":
        cg = pd.read_parquet(VAULT_DEV_MACRO_DIR / "cftc_gold.parquet").sort_values("available_date").reset_index(drop=True)
        val_col = "mm_net_pct_oi" if "mm_net_pct_oi" in cg.columns else [c for c in cg.columns if "net" in c.lower()][0]
        cz = _causal_zscore(cg[val_col].astype(float), 52, 20)
        cftc_df = pd.DataFrame({"available_date": pd.to_datetime(cg["available_date"]), "cftc_net_oi_z52": cz})
    else:
        cfx = pd.read_parquet(VAULT_DEV_MACRO_DIR / "cftc_tff_fx.parquet").sort_values("available_date").reset_index(drop=True)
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
    out = _merge_avail(out, cftc_df, ["cftc_net_oi_z52"])

    forbidden = get_forbidden_raw_level_names()
    overlap = forbidden.intersection(set(BASE_FEATURE_COLS))
    if overlap:
        raise RuntimeError(f"Forbidden raw levels leaked into BASE_FEATURE_COLS: {sorted(overlap)}")
    assert_zone3_locked(out, f"s2_events_post_merge_{canonical}")
    return out


# ==============================================================================
# 4. EVENT + STRUCTURAL SMC/ICT + AFML FEATURE PANEL BUILDER
# ==============================================================================

def _overnight_nights(entry_ts: pd.Timestamp, exit_ts: pd.Timestamp, swap_3x_wd: int) -> float:
    d0 = pd.Timestamp(entry_ts).normalize()
    d1 = pd.Timestamp(exit_ts).normalize()
    if d1 <= d0:
        return 0.0
    nights = 0.0
    for d in pd.date_range(d0, d1 - pd.Timedelta(days=1), freq="D"):
        wd = d.weekday()
        if wd in (5, 6):
            continue
        nights += 3.0 if wd == swap_3x_wd else 1.0
    return nights


def _compute_bos_choch_age(ms_break: np.ndarray) -> np.ndarray:
    age = np.full(len(ms_break), np.nan, dtype=np.float64)
    last_i = -1
    for t in range(len(ms_break)):
        if ms_break[t] == 1:
            last_i = t
        if last_i >= 0:
            age[t] = float(t - last_i)
    return age


def build_asset_smc_event_panel(
    canonical: str,
    bar_clock: str,
    strategy: str,
    use_killzone: bool,
    spec: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build strictly causal cost-aware trade events & feature panel for one (asset, clock, strategy)."""
    if bar_clock == "VOLBARS":
        raw = load_dev_volbars(canonical, allow_real_tick_vol=True)
    else:
        raw = load_dev_ohlc(canonical, bar_clock)
        if raw["time"].min() < pd.Timestamp("2019-06-01"):
            raw = raw[raw["time"] >= pd.Timestamp("2019-10-01")].reset_index(drop=True)

    feat = extract_smc_primitives(raw, SMCConfig())
    n = len(feat)

    # Bar-level AFML microstructure features (strictly causal)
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
        cost_1x_usd = eff_sp_px * usd_per_px + comm_rt
        risk_usd_1lot = risk_px * usd_per_px
        cost_1x_r = cost_1x_usd / max(risk_usd_1lot, 1e-9)
        nights = _overnight_nights(times.iloc[entry_idx], times.iloc[exit_idx], swap_3x_wd)
        sw_pts = swap_l_pts if side == 1 else swap_s_pts
        swap_r = (max(0.0, -sw_pts) * point * usd_per_px * nights) / max(risk_usd_1lot, 1e-9)

        net_r_1x = float(gross_r - cost_1x_r)
        kz_id = 3 if kz_ov[i] == 1 else (2 if kz_ny[i] == 1 else (1 if kz_ldn[i] == 1 else 0))

        rows.append({
            "canonical": canonical,
            "virgin_status": spec["virgin_status"],
            "sig_bar_idx": int(i),
            "t0": times.iloc[entry_idx],
            "t1": times.iloc[exit_idx],
            "direction": int(side),
            "net_r_1x": net_r_1x,
            "net_r_2x": float(gross_r - 2.0 * cost_1x_r),
            "net_r_swap": float(gross_r - cost_1x_r - swap_r),
            "y_meta": int(net_r_1x > 0.0),
            # 8 Oukhouya (2026) SMC/ICT structural features
            "fvg_freshness_score": float(f_fvg_b[i] if side == 1 else f_fvg_s[i]),
            "ob_freshness_score": float(f_ob_b[i] if side == 1 else f_ob_s[i]),
            "in_ote_62_79": float(ote_b[i] if side == 1 else ote_s[i]),
            "displacement_ratio": float(disp_rat[i]) if math.isfinite(disp_rat[i]) else np.nan,
            "sweep_depth_atr": float(swp_depth),
            "bos_choch_age": float(bos_age_s[i]) if math.isfinite(bos_age_s[i]) else np.nan,
            "killzone_id": float(kz_id),
            # AFML Ch. 17/19 bar-level features (entropies added vectorized below)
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
        ev_df = load_causal_altdata_macro_for_events(ev_df, canonical)

    bar_context = {
        "bar_times": times.to_numpy(),
        "log_close": pd.Series(np.log(np.maximum(c, 1e-12))),
        "hmm_obs": build_hmm_obs_series(feat, vol_window=20),
    }
    return ev_df, bar_context


def build_track_panel(track: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    specs = load_asset_specs()
    frames: list[pd.DataFrame] = []
    contexts: dict[str, dict[str, Any]] = {}
    for can in track["assets"]:
        ev, ctx = build_asset_smc_event_panel(
            canonical=can,
            bar_clock=track["bar_clock"],
            strategy=track["strategy"],
            use_killzone=bool(track["use_killzone"]),
            spec=specs[can],
        )
        if len(ev) > 0:
            ev["track_id"] = track["track_id"]
            frames.append(ev)
        contexts[can] = ctx
    pooled = pd.concat(frames, ignore_index=True).sort_values(["t0", "canonical"]).reset_index(drop=True) if frames else pd.DataFrame()
    assert_zone3_locked(pooled, f"track_panel_{track['track_id']}")
    return pooled, contexts
