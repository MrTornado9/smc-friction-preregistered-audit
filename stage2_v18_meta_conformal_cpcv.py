"""
Aurion v18 AltData + SMC/ICT AI Lab — Stage 2:
MLAM VI/ONC/CFI Pruning, 3-Way Model Shootout (Bagged RF / Bagged ElasticNet / Shallow XGB No-CW),
Platt vs Isotonic Calibration, Split Conformal Prediction (90%), Rolling 6M Refit & Purged CPCV (N=6, k=2).

Strict Governance:
- Strictly < 2025-01-01 (vault_dev ONLY; zero sealed-vault references).
- ZERO .bfill(), ZERO class_weight="balanced", ZERO raw non-stationary levels.
- Fold-local SimpleImputer + StandardScaler + asset-specific Causal HMM + FFD d* + OOF Calibrator + Conformal.
- Logs 5 track family trials (T5..T9 -> total 9 / 40, <= 12 / 40).
"""

from __future__ import annotations

import gc
import itertools
import json
import math
import warnings
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import kurtosis, norm, skew
from sklearn.cluster import KMeans
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, mutual_info_score, silhouette_samples
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from stage2_v18_features import (
    BASE_FEATURE_COLS,
    FOLD_LOCAL_COLS,
    STAGE2_TRACKS,
    apply_ffd,
    build_track_panel,
    calibrate_ffd_train_only,
    feature_category,
    fit_causal_gaussian_hmm,
    get_forbidden_raw_level_names,
    hmm_forward_filter,
)
from v18_config import (
    REPORTS_DIR,
    assert_zone3_locked,
    ensure_v18_dirs,
    get_rss_mb,
    load_trial_ledger,
    record_trial,
)

warnings.filterwarnings("ignore", category=UserWarning)
RANDOM_SEED = 42
EMBARGO_BDAYS = 5
CONFORMAL_ALPHA = 0.10  # 90% nominal coverage
DISCRETE_ACTIVE_SIZES = np.array([0.25, 0.50, 0.75, 1.00], dtype=np.float64)
ALL_CANDIDATE_COLS = BASE_FEATURE_COLS + FOLD_LOCAL_COLS

ROLLING_6M_BLOCKS: list[tuple[str, str]] = [
    ("2022-01-01 00:00:00", "2022-06-30 23:59:59"),
    ("2022-07-01 00:00:00", "2022-12-31 23:59:59"),
    ("2023-01-01 00:00:00", "2023-06-30 23:59:59"),
    ("2023-07-01 00:00:00", "2023-12-31 23:59:59"),
    ("2024-01-01 00:00:00", "2024-06-30 23:59:59"),
    ("2024-07-01 00:00:00", "2024-12-31 23:59:59"),
]


# ==============================================================================
# 1. AFML CH. 4 UNIQUENESS, TIME DECAY, BET SIZING & CONFORMAL PREDICTION
# ==============================================================================

def _ts_to_epoch_ns(arr: pd.Series | np.ndarray) -> np.ndarray:
    s = pd.to_datetime(arr)
    return (s - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy(dtype=np.float64) * 1e3


def compute_average_uniqueness(t0_arr: pd.Series | np.ndarray, t1_arr: pd.Series | np.ndarray) -> tuple[np.ndarray, float]:
    n = len(t0_arr)
    if n == 0:
        return np.ones(0, dtype=np.float64), 1.0
    t0_v = _ts_to_epoch_ns(t0_arr)
    t1_v = np.maximum(_ts_to_epoch_ns(t1_arr), t0_v + 1.0)
    # Event-sweep concurrency (O(n log n) RAM-safe even for 2000+ pooled events!)
    pts = np.unique(np.concatenate([t0_v, t1_v]))
    if len(pts) < 2:
        return np.ones(n, dtype=np.float64), 1.0
    mids = 0.5 * (pts[:-1] + pts[1:])
    # Compute interval concurrency via difference array
    i0 = np.searchsorted(pts, t0_v)
    i1 = np.searchsorted(pts, t1_v)
    diff = np.zeros(len(pts), dtype=np.int32)
    np.add.at(diff, i0, 1)
    np.add.at(diff, i1, -1)
    conc = np.cumsum(diff[:-1]).astype(np.float64)
    inv_c = np.divide(1.0, conc, out=np.zeros_like(conc), where=conc > 0)
    pref = np.concatenate([[0.0], np.cumsum(inv_c)])
    counts = np.maximum((i1 - i0).astype(np.float64), 1.0)
    u = np.clip((pref[i1] - pref[i0]) / counts, 1e-6, 1.0)
    return u, float(np.mean(u))


def compute_time_decay_weights(u: np.ndarray, c: float = 0.50) -> np.ndarray:
    u_arr = np.asarray(u, dtype=np.float64)
    n = len(u_arr)
    if n == 0:
        return u_arr
    cum_u = np.cumsum(u_arr)
    max_u = float(cum_u[-1])
    if max_u <= 1e-12:
        return np.ones(n, dtype=np.float64)
    w = u_arr * np.clip(((1.0 - float(c)) / max_u) * cum_u + float(c), 0.0, 1.0)
    return w * (float(n) / max(float(np.sum(w)), 1e-12))


def compute_causal_p_be(net_r_train: np.ndarray) -> float:
    r = np.asarray(net_r_train, dtype=np.float64)
    wins = r[r > 0.0]
    losses = -r[r < 0.0]
    if len(wins) == 0 or len(losses) == 0:
        return 0.50
    p_be = float(np.mean(losses)) / max(float(np.mean(wins)) + float(np.mean(losses)), 1e-12)
    return float(np.clip(p_be, 0.25, 0.65))


def map_prob_to_bet_size(probs: np.ndarray, p_be: float, sigma_p: float) -> np.ndarray:
    p = np.asarray(probs, dtype=np.float64)
    sig = max(float(sigma_p), 0.03)
    out = np.zeros(len(p), dtype=np.float64)
    above = p > p_be
    if np.any(above):
        z = (p[above] - p_be) / sig
        raw_sz = np.clip(2.0 * norm.cdf(z) - 1.0, 0.0, 1.0)
        idx = np.argmin(np.abs(raw_sz[:, None] - DISCRETE_ACTIVE_SIZES[None, :]), axis=1)
        out[above] = DISCRETE_ACTIVE_SIZES[idx]
    return out


def compute_split_conformal_sets(
    p_cal_oof: np.ndarray,
    y_cal: np.ndarray,
    p_test: np.ndarray,
    alpha: float = CONFORMAL_ALPHA,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Distribution-free Split Conformal Prediction (nominal 1-alpha coverage).
    Returns: (in_0_mask, in_1_mask, q_hat) for test points.
    """
    p_c = np.clip(np.asarray(p_cal_oof, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y_c = np.asarray(y_cal, dtype=int)
    p_t = np.clip(np.asarray(p_test, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    n_c = len(y_c)
    if n_c < 10:
        return np.ones(len(p_t), dtype=bool), np.ones(len(p_t), dtype=bool), 1.0
    scores = np.where(y_c == 1, 1.0 - p_c, p_c)
    level = min(1.0, math.ceil((n_c + 1) * (1.0 - alpha)) / float(n_c))
    q_hat = float(np.quantile(scores, level))
    in_1 = (1.0 - p_t) <= q_hat
    in_0 = p_t <= q_hat
    # Empty set safety: fall back to uncertain {0,1} rather than undefined prediction
    empty = (~in_0) & (~in_1)
    in_0[empty] = True
    in_1[empty] = True
    return in_0, in_1, q_hat


def apply_conformal_sizing(base_size: np.ndarray, in_0: np.ndarray, in_1: np.ndarray, uncertain_mult: float = 0.50) -> np.ndarray:
    """
    Confident {1}: full base_size
    Uncertain {0,1}: base_size * uncertain_mult (0.50 throttle or 0.0 skip)
    Confident {0}: 0.0 (blocked)
    """
    sz = np.asarray(base_size, dtype=np.float64).copy()
    conf_pos = in_1 & (~in_0)
    conf_neg = in_0 & (~in_1)
    uncertain = in_0 & in_1
    out = np.zeros_like(sz)
    out[conf_pos] = sz[conf_pos]
    out[uncertain] = sz[uncertain] * float(uncertain_mult)
    out[conf_neg] = 0.0
    return out


# ==============================================================================
# 2. PURGED K-FOLD & CPCV (N=6, k=2 -> 15 splits, 5 paths)
# ==============================================================================

class PurgedKFold:
    def __init__(self, n_splits: int = 5, embargo_bdays: int = EMBARGO_BDAYS) -> None:
        self.n_splits = int(n_splits)
        self.embargo_bdays = int(embargo_bdays)

    def split(self, t0: pd.Series, t1: pd.Series) -> list[tuple[np.ndarray, np.ndarray]]:
        t0_s = pd.to_datetime(t0).reset_index(drop=True)
        t1_s = pd.to_datetime(t1).reset_index(drop=True)
        n = len(t0_s)
        idx_all = np.arange(n)
        folds = np.array_split(idx_all, self.n_splits)
        emb = pd.offsets.BDay(self.embargo_bdays)
        splits: list[tuple[np.ndarray, np.ndarray]] = []
        for te in folds:
            if len(te) == 0:
                continue
            ov = (t0_s <= t1_s.iloc[te].max() + emb) & (t1_s >= t0_s.iloc[te].min() - emb)
            tr = idx_all[~ov.to_numpy()]
            if len(tr) >= 15:
                splits.append((tr, te))
        return splits


def build_cpcv_splits(t0: pd.Series, t1: pd.Series, n_groups: int = 6, k_test: int = 2, embargo_bdays: int = EMBARGO_BDAYS) -> list[dict[str, Any]]:
    t0_s = pd.to_datetime(t0).reset_index(drop=True)
    t1_s = pd.to_datetime(t1).reset_index(drop=True)
    n = len(t0_s)
    idx_all = np.arange(n)
    groups = np.array_split(idx_all, n_groups)
    emb = pd.offsets.BDay(embargo_bdays)
    bounds = [(t0_s.iloc[g].min(), t1_s.iloc[g].max()) for g in groups]
    splits: list[dict[str, Any]] = []
    for combo in itertools.combinations(range(n_groups), k_test):
        te = np.sort(np.concatenate([groups[g] for g in combo]))
        keep = np.ones(n, dtype=bool)
        for g in combo:
            lo, hi = bounds[g]
            keep &= ~((t0_s <= hi + emb) & (t1_s >= lo - emb)).to_numpy()
        splits.append({"combo": combo, "train_idx": idx_all[keep], "test_idx": te})
    return splits


# ==============================================================================
# 3. FOLD-LOCAL ASSET-SPECIFIC CAUSAL HMM + FFD ASSEMBLER
# ==============================================================================

def _build_fold_local_dynamic_df(
    ev_tr: pd.DataFrame,
    ev_te: pd.DataFrame | None,
    contexts: dict[str, dict[str, Any]],
    need_ffd: bool = True,
    need_hmm: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Fit HMM & FFD d* strictly on purged training bars per asset, then map causally to train/test events."""
    emb = np.timedelta64(EMBARGO_BDAYS, "D")
    tr_dyn = pd.DataFrame(np.nan, index=ev_tr.index, columns=FOLD_LOCAL_COLS, dtype=np.float64)
    te_dyn = pd.DataFrame(np.nan, index=ev_te.index, columns=FOLD_LOCAL_COLS, dtype=np.float64) if ev_te is not None else None
    if not need_ffd and not need_hmm:
        return tr_dyn, te_dyn

    assets = sorted(set(ev_tr["canonical"].unique()) | (set(ev_te["canonical"].unique()) if ev_te is not None and len(ev_te) else set()))
    for can in assets:
        ctx = contexts[can]
        bt = pd.to_datetime(ctx["bar_times"]).to_numpy()
        lc = ctx["log_close"]
        obs = ctx["hmm_obs"]
        m_tr = ev_tr["canonical"] == can
        m_te = (ev_te["canonical"] == can) if ev_te is not None else None

        if ev_te is not None and len(ev_te) > 0:
            t0_min = pd.Timestamp(ev_te["t0"].min()).to_datetime64() - np.timedelta64(7, "D")
            t1_max = pd.Timestamp(ev_te["t1"].max()).to_datetime64() + emb
            pre_mask = bt < t0_min
            fit_mask = pre_mask if int(pre_mask.sum()) >= 200 else ((bt < t0_min) | (bt > t1_max))
        else:
            fit_mask = bt <= pd.Timestamp(ev_tr["t1"].max()).to_datetime64()
        if int(fit_mask.sum()) < 80:
            fit_mask = np.ones(len(bt), dtype=bool)
            fit_mask[int(0.8 * len(bt)) :] = False

        idx_tr = ev_tr.loc[m_tr, "sig_bar_idx"].to_numpy(dtype=int) if bool(m_tr.any()) else None
        idx_te = ev_te.loc[m_te, "sig_bar_idx"].to_numpy(dtype=int) if (te_dyn is not None and m_te is not None and bool(m_te.any())) else None

        if need_ffd:
            d_star = calibrate_ffd_train_only(lc, fit_mask)
            ffd_arr = apply_ffd(lc, d_star).to_numpy(dtype=np.float64)
            if idx_tr is not None:
                tr_dyn.loc[m_tr, "ffd_close"] = ffd_arr[idx_tr]
            if te_dyn is not None and idx_te is not None:
                te_dyn.loc[m_te, "ffd_close"] = ffd_arr[idx_te]

        if need_hmm:
            params = fit_causal_gaussian_hmm(obs[fit_mask], n_states=3, n_iter=12)
            probs = hmm_forward_filter(obs, params)
            if idx_tr is not None:
                tr_dyn.loc[m_tr, "hmm_p_calm"] = probs[idx_tr, 0]
                tr_dyn.loc[m_tr, "hmm_p_trend"] = probs[idx_tr, 1]
                tr_dyn.loc[m_tr, "hmm_p_crisis"] = probs[idx_tr, 2]
            if te_dyn is not None and idx_te is not None:
                te_dyn.loc[m_te, "hmm_p_calm"] = probs[idx_te, 0]
                te_dyn.loc[m_te, "hmm_p_trend"] = probs[idx_te, 1]
                te_dyn.loc[m_te, "hmm_p_crisis"] = probs[idx_te, 2]
    return tr_dyn, te_dyn


# ==============================================================================
# 4. MLAM VI + ONC SILHOUETTE CLUSTERING + CLUSTERED MDA (CFI) TOP-8 PRUNING
# ==============================================================================

def _entropy_1d(bins: np.ndarray) -> float:
    _, c = np.unique(bins, return_counts=True)
    p = c.astype(np.float64) / max(float(c.sum()), 1.0)
    return float(-np.sum(p * np.log(np.maximum(p, 1e-12))))


def compute_vi_distance_matrix(X_mat: np.ndarray, n_bins: int = 8) -> np.ndarray:
    n_rows, n_cols = X_mat.shape
    b_cols: list[np.ndarray] = []
    ent: list[float] = []
    for j in range(n_cols):
        col = X_mat[:, j]
        if float(np.std(col)) <= 1e-12:
            b = np.zeros(n_rows, dtype=np.int32)
        else:
            edges = np.unique(np.quantile(col, np.linspace(0.0, 1.0, n_bins + 1)))
            b = (col > float(np.median(col))).astype(np.int32) if len(edges) <= 2 else np.digitize(col, edges[1:-1], right=False).astype(np.int32)
        b_cols.append(b)
        ent.append(_entropy_1d(b))
    dist = np.zeros((n_cols, n_cols), dtype=np.float64)
    for i in range(n_cols):
        for j in range(i + 1, n_cols):
            mi = float(mutual_info_score(b_cols[i], b_cols[j]))
            hx, hy = ent[i], ent[j]
            hxy = hx + hy - mi
            vi_n = float(np.clip((hx + hy - 2.0 * mi) / max(hxy, 1e-12), 0.0, 1.0)) if hxy > 1e-12 else 0.0
            dist[i, j] = vi_n
            dist[j, i] = vi_n
    return dist


def select_features_vi_onc_cfi(
    ev_pre: pd.DataFrame,
    contexts: dict[str, dict[str, Any]],
    top_k: int = 8,
) -> tuple[list[str], list[dict[str, Any]]]:
    y = ev_pre["y_meta"].to_numpy(dtype=int)
    u, avg_u = compute_average_uniqueness(ev_pre["t0"], ev_pre["t1"])
    w = compute_time_decay_weights(u, c=0.50)

    tr_dyn, _ = _build_fold_local_dynamic_df(ev_pre, None, contexts)
    X_pre = pd.concat([ev_pre[BASE_FEATURE_COLS].reset_index(drop=True), tr_dyn.reset_index(drop=True)], axis=1)
    # Drop all-NaN columns inside pre22 (e.g., vix1d_vix_ratio before May 2022)
    usable_cols = [c for c in ALL_CANDIDATE_COLS if int(X_pre[c].notna().sum()) >= max(15, int(0.15 * len(X_pre)))]
    if len(usable_cols) < top_k:
        usable_cols = [c for c in ALL_CANDIDATE_COLS if int(X_pre[c].notna().sum()) >= 5]

    imp_local = SimpleImputer(strategy="median", keep_empty_features=True)
    X_imp = imp_local.fit_transform(X_pre[usable_cols])
    dist = compute_vi_distance_matrix(X_imp, n_bins=8)

    best_q = -np.inf
    best_labels = np.zeros(len(usable_cols), dtype=int)
    max_k = min(10, max(5, len(usable_cols) // 3))
    for k in range(4, max_k + 1):
        km = KMeans(n_clusters=k, n_init=8, random_state=RANDOM_SEED)
        labels = km.fit_predict(dist)
        if len(np.unique(labels)) < 2:
            continue
        sil = silhouette_samples(dist, labels)
        q = float(np.mean(sil) / (np.std(sil) + 1e-6))
        if q > best_q:
            best_q, best_labels = q, labels
    clusters: dict[int, list[str]] = {}
    for col, cid in zip(usable_cols, best_labels):
        clusters.setdefault(int(cid), []).append(col)

    pkf = PurgedKFold(n_splits=5, embargo_bdays=EMBARGO_BDAYS)
    splits = pkf.split(ev_pre["t0"], ev_pre["t1"])
    rng = np.random.default_rng(RANDOM_SEED)
    max_samp = float(np.clip(avg_u, 0.25, 0.999))
    cfi_scores: dict[int, list[float]] = {cid: [] for cid in clusters}

    for tr_i, va_i in splits:
        if len(np.unique(y[tr_i])) < 2 or len(np.unique(y[va_i])) < 2:
            continue
        ev_tr_s = ev_pre.iloc[tr_i].reset_index(drop=True)
        ev_va_s = ev_pre.iloc[va_i].reset_index(drop=True)
        d_tr, d_va = _build_fold_local_dynamic_df(ev_tr_s, ev_va_s, contexts)
        X_tr_r = pd.concat([ev_tr_s[BASE_FEATURE_COLS], d_tr], axis=1)[usable_cols]
        X_va_r = pd.concat([ev_va_s[BASE_FEATURE_COLS], d_va], axis=1)[usable_cols]
        imp_f = SimpleImputer(strategy="median", keep_empty_features=True)
        scl_f = StandardScaler()
        X_tr = scl_f.fit_transform(imp_f.fit_transform(X_tr_r))
        X_va = scl_f.transform(imp_f.transform(X_va_r))

        rf = RandomForestClassifier(
            n_estimators=120, max_depth=3, min_weight_fraction_leaf=0.05,
            max_features="sqrt", max_samples=max_samp, class_weight=None, n_jobs=1, random_state=RANDOM_SEED,
        )
        rf.fit(X_tr, y[tr_i], sample_weight=w[tr_i])
        pb = np.clip(rf.predict_proba(X_va)[:, 1], 1e-6, 1.0 - 1e-6)
        ll_base = float(log_loss(y[va_i], pb, sample_weight=w[va_i], labels=[0, 1]))
        for cid, c_cols in clusters.items():
            ci = [usable_cols.index(c) for c in c_cols]
            Xp = X_va.copy()
            perm = rng.permutation(len(va_i))
            Xp[:, ci] = Xp[perm][:, ci]
            pp = np.clip(rf.predict_proba(Xp)[:, 1], 1e-6, 1.0 - 1e-6)
            cfi_scores[cid].append(float(log_loss(y[va_i], pp, sample_weight=w[va_i], labels=[0, 1])) - ll_base)

    X_rank = pd.DataFrame(X_imp, columns=usable_cols)
    diag: list[dict[str, Any]] = []
    for cid, c_cols in clusters.items():
        mean_imp = float(np.mean(cfi_scores[cid])) if cfi_scores[cid] else 0.0
        corrs = [
            (abs(float(np.corrcoef(X_rank[c].to_numpy(), y)[0, 1])) if np.std(X_rank[c].to_numpy()) > 1e-12 else 0.0, c)
            for c in c_cols
        ]
        corrs.sort(key=lambda x: x[0], reverse=True)
        diag.append({
            "cluster_id": int(cid),
            "mean_cfi": round(mean_imp, 6),
            "features": sorted(c_cols),
            "ranked_features": [c for _, c in corrs],
        })
    diag.sort(key=lambda d: d["mean_cfi"], reverse=True)

    selected: list[str] = []
    for d in diag:
        if len(selected) >= top_k:
            break
        if d["ranked_features"]:
            selected.append(d["ranked_features"][0])
    if len(selected) < top_k:
        for d in diag:
            for feat in d["ranked_features"][1:]:
                if feat not in selected:
                    selected.append(feat)
                    if len(selected) >= top_k:
                        break
            if len(selected) >= top_k:
                break
    return selected[:top_k], diag


# ==============================================================================
# 5. 3-WAY MODEL SHOOTOUT, PLATT vs ISOTONIC & SPLIT CONFORMAL
# ==============================================================================

def _build_model(model_name: str, avg_u: float) -> Any:
    max_samp = float(np.clip(avg_u, 0.25, 0.999))
    if model_name == "M1_BAGGED_RF":
        return RandomForestClassifier(
            n_estimators=200, max_depth=3, min_weight_fraction_leaf=0.05,
            max_features="sqrt", max_samples=max_samp, class_weight=None, n_jobs=1, random_state=RANDOM_SEED,
        )
    if model_name == "M2_BAGGED_ELASTICNET":
        lr = LogisticRegression(
            penalty="elasticnet", solver="saga", l1_ratio=0.5, C=0.25,
            tol=1e-3, max_iter=2000, random_state=RANDOM_SEED,
        )
        return BaggingClassifier(estimator=lr, n_estimators=20, max_samples=max_samp, n_jobs=1, random_state=RANDOM_SEED)
    if model_name == "M3_SHALLOW_XGB_NO_CW":
        return XGBClassifier(
            n_estimators=120, max_depth=2, learning_rate=0.03,
            subsample=0.7, colsample_bytree=0.7, min_child_weight=30,
            reg_lambda=5.0, scale_pos_weight=1.0, eval_metric="logloss",
            n_jobs=1, random_state=RANDOM_SEED,
        )
    raise ValueError(f"Unknown model: {model_name}")


def fit_predict_fold_full(
    model_name: str,
    ev_tr: pd.DataFrame,
    ev_te: pd.DataFrame,
    selected_cols: list[str],
    contexts: dict[str, dict[str, Any]],
    precomputed_dyn: tuple[pd.DataFrame, pd.DataFrame | None] | None = None,
    inner_n_splits: int = 4,
) -> dict[str, np.ndarray | float | str]:
    n_te = len(ev_te)
    y_tr = ev_tr["y_meta"].to_numpy(dtype=int)
    u_tr, avg_u = compute_average_uniqueness(ev_tr["t0"], ev_tr["t1"])
    w_tr = compute_time_decay_weights(u_tr, c=0.50)
    p_be = compute_causal_p_be(ev_tr["net_r_1x"].to_numpy(dtype=np.float64))
    base_rate = float(np.average(y_tr, weights=w_tr)) if len(y_tr) > 0 else 0.50

    if len(ev_tr) < 25 or len(np.unique(y_tr)) < 2:
        p_c = np.full(n_te, base_rate, dtype=np.float64)
        sz_c = map_prob_to_bet_size(p_c, p_be, 0.05)
        return {
            "p_platt": p_c, "p_iso": p_c, "p_best": p_c,
            "sz_base": sz_c, "sz_conf_throttle": sz_c, "sz_conf_skip": sz_c,
            "in_0": np.ones(n_te, dtype=bool), "in_1": np.ones(n_te, dtype=bool),
            "p_be": p_be, "base_rate": base_rate, "best_cal": "PLATT",
            "is_oof_sharpe": 0.0,
        }

    if precomputed_dyn is not None:
        tr_dyn, te_dyn = precomputed_dyn
    else:
        need_ffd = "ffd_close" in selected_cols
        need_hmm = any(c.startswith("hmm_") for c in selected_cols)
        tr_dyn, te_dyn = _build_fold_local_dynamic_df(
            ev_tr.reset_index(drop=True), ev_te.reset_index(drop=True), contexts,
            need_ffd=need_ffd, need_hmm=need_hmm,
        )
    X_tr_df = pd.concat([ev_tr[BASE_FEATURE_COLS].reset_index(drop=True), tr_dyn], axis=1)[selected_cols]
    X_te_df = pd.concat([ev_te[BASE_FEATURE_COLS].reset_index(drop=True), te_dyn], axis=1)[selected_cols]

    # Inner PurgedKFold OOF raw predictions strictly inside ev_tr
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

    # Fit final model on full ev_tr with fold-local imputer/scaler
    imp_f = SimpleImputer(strategy="median", keep_empty_features=True)
    scl_f = StandardScaler()
    X_tr_f = scl_f.fit_transform(imp_f.fit_transform(X_tr_df))
    X_te_f = scl_f.transform(imp_f.transform(X_te_df))
    model_f = _build_model(model_name, avg_u)
    model_f.fit(X_tr_f, y_tr, sample_weight=w_tr)
    p_te_raw = np.clip(model_f.predict_proba(X_te_f)[:, 1], 1e-4, 1.0 - 1e-4)

    valid = np.isfinite(oof_raw)
    if int(valid.sum()) >= 20 and len(np.unique(y_tr[valid])) == 2:
        y_v = y_tr[valid]
        w_v = w_tr[valid]
        p_v = oof_raw[valid]
        # Platt sigmoid
        platt = LogisticRegression(C=10.0, solver="lbfgs", random_state=RANDOM_SEED)
        platt.fit(logit(p_v).reshape(-1, 1), y_v, sample_weight=w_v)
        p_oof_platt = np.clip(platt.predict_proba(logit(p_v).reshape(-1, 1))[:, 1], 1e-4, 1.0 - 1e-4)
        p_te_platt = np.clip(platt.predict_proba(logit(p_te_raw).reshape(-1, 1))[:, 1], 1e-4, 1.0 - 1e-4)

        # Isotonic regression
        iso = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
        iso.fit(p_v, y_v, sample_weight=w_v)
        p_oof_iso = np.clip(iso.predict(p_v), 1e-4, 1.0 - 1e-4)
        p_te_iso = np.clip(iso.predict(p_te_raw), 1e-4, 1.0 - 1e-4)

        bs_platt = float(brier_score_loss(y_v, p_oof_platt, sample_weight=w_v))
        bs_iso = float(brier_score_loss(y_v, p_oof_iso, sample_weight=w_v))
        if bs_iso < bs_platt:
            best_cal, p_oof_best, p_te_best = "ISOTONIC", p_oof_iso, p_te_iso
        else:
            best_cal, p_oof_best, p_te_best = "PLATT", p_oof_platt, p_te_platt
        sigma_oof = float(np.std(p_oof_best))
        in_0, in_1, q_hat = compute_split_conformal_sets(p_oof_best, y_v, p_te_best, alpha=CONFORMAL_ALPHA)
        in1_oof = (1.0 - p_oof_best) <= q_hat
        in0_oof = p_oof_best <= q_hat
        emp_oof = (~in0_oof) & (~in1_oof)
        in0_oof[emp_oof] = True
        in1_oof[emp_oof] = True
        sz_oof = apply_conformal_sizing(
            map_prob_to_bet_size(p_oof_best, p_be=p_be, sigma_p=sigma_oof),
            in0_oof, in1_oof, uncertain_mult=0.50,
        )
        is_oof_sharpe = _daily_sr(
            ev_tr["t1"].iloc[valid],
            ev_tr["net_r_1x"].to_numpy(dtype=np.float64)[valid] * sz_oof,
            ev_tr["t0"].min(), ev_tr["t1"].max(),
        )
    else:
        best_cal = "PLATT"
        p_te_platt = p_te_iso = p_te_best = p_te_raw
        sigma_oof = float(np.nanstd(oof_raw[valid])) if np.any(valid) else 0.05
        in_0 = np.ones(n_te, dtype=bool)
        in_1 = np.ones(n_te, dtype=bool)
        is_oof_sharpe = 0.0

    sz_base = map_prob_to_bet_size(p_te_best, p_be=p_be, sigma_p=sigma_oof)
    sz_thr = apply_conformal_sizing(sz_base, in_0, in_1, uncertain_mult=0.50)
    sz_skp = apply_conformal_sizing(sz_base, in_0, in_1, uncertain_mult=0.00)
    return {
        "p_platt": p_te_platt,
        "p_iso": p_te_iso,
        "p_best": p_te_best,
        "sz_base": sz_base,
        "sz_conf_throttle": sz_thr,
        "sz_conf_skip": sz_skp,
        "in_0": in_0,
        "in_1": in_1,
        "p_be": p_be,
        "base_rate": base_rate,
        "best_cal": best_cal,
        "is_oof_sharpe": float(is_oof_sharpe),
    }


# ==============================================================================
# 6. METRICS: ECE, BSS, LOG-LOSS, CSCV PBO & DSR
# ==============================================================================

def _pf(r: np.ndarray) -> float:
    gp = float(np.sum(r[r > 0.0]))
    gl = float(-np.sum(r[r < 0.0]))
    return round(gp / gl, 3) if gl > 1e-12 else (99.9 if gp > 0.0 else 0.0)


def _ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    p = np.clip(probs, 0.0, 1.0)
    y = np.asarray(y_true, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(y), 1)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        if np.any(m):
            ece += (float(np.sum(m)) / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return round(float(ece * 100.0), 2)


def _daily_sr(t1: pd.Series, r_vals: np.ndarray, s_ts: pd.Timestamp, e_ts: pd.Timestamp) -> float:
    if len(r_vals) < 2:
        return 0.0
    bcal = pd.date_range(s_ts.normalize(), e_ts.normalize(), freq="B")
    daily = pd.Series(r_vals, index=pd.to_datetime(t1).dt.normalize()).groupby(level=0).sum().reindex(bcal, fill_value=0.0)
    sd = float(daily.std(ddof=1))
    return float((daily.mean() / sd) * math.sqrt(252.0)) if sd > 1e-12 else 0.0


def _max_dd(r_vals: np.ndarray) -> float:
    if len(r_vals) == 0:
        return 0.0
    eq = np.cumsum(r_vals)
    pk = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    return float(np.max(pk - eq))


def _compute_dsr(daily_rets: np.ndarray, sr_trials: list[float], n_trials: int) -> float:
    t_len = len(daily_rets)
    if t_len < 30:
        return 0.0
    sd = float(np.std(daily_rets, ddof=1))
    if sd <= 1e-12:
        return 0.0
    sr_obs = float(np.mean(daily_rets) / sd)
    v_trials = max(float(np.var(sr_trials, ddof=1)) if len(sr_trials) > 1 else 0.0025, 1e-6)
    euler_g = 0.5772156649015329
    n_t = max(int(n_trials), 2)
    sr_star = math.sqrt(v_trials) * ((1.0 - euler_g) * norm.ppf(1.0 - 1.0 / n_t) + euler_g * norm.ppf(1.0 - 1.0 / (n_t * math.e)))
    g3 = float(skew(daily_rets))
    g4 = float(kurtosis(daily_rets, fisher=False))
    denom_sq = max(1.0 - g3 * sr_obs + ((g4 - 1.0) / 4.0) * (sr_obs ** 2), 1e-8)
    z = (sr_obs - sr_star) * math.sqrt(t_len - 1) / math.sqrt(denom_sq)
    return round(float(norm.cdf(z)), 4)


def _compute_cscv_pbo(split_is: np.ndarray, split_oos: np.ndarray) -> float:
    n_sp, n_m = split_is.shape
    if n_sp == 0 or n_m < 2:
        return 0.5
    overfit = 0
    for s in range(n_sp):
        bm = int(np.argmax(split_is[s]))
        oos_r = split_oos[s]
        if (float(np.sum(oos_r <= oos_r[bm])) / float(n_m)) <= 0.5:
            overfit += 1
    return round(float(overfit) / float(n_sp), 4)


def eval_oos(df_ev: pd.DataFrame, sizes: np.ndarray, probs: np.ndarray | None, base_rates: np.ndarray | None, s_ts: pd.Timestamp, e_ts: pd.Timestamp) -> dict[str, Any]:
    months = max((e_ts - s_ts).days / 30.4375, 1.0)
    years = max((e_ts - s_ts).days / 365.25, 0.25)
    active = sizes > 0.0
    n_act = int(np.sum(active))
    r1 = df_ev["net_r_1x"].to_numpy(dtype=np.float64) * sizes
    r2 = df_ev["net_r_2x"].to_numpy(dtype=np.float64) * sizes
    rs = df_ev["net_r_swap"].to_numpy(dtype=np.float64) * sizes
    sh = _daily_sr(df_ev["t1"], r1, s_ts, e_ts)
    mdd = _max_dd(r1)
    calmar = round((float(np.sum(r1)) / years) / max(mdd, 0.25), 3) if n_act > 0 else 0.0
    wr = round(100.0 * float(np.mean(r1[active] > 0.0)), 1) if n_act > 0 else 0.0

    ll = ll_r = bss = ece_pct = None
    if probs is not None and base_rates is not None and len(df_ev) > 0:
        yt = df_ev["y_meta"].to_numpy(dtype=int)
        pc = np.clip(probs, 1e-6, 1.0 - 1e-6)
        pr = np.clip(base_rates, 1e-6, 1.0 - 1e-6)
        ll = round(float(log_loss(yt, pc, labels=[0, 1])), 4)
        ll_r = round(float(log_loss(yt, pr, labels=[0, 1])), 4)
        bss = round(float(1.0 - brier_score_loss(yt, pc) / max(brier_score_loss(yt, pr), 1e-12)), 4)
        ece_pct = _ece(yt, pc, n_bins=10)

    return {
        "n_events": int(len(df_ev)),
        "n_active": n_act,
        "tr_mo": round(n_act / months, 2),
        "avg_sz": round(float(np.mean(sizes)), 3),
        "wr_pct": wr,
        "pf_1x": _pf(r1[active]),
        "pf_2x": _pf(r2[active]),
        "pf_swap": _pf(rs[active]),
        "total_r_1x": round(float(np.sum(r1)), 2),
        "total_r_swap": round(float(np.sum(rs)), 2),
        "sharpe_1x": round(sh, 3),
        "max_dd_r": round(mdd, 2),
        "calmar_1x": calmar,
        "log_loss": ll,
        "base_ll": ll_r,
        "bss": bss,
        "ece_pct": ece_pct,
    }


def run_track(track: dict[str, Any], total_trials_for_dsr: int = 9) -> tuple[dict[str, Any], pd.DataFrame]:
    tid = track["track_id"]
    print(f"=== [{tid}] {track['label']} ===", flush=True)
    ev_df, contexts = build_track_panel(track)
    forbidden = get_forbidden_raw_level_names()
    bad = forbidden.intersection(set(ALL_CANDIDATE_COLS))
    if bad:
        raise RuntimeError(f"FORBIDDEN RAW LEVELS in {tid}: {bad}")

    pre22 = ev_df[pd.to_datetime(ev_df["t0"]) < pd.Timestamp("2022-01-01")].copy().reset_index(drop=True)
    _, avg_u_pre = compute_average_uniqueness(pre22["t0"], pre22["t1"])
    selected_cols, cfi_diag = select_features_vi_onc_cfi(pre22, contexts, top_k=8)
    cat_counts: dict[str, int] = {}
    for c in selected_cols:
        cat = feature_category(c)
        cat_counts[cat] = cat_counts.get(cat, 0) + 1
    print(f"  N_total={len(ev_df)} pre22={len(pre22)} avgU={avg_u_pre:.3f} | Top-8={selected_cols} | Cats={cat_counts}", flush=True)

    need_ffd = "ffd_close" in selected_cols
    need_hmm = any(c.startswith("hmm_") for c in selected_cols)

    # Rolling 6-Month Walk-Forward OOS (2022-H1 .. 2024-H2)
    emb = pd.offsets.BDay(EMBARGO_BDAYS)
    models = ("M1_BAGGED_RF", "M2_BAGGED_ELASTICNET", "M3_SHALLOW_XGB_NO_CW")
    wf_parts: list[pd.DataFrame] = []
    for bs, be in ROLLING_6M_BLOCKS:
        b_s, b_e = pd.Timestamp(bs), pd.Timestamp(be)
        ev_te = ev_df[(ev_df["t0"] >= b_s) & (ev_df["t0"] <= b_e)].copy().reset_index(drop=True)
        if len(ev_te) == 0:
            continue
        ev_tr = ev_df[ev_df["t1"] < (b_s - emb)].copy().reset_index(drop=True)
        fold_dyn = _build_fold_local_dynamic_df(ev_tr, ev_te, contexts, need_ffd=need_ffd, need_hmm=need_hmm)
        for mk in models:
            short = mk.split("_")[0].lower()  # m1, m2, m3
            out = fit_predict_fold_full(mk, ev_tr, ev_te, selected_cols, contexts, precomputed_dyn=fold_dyn)
            ev_te[f"p_platt_{short}"] = out["p_platt"]
            ev_te[f"p_iso_{short}"] = out["p_iso"]
            ev_te[f"p_best_{short}"] = out["p_best"]
            ev_te[f"sz_base_{short}"] = out["sz_base"]
            ev_te[f"sz_cthr_{short}"] = out["sz_conf_throttle"]
            ev_te[f"sz_cskp_{short}"] = out["sz_conf_skip"]
            ev_te[f"in0_{short}"] = np.asarray(out["in_0"], dtype=np.int8)
            ev_te[f"in1_{short}"] = np.asarray(out["in_1"], dtype=np.int8)
            if short == "m1":
                ev_te["base_rate"] = float(out["base_rate"])
                ev_te["p_be"] = float(out["p_be"])
        wf_parts.append(ev_te)

    oos_df = pd.concat(wf_parts, ignore_index=True)
    oos_s, oos_e = pd.Timestamp("2022-01-01"), pd.Timestamp("2024-12-31")
    wf_metrics: dict[str, Any] = {
        "RAW": eval_oos(oos_df, np.ones(len(oos_df)), None, None, oos_s, oos_e),
    }
    cal_compare: dict[str, Any] = {}
    conformal_compare: dict[str, Any] = {}
    for mk in models:
        sh = mk.split("_")[0].lower()
        br = oos_df["base_rate"].to_numpy()
        wf_metrics[mk] = eval_oos(oos_df, oos_df[f"sz_base_{sh}"].to_numpy(), oos_df[f"p_best_{sh}"].to_numpy(), br, oos_s, oos_e)
        # Platt vs Isotonic shootout
        cal_compare[mk] = {
            "PLATT": {
                k: eval_oos(oos_df, oos_df[f"sz_base_{sh}"].to_numpy(), oos_df[f"p_platt_{sh}"].to_numpy(), br, oos_s, oos_e)[k]
                for k in ("log_loss", "bss", "ece_pct")
            },
            "ISOTONIC": {
                k: eval_oos(oos_df, oos_df[f"sz_base_{sh}"].to_numpy(), oos_df[f"p_iso_{sh}"].to_numpy(), br, oos_s, oos_e)[k]
                for k in ("log_loss", "bss", "ece_pct")
            },
        }
        # Split Conformal lift shootout
        in0 = oos_df[f"in0_{sh}"].to_numpy(dtype=bool)
        in1 = oos_df[f"in1_{sh}"].to_numpy(dtype=bool)
        yt = oos_df["y_meta"].to_numpy(dtype=int)
        emp_cov = float(np.mean(((yt == 1) & in1) | ((yt == 0) & in0)))
        conformal_compare[mk] = {
            "empirical_coverage": round(emp_cov, 4),
            "pct_conf_pos": round(100.0 * float(np.mean(in1 & (~in0))), 1),
            "pct_uncertain": round(100.0 * float(np.mean(in0 & in1)), 1),
            "pct_conf_neg": round(100.0 * float(np.mean(in0 & (~in1))), 1),
            "no_conformal": eval_oos(oos_df, oos_df[f"sz_base_{sh}"].to_numpy(), None, None, oos_s, oos_e),
            "conformal_throttle_05": eval_oos(oos_df, oos_df[f"sz_cthr_{sh}"].to_numpy(), None, None, oos_s, oos_e),
            "conformal_skip_00": eval_oos(oos_df, oos_df[f"sz_cskp_{sh}"].to_numpy(), None, None, oos_s, oos_e),
        }

    # Purged CPCV (N=6, k=2 -> 15 splits) across full 2020-2024
    cpcv_splits = build_cpcv_splits(ev_df["t0"], ev_df["t1"], n_groups=6, k_test=2, embargo_bdays=EMBARGO_BDAYS)
    n_sp = len(cpcv_splits)
    is_sr = np.zeros((n_sp, 4), dtype=np.float64)
    oos_sr = np.zeros((n_sp, 4), dtype=np.float64)
    for sp_i, sp in enumerate(cpcv_splits):
        ev_tr_c = ev_df.iloc[sp["train_idx"]].copy().reset_index(drop=True)
        ev_te_c = ev_df.iloc[sp["test_idx"]].copy().reset_index(drop=True)
        r_tr = ev_tr_c["net_r_1x"].to_numpy(dtype=np.float64)
        r_te = ev_te_c["net_r_1x"].to_numpy(dtype=np.float64)
        raw_is = _daily_sr(ev_tr_c["t1"], r_tr, ev_tr_c["t0"].min(), ev_tr_c["t1"].max())
        o_s, o_e = ev_te_c["t0"].min(), ev_te_c["t1"].max()
        s_raw = _daily_sr(ev_te_c["t1"], r_te, o_s, o_e)
        row_is = [raw_is]
        row_oos = [s_raw]
        fold_dyn_c = _build_fold_local_dynamic_df(ev_tr_c, ev_te_c, contexts, need_ffd=need_ffd, need_hmm=need_hmm)
        for mk in models:
            out_c = fit_predict_fold_full(
                mk, ev_tr_c, ev_te_c, selected_cols, contexts,
                precomputed_dyn=fold_dyn_c, inner_n_splits=3,
            )
            row_is.append(float(out_c["is_oof_sharpe"]))
            row_oos.append(_daily_sr(ev_te_c["t1"], r_te * np.asarray(out_c["sz_conf_throttle"]), o_s, o_e))
        is_sr[sp_i] = row_is
        oos_sr[sp_i] = row_oos

    pbo = _compute_cscv_pbo(is_sr, oos_sr)

    # DSR with explicit V[{SR_n}] across 9 total trials
    bcal_oos = pd.date_range(oos_s, oos_e, freq="B")
    def _dvec(sz_a: np.ndarray) -> np.ndarray:
        v = oos_df["net_r_1x"].to_numpy(dtype=np.float64) * sz_a
        return pd.Series(v, index=pd.to_datetime(oos_df["t1"]).dt.normalize()).groupby(level=0).sum().reindex(bcal_oos, fill_value=0.0).to_numpy()

    d_map = {
        "RAW": _dvec(np.ones(len(oos_df))),
        "M1_BAGGED_RF": _dvec(oos_df["sz_base_m1"].to_numpy()),
        "M2_BAGGED_ELASTICNET": _dvec(oos_df["sz_base_m2"].to_numpy()),
        "M3_SHALLOW_XGB_NO_CW": _dvec(oos_df["sz_base_m3"].to_numpy()),
    }
    sr_pool = [float(np.mean(dv) / np.std(dv, ddof=1)) if float(np.std(dv, ddof=1)) > 1e-12 else 0.0 for dv in d_map.values()]
    dsr_map = {k: _compute_dsr(dv, sr_pool, n_trials=total_trials_for_dsr) for k, dv in d_map.items()}

    # Per-asset breakdown (RAW vs M1 Conformal Throttle)
    per_asset: dict[str, Any] = {}
    for can in track["assets"]:
        sub = oos_df[oos_df["canonical"] == can]
        if len(sub) == 0:
            continue
        per_asset[can] = {
            "RAW": eval_oos(sub, np.ones(len(sub)), None, None, oos_s, oos_e),
            "M1_CONF_05": eval_oos(sub, sub["sz_cthr_m1"].to_numpy(), sub["p_best_m1"].to_numpy(), sub["base_rate"].to_numpy(), oos_s, oos_e),
            "M2_CONF_05": eval_oos(sub, sub["sz_cthr_m2"].to_numpy(), sub["p_best_m2"].to_numpy(), sub["base_rate"].to_numpy(), oos_s, oos_e),
        }

    # Strict Anti-Overfitting Gate
    raw_m = wf_metrics["RAW"]
    best_ml: tuple[float, str, str] | None = None
    for mk in models:
        m = wf_metrics[mk]
        mc = conformal_compare[mk]["conformal_throttle_05"]
        for mode_lbl, mm in (("NO_CONF", m), ("CONF_05", mc)):
            if (
                m["bss"] is not None
                and m["bss"] > 0.0
                and mm["pf_1x"] >= 1.15
                and mm["pf_2x"] >= 1.05
                and pbo < 0.25
                and (mm["calmar_1x"] > raw_m["calmar_1x"] or mm["sharpe_1x"] > raw_m["sharpe_1x"])
            ):
                sc = float(mm["calmar_1x"]) + 0.5 * float(mm["sharpe_1x"])
                if best_ml is None or sc > best_ml[0]:
                    best_ml = (sc, mk, mode_lbl)

    if best_ml is not None:
        verdict = f"PROMOTE_ML_TO_STAGE3 ({best_ml[1]} + {best_ml[2]})"
    elif raw_m["pf_1x"] >= 1.15 and raw_m["pf_2x"] >= 1.05 and pbo < 0.25:
        verdict = "PROMOTE_RAW_TO_STAGE3"
    else:
        verdict = "BENCHMARK_INFO" if track["virgin_group"] == "EXPOSED_BENCHMARK" else "HOLD_NO_PROMOTE"

    print(
        f"  -> RAW(PF={raw_m['pf_1x']}, Sh={raw_m['sharpe_1x']}, Cal={raw_m['calmar_1x']}) "
        f"| M1(BSS={wf_metrics['M1_BAGGED_RF']['bss']}, PF={wf_metrics['M1_BAGGED_RF']['pf_1x']}, Sh={wf_metrics['M1_BAGGED_RF']['sharpe_1x']}) "
        f"| M2(BSS={wf_metrics['M2_BAGGED_ELASTICNET']['bss']}, PF={wf_metrics['M2_BAGGED_ELASTICNET']['pf_1x']}) "
        f"| M3(BSS={wf_metrics['M3_SHALLOW_XGB_NO_CW']['bss']}, PF={wf_metrics['M3_SHALLOW_XGB_NO_CW']['pf_1x']}) "
        f"| PBO={pbo} | {verdict}",
        flush=True,
    )

    res = {
        **track,
        "n_events_total": int(len(ev_df)),
        "n_pre22": int(len(pre22)),
        "n_oos_22_24": int(len(oos_df)),
        "avg_u_pre22": round(avg_u_pre, 4),
        "selected_features": selected_cols,
        "selected_category_counts": cat_counts,
        "cfi_clusters": cfi_diag,
        "wf_oos": wf_metrics,
        "calibration_shootout": cal_compare,
        "conformal_lift": conformal_compare,
        "cpcv_n6_k2": {
            "n_splits": n_sp,
            "cscv_pbo": pbo,
            "mean_oos_split_sharpe": {
                "RAW": round(float(np.mean(oos_sr[:, 0])), 3),
                "M1": round(float(np.mean(oos_sr[:, 1])), 3),
                "M2": round(float(np.mean(oos_sr[:, 2])), 3),
                "M3": round(float(np.mean(oos_sr[:, 3])), 3),
            },
        },
        "dsr_9_trials": dsr_map,
        "per_asset_oos": per_asset,
        "verdict": verdict,
    }
    record_trial(
        trial_id=track["trial_id"],
        stage="v18_stage2_meta_conformal_cpcv",
        hypothesis=track["label"],
        n_sub_legs=len(track["assets"]),
        metrics={"raw": raw_m, "m1": wf_metrics["M1_BAGGED_RF"], "pbo": pbo, "verdict": verdict},
    )
    return res, oos_df


def _write_markdown_report(rep: dict[str, Any]) -> None:
    lines: list[str] = [
        "# Aurion v18 AltData + SMC/ICT AI — Stage 2 Meta-Labeling, Conformal Prediction & Purged CPCV Report",
        "",
        f"- **Generated (UTC):** `{rep['generated_utc']}`",
        "- **Chronological Scope:** Strictly `vault_dev/` (`2020–2024`, `< 2025-01-01`). **ALL `6` `STRICTLY_VIRGIN` assets (`UK100, EU50, AUDNZD, EURCHF, NZDCAD, CADCHF`) remain 100% SEALED in `Zone 3 (2025–2026)`.**",
        "- **Protocol:** Rolling **6-Month Expanding Refits** (`2022-H1 .. 2024-H2`, purge `[t0, t1]` + `5` BDay embargo, fold-local `SimpleImputer + StandardScaler + Causal HMM + FFD d* + OOF Platt/Isotonic + Split Conformal 90%`).",
        f"- **Governance:** Zero `.bfill()`, zero `class_weight='balanced'`, zero raw non-stationary levels (`META_FEATURE_FORBIDDEN_RAW_LEVEL`).",
        f"- **Trial Ledger:** **`{rep['trial_ledger']['trials_used']} / {rep['trial_ledger']['max_trial_budget']}`** | **Peak RAM:** **`{rep['peak_ram_mb']} MB`** (`< 1,024 MB`)",
        "",
        "---",
        "",
        "## 1. Track-Level Model Shootout (`RAW` vs `M1 Bagged RF` vs `M2 Bagged ElasticNet` vs `M3 Shallow XGB No-CW`)",
        "",
        "| Track (`Group`) | Model | `N` (`Tr/Mo`) | PF `1x / 2x / Swap` | Total R (`1x / Swap`) | Sharpe | MaxDD R | Calmar | LL / Base | `BSS` | `ECE %` | `PBO` | `DSR (9)` |",
        "| :--- | :--- | ---: | :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |",
    ]
    for r in rep["tracks"]:
        pbo = r["cpcv_n6_k2"]["cscv_pbo"]
        grp = "VIRGIN" if r["virgin_group"] == "STRICTLY_VIRGIN" else "BENCH"
        for mk in ("RAW", "M1_BAGGED_RF", "M2_BAGGED_ELASTICNET", "M3_SHALLOW_XGB_NO_CW"):
            m = r["wf_oos"][mk]
            ll_s = f"{m['log_loss']:.4f}/{m['base_ll']:.4f}" if m["log_loss"] is not None else "-"
            bss_s = f"{m['bss']:+.4f}" if m["bss"] is not None else "-"
            ece_s = f"{m['ece_pct']:.2f}%" if m["ece_pct"] is not None else "-"
            lines.append(
                f"| `{r['track_id']}` (`{grp}`) | `{mk}` | {m['n_active']} (`{m['tr_mo']}`) | "
                f"`{m['pf_1x']:.3f}/{m['pf_2x']:.3f}/{m['pf_swap']:.3f}` | `{m['total_r_1x']:+.1f}/{m['total_r_swap']:+.1f}` | "
                f"**{m['sharpe_1x']:+.3f}** | {m['max_dd_r']:.2f} | **{m['calmar_1x']:+.3f}** | {ll_s} | `{bss_s}` | {ece_s} | `{pbo:.3f}` | `{r['dsr_9_trials'][mk]:.3f}` |"
            )
    lines.append("")

    # Section 2: Platt vs Isotonic Shootout
    lines.extend([
        "## 2. Calibration Shootout (`OOF Platt Sigmoid` vs `OOF Isotonic Regression`)",
        "",
        "| Track | Model | `PLATT` (`LL / BSS / ECE%`) | `ISOTONIC` (`LL / BSS / ECE%`) |",
        "| :--- | :--- | :--- | :--- |",
    ])
    for r in rep["tracks"]:
        for mk, cc in r["calibration_shootout"].items():
            pl, iso = cc["PLATT"], cc["ISOTONIC"]
            lines.append(
                f"| `{r['track_id']}` | `{mk}` | `{pl['log_loss']:.4f} / {pl['bss']:+.4f} / {pl['ece_pct']:.2f}%` | `{iso['log_loss']:.4f} / {iso['bss']:+.4f} / {iso['ece_pct']:.2f}%` |"
            )
    lines.append("")

    # Section 3: Split Conformal Prediction Lift (90% Nominal)
    lines.extend([
        "## 3. Beyond-SOTA `Split Conformal Prediction` (90% Nominal Coverage) Lift",
        "",
        "| Track | Model | Emp. Cov | `{1}` / `{0,1}` / `{0}` % | `No-Conf` (`PF / Sh / DD / Cal`) | `Conf 0.5x Throttle` (`PF / Sh / DD / Cal`) | `Conf 0.0x Skip` (`PF / Sh / DD / Cal`) |",
        "| :--- | :--- | ---: | :--- | :--- | :--- | :--- |",
    ])
    for r in rep["tracks"]:
        for mk, cf in r["conformal_lift"].items():
            nc, ct, cs = cf["no_conformal"], cf["conformal_throttle_05"], cf["conformal_skip_00"]
            lines.append(
                f"| `{r['track_id']}` | `{mk}` | `{100*cf['empirical_coverage']:.1f}%` | "
                f"`{cf['pct_conf_pos']:.0f}% / {cf['pct_uncertain']:.0f}% / {cf['pct_conf_neg']:.0f}%` | "
                f"`{nc['pf_1x']:.2f}/{nc['sharpe_1x']:+.2f}/{nc['max_dd_r']:.1f}/{nc['calmar_1x']:+.2f}` | "
                f"`{ct['pf_1x']:.2f}/{ct['sharpe_1x']:+.2f}/{ct['max_dd_r']:.1f}/{ct['calmar_1x']:+.2f}` | "
                f"`{cs['pf_1x']:.2f}/{cs['sharpe_1x']:+.2f}/{cs['max_dd_r']:.1f}/{cs['calmar_1x']:+.2f}` |"
            )
    lines.append("")

    # Section 4: Surviving VI/ONC/CFI Features
    lines.extend([
        "## 4. Surviving Top-8 `VI / ONC / CFI` Features (Alt-Data & SMC Freshness Attribution)",
        "",
        "| Track | Category Mix | Surviving Top-8 Features | Verdict |",
        "| :--- | :--- | :--- | :--- |",
    ])
    for r in rep["tracks"]:
        cats = ", ".join(f"{k}:{v}" for k, v in sorted(r["selected_category_counts"].items()))
        lines.append(
            f"| `{r['track_id']}` | `{cats}` | `{', '.join(r['selected_features'])}` | **`{r['verdict']}`** |"
        )
    lines.append("")

    # Section 5: Per-Asset Breakdown
    lines.extend([
        "## 5. Per-Asset Breakdown Inside Pooled Tracks (`2022–2024` OOS)",
        "",
        "| Track | Asset | `RAW` (`N/PF/R/Sh`) | `M1 + Conf 0.5x` (`N/PF/R/Sh`) | `M2 + Conf 0.5x` (`N/PF/R/Sh`) |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ])
    for r in rep["tracks"]:
        if len(r["assets"]) > 1:
            for can, pa in r["per_asset_oos"].items():
                rw, m1, m2 = pa["RAW"], pa["M1_CONF_05"], pa["M2_CONF_05"]
                lines.append(
                    f"| `{r['track_id']}` | `{can}` | `{rw['n_active']}/{rw['pf_1x']:.2f}/{rw['total_r_1x']:+.1f}/{rw['sharpe_1x']:+.2f}` | "
                    f"`{m1['n_active']}/{m1['pf_1x']:.2f}/{m1['total_r_1x']:+.1f}/{m1['sharpe_1x']:+.2f}` | "
                    f"`{m2['n_active']}/{m2['pf_1x']:.2f}/{m2['total_r_1x']:+.1f}/{m2['sharpe_1x']:+.2f}` |"
                )
    lines.append("")
    lines.append("> **STOP GATE:** Stage 2 complete with zero `Zone 3` access on the `6 STRICTLY_VIRGIN` assets. Awaiting explicit approval before **v18 Stage 3 (`CVaR LP × CPPI_100` Portfolio + `SHA-256` Blind `Zone 3`)**.")
    (REPORTS_DIR / "V18_STAGE2_META_CONFORMAL_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ensure_v18_dirs()
    peak_ram = get_rss_mb()
    track_results: list[dict[str, Any]] = []
    oos_frames: list[pd.DataFrame] = []

    print("=== AURION v18 STAGE 2: ALTDATA + SMC + CONFORMAL + CPCV ===", flush=True)
    for trk in STAGE2_TRACKS:
        res, oos_df = run_track(trk, total_trials_for_dsr=9)
        track_results.append(res)
        oos_frames.append(oos_df)
        peak_ram = max(peak_ram, get_rss_mb())
        gc.collect()

    all_oos = pd.concat(oos_frames, ignore_index=True)
    assert_zone3_locked(all_oos, "s2_all_oos_streams")
    all_oos.to_parquet(REPORTS_DIR / "stage2_v18_oos_streams.parquet", index=False, compression="snappy")

    ledger = load_trial_ledger()
    rep = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "peak_ram_mb": round(float(peak_ram), 2),
        "trial_ledger": {"trials_used": ledger["trials_used"], "max_trial_budget": ledger["max_trial_budget"]},
        "tracks": track_results,
    }
    (REPORTS_DIR / "stage2_v18_meta_conformal.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    _write_markdown_report(rep)
    print(f"=== STAGE 2 DONE | trials={ledger['trials_used']}/{ledger['max_trial_budget']} | peak_ram={peak_ram:.2f} MB ===", flush=True)


if __name__ == "__main__":
    main()
