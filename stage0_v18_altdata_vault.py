"""
Aurion v18 AltData + SMC/ICT AI Lab — Module A: Keyless Institutional Alternative Data Vault.

Sources (100% Free & Keyless, 2015/2016 - 2026):
1. CBOE Implied Volatility Term Structure & Tail Skew (direct CDN CSVs; yfinance fallback):
   VIX1D, VIX9D, VIX, VIX3M, VIX6M, VVIX, SKEW, VXN, GVZ (+1 BDay lag)
2. US Federal Reserve Net Liquidity (FRED H.4.1 weekly + daily ON RRP):
   WALCL (Mil->Bn), WTREGEN (Mil->Bn), WRESBAL (Mil->Bn) (+2 BDay Fri lag), RRPONTSYD (Bn, +1 BDay lag)
   fed_net_liquidity_bn = walcl_bn - wtregen_bn - rrp_bn
3. NY Fed Markets JSON API (Funding Stress):
   SOFR (2018+), EFFR (2016+), SRF accepted repo ops (2021+, optional graceful) (+1 BDay lag)
4. FRED Long-History Corporate Credit Spreads:
   BAA10Y, AAA10Y (+1 BDay lag)
5. Read-only copy of verified v15 Macro Vault (DFII10, DGS2, DGS10, T10Y2Y, DTWEXBGS, BIS, CFTC).

Strict Anti-Leakage Governance:
- Zero .bfill() / method="bfill" anywhere.
- Strict publication lags: available_date > obs_date on 100% of rows.
- Hard chronological split: < 2025-01-01 -> vault_dev/altdata/, >= 2025-01-01 -> vault_zone3_locked/altdata/.
- Explicit unit-scaling assertions on fed_net_liquidity_bn (no silent Mil-vs-Bn bug).
- Every raw level marked META_FEATURE_FORBIDDEN_RAW_LEVEL inside altdata_schema_governance.json.
"""

from __future__ import annotations

import gc
import importlib.util
import io
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from v18_config import (
    ALTDATA_END_DATE,
    ALTDATA_START_DATE,
    REPORTS_DIR,
    V15_VAULT_DEV,
    VAULT_DEV_ALTDATA_DIR,
    VAULT_DEV_MACRO_DIR,
    VAULT_ZONE3_ALTDATA_DIR,
    ZONE3_LOCK_UTC,
    assert_zone3_locked,
    ensure_v18_dirs,
    get_rss_mb,
)

CBOE_URLS: dict[str, tuple[str, str]] = {
    "VIX1D": ("https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX1D_History.csv", "^VIX1D"),
    "VIX9D": ("https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX9D_History.csv", "^VIX9D"),
    "VIX":   ("https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv", "^VIX"),
    "VIX3M": ("https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX3M_History.csv", "^VIX3M"),
    "VIX6M": ("https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX6M_History.csv", "^VIX6M"),
    "VVIX":  ("https://cdn.cboe.com/api/global/us_indices/daily_prices/VVIX_History.csv", "^VVIX"),
    "SKEW":  ("https://cdn.cboe.com/api/global/us_indices/daily_prices/SKEW_History.csv", "^SKEW"),
    "VXN":   ("https://cdn.cboe.com/api/global/us_indices/daily_prices/VXN_History.csv", "^VXN"),
    "GVZ":   ("https://cdn.cboe.com/api/global/us_indices/daily_prices/GVZ_History.csv", "^GVZ"),
}

CBOE_RAW_COLS = [f"{k.lower()}" for k in CBOE_URLS]
CBOE_STATIONARY_COLS = [
    "vix9d_vix_ratio",
    "vix_vix3m_ratio",
    "vix3m_vix6m_ratio",
    "vix1d_vix_ratio",
    "vvix_z60",
    "skew_z60",
    "vxn_vix_spread_z60",
    "gvz_z60",
    "gvz_chg_5d",
]

FED_LIQ_RAW_COLS = ["walcl_bn", "wtregen_bn", "rrp_bn", "wresbal_bn", "fed_net_liquidity_bn"]
FED_LIQ_STATIONARY_COLS = [
    "fed_net_liq_chg_4w_pct",
    "fed_net_liq_chg_13w_pct",
    "fed_net_liq_z52w",
    "wresbal_chg_4w_pct",
    "rrp_chg_20d_bn",
]

NYFED_RAW_COLS = ["sofr", "effr", "srf_accepted_bn"]
NYFED_STATIONARY_COLS = [
    "sofr_effr_spread_bp",
    "sofr_effr_spread_z60",
    "sofr_chg_5d_bp",
]

CREDIT_RAW_COLS = ["baa10y", "aaa10y", "credit_spread_baa_aaa"]
CREDIT_STATIONARY_COLS = [
    "baa10y_chg_20d",
    "baa10y_z120",
    "credit_spread_z120",
]

_SESSION = requests.Session()
_SESSION.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AurionV18/1.0"})


def _http_get_text(url: str, timeout: int = 45, max_retries: int = 5) -> str:
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            r = _SESSION.get(url, timeout=(15, timeout))
            r.raise_for_status()
            if not r.text.strip():
                raise RuntimeError("Empty HTTP body")
            return r.text
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (2 ** min(attempt, 3)))
    raise RuntimeError(f"HTTP fetch failed after {max_retries} attempts for {url}: {last_err}")


def _causal_zscore(s: pd.Series, window: int, min_periods: int | None = None) -> pd.Series:
    mp = min_periods if min_periods is not None else max(10, window // 2)
    mu = s.rolling(window, min_periods=mp).mean()
    sd = s.rolling(window, min_periods=mp).std(ddof=0).replace(0.0, np.nan)
    return (s - mu) / sd


def _parse_cboe_csv(text: str, col_name: str) -> pd.Series:
    df = pd.read_csv(io.StringIO(text))
    df.columns = [str(c).strip().upper() for c in df.columns]
    date_col = "DATE" if "DATE" in df.columns else df.columns[0]
    val_col = "CLOSE" if "CLOSE" in df.columns else (col_name.upper() if col_name.upper() in df.columns else df.columns[-1])
    out = pd.DataFrame({
        "obs_date": pd.to_datetime(df[date_col], errors="coerce"),
        "val": pd.to_numeric(df[val_col], errors="coerce"),
    }).dropna(subset=["obs_date", "val"])
    out = out[out["obs_date"] >= pd.Timestamp(ALTDATA_START_DATE)]
    out = out[out["obs_date"] <= pd.Timestamp(ALTDATA_END_DATE)]
    return out.drop_duplicates(subset=["obs_date"], keep="last").sort_values("obs_date").set_index("obs_date")["val"]


def _fetch_cboe_series(sym: str, url: str, yf_ticker: str) -> tuple[pd.Series, str]:
    try:
        s = _parse_cboe_csv(_http_get_text(url, timeout=35, max_retries=4), sym)
        if len(s) < 50:
            raise RuntimeError(f"Too few rows ({len(s)})")
        return s, f"CBOE CDN CSV ({url})"
    except Exception as exc:
        import yfinance as yf  # fallback only if CBOE CDN fails
        hist = yf.Ticker(yf_ticker).history(start=ALTDATA_START_DATE, end=ALTDATA_END_DATE, auto_adjust=False)
        if hist is None or len(hist) < 50:
            raise RuntimeError(f"Both CBOE ({exc}) and yfinance ({yf_ticker}) failed.")
        idx = pd.to_datetime(hist.index)
        if idx.tz is not None:
            idx = idx.tz_convert("UTC").tz_localize(None)
        s = pd.Series(pd.to_numeric(hist["Close"], errors="coerce").values, index=idx.normalize()).dropna()
        s = s[~s.index.duplicated(keep="last")].sort_index()
        return s, f"yfinance fallback ({yf_ticker}; CBOE error: {str(exc)[:60]})"


def _fetch_fred_series(sid: str) -> pd.Series:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd={ALTDATA_START_DATE}&coed={ALTDATA_END_DATE}"
    txt = _http_get_text(url, timeout=45, max_retries=5)
    df = pd.read_csv(io.StringIO(txt))
    df.columns = ["obs_date", "val"]
    df["obs_date"] = pd.to_datetime(df["obs_date"], errors="coerce")
    df["val"] = pd.to_numeric(df["val"], errors="coerce")
    df = df.dropna(subset=["obs_date", "val"]).drop_duplicates(subset=["obs_date"], keep="last").sort_values("obs_date")
    return df.set_index("obs_date")["val"]


# ==============================================================================
# PURE CAUSAL FEATURE TRANSFORMS (UNIT-TESTED FOR <= 1e-12 TRUNCATION INVARIANCE)
# ==============================================================================

def compute_cboe_stationary_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Input: obs_date-indexed or obs_date-column raw CBOE closes. Output: causal lag + stationary ratios."""
    d = raw_df.copy()
    if "obs_date" in d.columns:
        d["obs_date"] = pd.to_datetime(d["obs_date"]).dt.normalize()
        d = d.drop_duplicates(subset=["obs_date"], keep="last").sort_values("obs_date").set_index("obs_date")
    else:
        d.index = pd.to_datetime(d.index).normalize()
        d = d.sort_index()

    cols = [c for c in CBOE_RAW_COLS if c in d.columns]
    if len(d) == 0:
        return pd.DataFrame()
    bcal = pd.date_range(d.index.min(), d.index.max(), freq="B")
    out = pd.DataFrame({c: pd.to_numeric(d[c], errors="coerce").reindex(bcal).ffill() for c in cols}, index=bcal)
    out.index.name = "obs_date"

    vix = out["vix"].replace(0.0, np.nan)
    vix3m = out["vix3m"].replace(0.0, np.nan)
    vix6m = out["vix6m"].replace(0.0, np.nan)
    out["vix9d_vix_ratio"] = out["vix9d"] / vix
    out["vix_vix3m_ratio"] = vix / vix3m
    out["vix3m_vix6m_ratio"] = vix3m / vix6m
    out["vix1d_vix_ratio"] = out["vix1d"] / vix
    out["vvix_z60"] = _causal_zscore(out["vvix"], 60, 30)
    out["skew_z60"] = _causal_zscore(out["skew"], 60, 30)
    out["vxn_vix_spread_z60"] = _causal_zscore(out["vxn"] - out["vix"], 60, 30)
    out["gvz_z60"] = _causal_zscore(out["gvz"], 60, 30)
    out["gvz_chg_5d"] = out["gvz"].diff(5)

    out = out.reset_index()
    out["available_date"] = pd.to_datetime(out["obs_date"]) + pd.offsets.BDay(1)
    out["date"] = out["available_date"]
    return out


def compute_fed_liq_stationary_features(raw_components: dict[str, pd.Series]) -> pd.DataFrame:
    """
    Strictly causal alignment on available_date:
    - WALCL, WTREGEN, WRESBAL (weekly Wed obs, Thu H.4.1 release, FRED in Millions USD) -> /1000 -> Bn, +2 BDay Fri lag.
    - RRPONTSYD (daily ON RRP, FRED in Billions USD) -> +1 BDay lag.
    """
    def _prep(s: pd.Series, scale_to_bn: float, bday_lag: int, name: str) -> pd.DataFrame:
        sr = s.dropna().copy()
        idx = pd.to_datetime(sr.index).normalize()
        sr = pd.Series(pd.to_numeric(sr.values, errors="coerce"), index=idx).dropna()
        sr = sr[~sr.index.duplicated(keep="last")].sort_index()
        df = pd.DataFrame({
            f"{name}_obs": sr.index,
            f"{name}_bn": sr.values * scale_to_bn,
            "available_date": sr.index + pd.offsets.BDay(bday_lag),
        }).drop_duplicates(subset=["available_date"], keep="last").sort_values("available_date")
        return df.set_index("available_date")

    walcl = _prep(raw_components["WALCL"], 1.0 / 1000.0, 2, "walcl")
    tga = _prep(raw_components["WTREGEN"], 1.0 / 1000.0, 2, "wtregen")
    wres = _prep(raw_components["WRESBAL"], 1.0 / 1000.0, 2, "wresbal")
    rrp = _prep(raw_components["RRPONTSYD"], 1.0, 1, "rrp")

    all_avail = sorted(set(walcl.index) | set(tga.index) | set(wres.index) | set(rrp.index))
    if not all_avail:
        return pd.DataFrame()
    bcal = pd.date_range(min(all_avail), max(all_avail), freq="B")
    df = pd.DataFrame(index=bcal)
    df.index.name = "available_date"
    for part in (walcl, tga, wres, rrp):
        df = df.join(part.reindex(bcal).ffill(), how="left")

    # Drop leading rows before all core balance-sheet series are available (ZERO .bfill()!)
    df = df.dropna(subset=["walcl_bn", "wtregen_bn", "rrp_bn"]).copy()
    df["obs_date"] = pd.concat([df["walcl_obs"], df["wtregen_obs"], df["rrp_obs"]], axis=1).max(axis=1)
    df["fed_net_liquidity_bn"] = df["walcl_bn"] - df["wtregen_bn"] - df["rrp_bn"]
    df["fed_net_liq_chg_4w_pct"] = df["fed_net_liquidity_bn"].pct_change(20, fill_method=None) * 100.0
    df["fed_net_liq_chg_13w_pct"] = df["fed_net_liquidity_bn"].pct_change(65, fill_method=None) * 100.0
    df["fed_net_liq_z52w"] = _causal_zscore(df["fed_net_liquidity_bn"], 252, 126)
    df["wresbal_chg_4w_pct"] = df["wresbal_bn"].pct_change(20, fill_method=None) * 100.0
    df["rrp_chg_20d_bn"] = df["rrp_bn"].diff(20)

    df = df.reset_index()
    keep = ["obs_date", "available_date"] + FED_LIQ_RAW_COLS + FED_LIQ_STATIONARY_COLS
    df = df[keep].copy()
    df["date"] = df["available_date"]
    return df


def compute_nyfed_stationary_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    d = raw_df.copy()
    if "obs_date" in d.columns:
        d["obs_date"] = pd.to_datetime(d["obs_date"]).dt.normalize()
        d = d.drop_duplicates(subset=["obs_date"], keep="last").sort_values("obs_date").set_index("obs_date")
    else:
        d.index = pd.to_datetime(d.index).normalize()
        d = d.sort_index()
    if len(d) == 0:
        return pd.DataFrame()
    bcal = pd.date_range(d.index.min(), d.index.max(), freq="B")
    out = pd.DataFrame({
        "sofr": pd.to_numeric(d["sofr"], errors="coerce").reindex(bcal).ffill(),
        "effr": pd.to_numeric(d["effr"], errors="coerce").reindex(bcal).ffill(),
        "srf_accepted_bn": pd.to_numeric(d.get("srf_accepted_bn", np.nan), errors="coerce").reindex(bcal).ffill(),
    }, index=bcal)
    out.index.name = "obs_date"
    out["sofr_effr_spread_bp"] = (out["sofr"] - out["effr"]) * 100.0
    out["sofr_effr_spread_z60"] = _causal_zscore(out["sofr_effr_spread_bp"], 60, 30)
    out["sofr_chg_5d_bp"] = out["sofr"].diff(5) * 100.0
    out = out.reset_index()
    out["available_date"] = pd.to_datetime(out["obs_date"]) + pd.offsets.BDay(1)
    out["date"] = out["available_date"]
    return out


def compute_credit_stationary_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    d = raw_df.copy()
    if "obs_date" in d.columns:
        d["obs_date"] = pd.to_datetime(d["obs_date"]).dt.normalize()
        d = d.drop_duplicates(subset=["obs_date"], keep="last").sort_values("obs_date").set_index("obs_date")
    else:
        d.index = pd.to_datetime(d.index).normalize()
        d = d.sort_index()
    if len(d) == 0:
        return pd.DataFrame()
    bcal = pd.date_range(d.index.min(), d.index.max(), freq="B")
    out = pd.DataFrame({
        "baa10y": pd.to_numeric(d["baa10y"], errors="coerce").reindex(bcal).ffill(),
        "aaa10y": pd.to_numeric(d["aaa10y"], errors="coerce").reindex(bcal).ffill(),
    }, index=bcal)
    out.index.name = "obs_date"
    out["credit_spread_baa_aaa"] = out["baa10y"] - out["aaa10y"]
    out["baa10y_chg_20d"] = out["baa10y"].diff(20)
    out["baa10y_z120"] = _causal_zscore(out["baa10y"], 120, 60)
    out["credit_spread_z120"] = _causal_zscore(out["credit_spread_baa_aaa"], 120, 60)
    out = out.reset_index()
    out["available_date"] = pd.to_datetime(out["obs_date"]) + pd.offsets.BDay(1)
    out["date"] = out["available_date"]
    return out


def _partition_and_save(
    df: pd.DataFrame,
    filename: str,
    raw_cols: list[str],
    stationary_cols: list[str],
    source_info: Any,
    lag_rule: str,
) -> dict[str, Any]:
    if len(df) == 0:
        raise RuntimeError(f"Empty dataframe for {filename}")
    bad_lag = int((pd.to_datetime(df["available_date"]) <= pd.to_datetime(df["obs_date"])).sum())
    if bad_lag > 0:
        raise RuntimeError(f"Publication lag violation in {filename}: {bad_lag} rows")

    dev_mask = (pd.to_datetime(df["obs_date"]) < ZONE3_LOCK_UTC) & (pd.to_datetime(df["available_date"]) < ZONE3_LOCK_UTC)
    dev_df = df[dev_mask].copy().reset_index(drop=True)
    z3_df = df[~dev_mask].copy().reset_index(drop=True)
    assert_zone3_locked(dev_df, f"altdata_dev/{filename}")

    dev_df.to_parquet(VAULT_DEV_ALTDATA_DIR / f"{filename}.parquet", index=False, compression="snappy")
    z3_df.to_parquet(VAULT_ZONE3_ALTDATA_DIR / f"{filename}.parquet", index=False, compression="snappy")

    coverage = {}
    for c in raw_cols + stationary_cols:
        if c in dev_df.columns:
            valid = dev_df[c].dropna()
            coverage[c] = {
                "dev_non_null": int(len(valid)),
                "dev_missing_pct": round(float(100.0 * dev_df[c].isna().mean()), 2),
                "first_valid_obs": str(pd.to_datetime(dev_df.loc[valid.index[0], "obs_date"]).date()) if len(valid) else None,
            }
    return {
        "status": "OK",
        "source": source_info,
        "publication_lag_rule": lag_rule,
        "dev_rows": int(len(dev_df)),
        "dev_obs_start": str(pd.to_datetime(dev_df["obs_date"]).min().date()),
        "dev_obs_end": str(pd.to_datetime(dev_df["obs_date"]).max().date()),
        "dev_avail_end": str(pd.to_datetime(dev_df["available_date"]).max().date()),
        "zone3_locked_rows": int(len(z3_df)),
        "lag_violations": 0,
        "coverage": coverage,
    }


def build_cboe_vol_vault() -> dict[str, Any]:
    print("  [1/4] Fetching CBOE Vol Term Structure & Tail Skew (9 indices)...", flush=True)
    series_map: dict[str, pd.Series] = {}
    provenance: dict[str, str] = {}
    for sym, (url, yf_tk) in CBOE_URLS.items():
        s, prov = _fetch_cboe_series(sym, url, yf_tk)
        series_map[sym.lower()] = s
        provenance[sym] = prov
        print(f"    - {sym:6s}: {len(s):5d} rows ({s.index.min().date()} -> {s.index.max().date()}) [{prov[:45]}]", flush=True)
    raw_df = pd.DataFrame(series_map)
    raw_df.index.name = "obs_date"
    feat_df = compute_cboe_stationary_features(raw_df.reset_index())
    return _partition_and_save(
        feat_df,
        "cboe_vol_daily",
        CBOE_RAW_COLS,
        CBOE_STATIONARY_COLS,
        provenance,
        "+1 BDay (available_date = obs_date + 1 BDay)",
    )


def build_fed_liquidity_vault() -> dict[str, Any]:
    print("  [2/4] Fetching FRED Fed Net Liquidity (WALCL, WTREGEN, RRPONTSYD, WRESBAL)...", flush=True)
    raw_comp: dict[str, pd.Series] = {}
    for sid in ("WALCL", "WTREGEN", "RRPONTSYD", "WRESBAL"):
        s = _fetch_fred_series(sid)
        raw_comp[sid] = s
        print(f"    - {sid:10s}: {len(s):5d} rows ({s.index.min().date()} -> {s.index.max().date()}) last={s.iloc[-1]:.2f}", flush=True)
    feat_df = compute_fed_liq_stationary_features(raw_comp)

    # Explicit unit-scaling assertions (prevents Mil-vs-Bn silent bug!)
    dev_sub = feat_df[(feat_df["obs_date"] < ZONE3_LOCK_UTC) & (feat_df["available_date"] < ZONE3_LOCK_UTC)]
    nl_all = dev_sub["fed_net_liquidity_bn"].dropna()
    assert (nl_all > 3000.0).all() and (nl_all < 9000.0).all(), (
        f"Fed Net Liquidity unit check failed (2016-2024): min={nl_all.min():.1f}, max={nl_all.max():.1f}"
    )
    post_qe = dev_sub[dev_sub["obs_date"] >= pd.Timestamp("2020-04-01")]["fed_net_liquidity_bn"].dropna()
    assert (post_qe > 4000.0).all() and (post_qe < 9000.0).all(), (
        f"Fed Net Liquidity unit check failed (post-QE 2020-04..2024): min={post_qe.min():.1f}, max={post_qe.max():.1f}"
    )
    res = _partition_and_save(
        feat_df,
        "fed_liquidity_daily",
        FED_LIQ_RAW_COLS,
        FED_LIQ_STATIONARY_COLS,
        "FRED CSV Direct (WALCL/WTREGEN/WRESBAL in Mil -> /1000 Bn; RRPONTSYD already Bn)",
        "Weekly H.4.1 (WALCL/WTREGEN/WRESBAL): +2 BDays (Wed->Fri); Daily RRPONTSYD: +1 BDay",
    )
    res["unit_check_dev_range_bn"] = [round(float(nl_all.min()), 2), round(float(nl_all.max()), 2)]
    res["unit_check_post_qe_range_bn"] = [round(float(post_qe.min()), 2), round(float(post_qe.max()), 2)]
    return res


def _fetch_nyfed_rate(endpoint: str) -> pd.Series:
    url = f"https://markets.newyorkfed.org/api/rates/{endpoint}/search.json?startDate={ALTDATA_START_DATE}&endDate={ALTDATA_END_DATE}"
    data = json.loads(_http_get_text(url, timeout=45, max_retries=5))
    recs = data.get("refRates", [])
    rows = [(pd.to_datetime(r["effectiveDate"]), float(r["percentRate"])) for r in recs if r.get("percentRate") is not None]
    df = pd.DataFrame(rows, columns=["obs_date", "rate"]).dropna().drop_duplicates(subset=["obs_date"], keep="last").sort_values("obs_date")
    return df.set_index("obs_date")["rate"]


def _fetch_nyfed_srf() -> tuple[pd.Series, str]:
    try:
        url = f"https://markets.newyorkfed.org/api/rp/repo/all/results/search.json?startDate=2021-07-01&endDate={ALTDATA_END_DATE}"
        data = json.loads(_http_get_text(url, timeout=35, max_retries=3))
        ops = data.get("repo", {}).get("operations", [])
        if not ops:
            url2 = f"https://markets.newyorkfed.org/api/rp/all/all/results/search.json?startDate=2021-07-01&endDate={ALTDATA_END_DATE}"
            data = json.loads(_http_get_text(url2, timeout=35, max_retries=2))
            ops = [o for o in data.get("repo", {}).get("operations", []) if str(o.get("operationType", "")).lower() == "repo"]
        rows = []
        for o in ops:
            if str(o.get("operationType", "")).lower() == "repo":
                amt = o.get("totalAmtAccepted")
                if amt is not None:
                    rows.append((pd.to_datetime(o["operationDate"]), float(amt) / 1e9))
        if not rows:
            return pd.Series(dtype=float), "NY Fed SRF API returned 0 Repo ops (graceful empty)"
        df = pd.DataFrame(rows, columns=["obs_date", "amt_bn"]).groupby("obs_date")["amt_bn"].sum().sort_index()
        return df, f"NY Fed Markets Repo API ({len(df)} days in Billions USD)"
    except Exception as exc:
        return pd.Series(dtype=float), f"NY Fed SRF unavailable ({str(exc)[:60]}); degraded gracefully"


def build_nyfed_funding_vault() -> dict[str, Any]:
    print("  [3/4] Fetching NY Fed Markets API (SOFR, EFFR, optional SRF)...", flush=True)
    sofr = _fetch_nyfed_rate("secured/sofr")
    effr = _fetch_nyfed_rate("unsecured/effr")
    srf, srf_prov = _fetch_nyfed_srf()
    print(f"    - SOFR: {len(sofr):5d} rows ({sofr.index.min().date()} -> {sofr.index.max().date()})", flush=True)
    print(f"    - EFFR: {len(effr):5d} rows ({effr.index.min().date()} -> {effr.index.max().date()})", flush=True)
    print(f"    - SRF : {len(srf):5d} rows [{srf_prov}]", flush=True)

    raw_df = pd.DataFrame({"sofr": sofr, "effr": effr, "srf_accepted_bn": srf})
    raw_df.index.name = "obs_date"
    feat_df = compute_nyfed_stationary_features(raw_df.reset_index())
    return _partition_and_save(
        feat_df,
        "nyfed_funding_daily",
        NYFED_RAW_COLS,
        NYFED_STATIONARY_COLS,
        {"SOFR": "NY Fed Markets JSON API", "EFFR": "NY Fed Markets JSON API", "SRF": srf_prov},
        "+1 BDay (available_date = obs_date + 1 BDay)",
    )


def build_fred_credit_vault() -> dict[str, Any]:
    print("  [4/4] Fetching FRED Corporate Credit Spreads (BAA10Y, AAA10Y)...", flush=True)
    baa = _fetch_fred_series("BAA10Y")
    aaa = _fetch_fred_series("AAA10Y")
    print(f"    - BAA10Y: {len(baa):5d} rows ({baa.index.min().date()} -> {baa.index.max().date()})", flush=True)
    print(f"    - AAA10Y: {len(aaa):5d} rows ({aaa.index.min().date()} -> {aaa.index.max().date()})", flush=True)
    raw_df = pd.DataFrame({"baa10y": baa, "aaa10y": aaa})
    raw_df.index.name = "obs_date"
    feat_df = compute_credit_stationary_features(raw_df.reset_index())
    return _partition_and_save(
        feat_df,
        "fred_credit_daily",
        CREDIT_RAW_COLS,
        CREDIT_STATIONARY_COLS,
        "FRED CSV Direct (BAA10Y, AAA10Y)",
        "+1 BDay (available_date = obs_date + 1 BDay)",
    )


def copy_v15_macro_dev_readonly() -> dict[str, Any]:
    src_dir = V15_VAULT_DEV / "macro"
    copied = {}
    for p in sorted(src_dir.glob("*.parquet")):
        dst = VAULT_DEV_MACRO_DIR / p.name
        shutil.copy2(p, dst)
        df = pd.read_parquet(dst)
        assert_zone3_locked(df, f"copied_v15_macro/{p.name}")
        copied[p.name] = {
            "rows": int(len(df)),
            "obs_start": str(pd.to_datetime(df["obs_date"]).min().date()) if "obs_date" in df.columns else None,
            "obs_end": str(pd.to_datetime(df["obs_date"]).max().date()) if "obs_date" in df.columns else None,
        }
    gov_src = src_dir / "macro_schema_governance.json"
    if gov_src.exists():
        shutil.copy2(gov_src, VAULT_DEV_MACRO_DIR / "macro_schema_governance.json")
    return {"status": "OK", "source": str(src_dir), "files": copied}


def write_governance_and_stage4_placeholders() -> dict[str, Any]:
    gov = {
        "policy": "v18_strict_stationarity_governance",
        "forbidden_tag": "META_FEATURE_FORBIDDEN_RAW_LEVEL",
        "allowed_tag": "STATIONARY_ML_ALLOWED",
        "datasets": {
            "cboe_vol_daily": {
                **{c: "META_FEATURE_FORBIDDEN_RAW_LEVEL" for c in CBOE_RAW_COLS},
                **{c: "STATIONARY_ML_ALLOWED" for c in CBOE_STATIONARY_COLS},
            },
            "fed_liquidity_daily": {
                **{c: "META_FEATURE_FORBIDDEN_RAW_LEVEL" for c in FED_LIQ_RAW_COLS},
                **{c: "STATIONARY_ML_ALLOWED" for c in FED_LIQ_STATIONARY_COLS},
            },
            "nyfed_funding_daily": {
                **{c: "META_FEATURE_FORBIDDEN_RAW_LEVEL" for c in NYFED_RAW_COLS},
                **{c: "STATIONARY_ML_ALLOWED" for c in NYFED_STATIONARY_COLS},
            },
            "fred_credit_daily": {
                **{c: "META_FEATURE_FORBIDDEN_RAW_LEVEL" for c in CREDIT_RAW_COLS},
                **{c: "STATIONARY_ML_ALLOWED" for c in CREDIT_STATIONARY_COLS},
            },
        },
    }
    (VAULT_DEV_ALTDATA_DIR / "altdata_schema_governance.json").write_text(json.dumps(gov, indent=2), encoding="utf-8")

    optional_libs = {
        "torch_installed": bool(importlib.util.find_spec("torch")),
        "transformers_installed": bool(importlib.util.find_spec("transformers")),
        "weights_downloaded": False,
        "note": "No FinBERT/LLM weights downloaded in Stage 0 to keep laptop RAM < 1 GB.",
    }
    placeholders = {
        "stage": "STAGE4_FORWARD_LIVE_ONLY",
        "finbert_news_sentiment": {
            "enabled": False,
            "model_id": "ProsusAI/finbert",
            "source_candidates": ["GDELT Doc API", "RSS Reuters/CB releases"],
            "publication_lag": "timestamp_utc + 60s ingestion buffer",
            "runtime_ready": optional_libs["torch_installed"] and optional_libs["transformers_installed"],
        },
        "polymarket_macro_odds": {
            "enabled": False,
            "endpoint": "https://gamma-api.polymarket.com/markets",
            "targets": ["Fed rate decision probabilities", "US recession probability"],
            "reason_deferred": "Historical odds archive too short for 2020-2024 dev backtest; Stage 4 forward-live only.",
        },
    }
    (VAULT_DEV_ALTDATA_DIR / "live_stage4_adapters_placeholder.json").write_text(
        json.dumps(placeholders, indent=2), encoding="utf-8"
    )
    return optional_libs


def main() -> None:
    ensure_v18_dirs()
    peak_ram = get_rss_mb()
    print("=== AURION v18 STAGE 0A: ALTERNATIVE DATA VAULT ===", flush=True)
    feeds: dict[str, Any] = {}
    feeds["cboe_vol_daily"] = build_cboe_vol_vault()
    peak_ram = max(peak_ram, get_rss_mb()); gc.collect()

    feeds["fed_liquidity_daily"] = build_fed_liquidity_vault()
    peak_ram = max(peak_ram, get_rss_mb()); gc.collect()

    feeds["nyfed_funding_daily"] = build_nyfed_funding_vault()
    peak_ram = max(peak_ram, get_rss_mb()); gc.collect()

    feeds["fred_credit_daily"] = build_fred_credit_vault()
    peak_ram = max(peak_ram, get_rss_mb()); gc.collect()

    v15_macro = copy_v15_macro_dev_readonly()
    optional_libs = write_governance_and_stage4_placeholders()
    peak_ram = max(peak_ram, get_rss_mb())

    audit = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "zone3_lock_utc": str(ZONE3_LOCK_UTC),
        "peak_ram_mb": round(float(peak_ram), 2),
        "feeds": feeds,
        "copied_v15_macro_dev": v15_macro,
        "optional_stage4_nlp": optional_libs,
    }
    (REPORTS_DIR / "stage0_v18_altdata_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"=== ALTDATA VAULT DONE | peak_ram={peak_ram:.2f} MB ===", flush=True)


if __name__ == "__main__":
    main()
