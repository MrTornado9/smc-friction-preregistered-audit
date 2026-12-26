"""
Aurion v18 AltData + SMC/ICT AI Lab — Central Configuration, Chronological Lock & Specs.

STRICT ISOLATION:
- Reads v14, v15, v16 vault_dev/ Parquet files strictly READ-ONLY.
- ZERO modifications to any external workspace.
- Strictly ZERO .bfill(), ZERO class_weight="balanced", ZERO hardcoded credentials.
- DST-aware IANA timezones: America/New_York (17:00 NY reset), Europe/London, Europe/Prague (FTMO Swing 00:00 CE(S)T).
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import psutil

LAB_ROOT = Path(r"C:\Users\hp\Desktop\Aurion_v18_AltData_SMC_AI")
VAULT_DEV_DIR = LAB_ROOT / "vault_dev"
VAULT_DEV_ALTDATA_DIR = VAULT_DEV_DIR / "altdata"
VAULT_DEV_MACRO_DIR = VAULT_DEV_DIR / "macro"
VAULT_ZONE3_DIR = LAB_ROOT / "vault_zone3_locked"
VAULT_ZONE3_ALTDATA_DIR = VAULT_ZONE3_DIR / "altdata"
REPORTS_DIR = LAB_ROOT / "reports"
TESTS_DIR = LAB_ROOT / "tests"
TRIAL_LEDGER_PATH = LAB_ROOT / "trial_ledger.json"

# Read-only upstream labs
V14_ROOT = Path(r"C:\Users\hp\Desktop\Aurion_v14_ExnessLab")
V15_ROOT = Path(r"C:\Users\hp\Desktop\Aurion_v15_MultiAssetLab")
V16_ROOT = Path(r"C:\Users\hp\Desktop\Aurion_v16_VirginExpansion")

V14_VAULT_DEV = V14_ROOT / "vault_dev"
V15_VAULT_DEV = V15_ROOT / "vault_dev"
V16_VAULT_DEV = V16_ROOT / "vault_dev"

# Strict chronological lock (UTC-naive)
ZONE3_LOCK_UTC = pd.Timestamp("2025-01-01 00:00:00")
ALTDATA_START_DATE = "2015-01-01"
ALTDATA_END_DATE = "2026-12-31"
COST_TO_ATR_CAP_PCT = 6.0
MAX_TRIAL_BUDGET = 40

# DST-aware IANA timezones (requires tzdata on Windows)
NY_TZ = ZoneInfo("America/New_York")
LONDON_TZ = ZoneInfo("Europe/London")
PRAGUE_TZ = ZoneInfo("Europe/Prague")

# Conservative spread floors (price units) matching audited v15/v16/v14 standards
INDEX_FLOOR_PX: dict[str, float] = {
    "US500": 0.50,
    "USTEC": 1.50,
    "US30": 2.00,
    "UK100": 1.50,
    "EU50": 1.50,
}

# Exact 16-asset v18 universe: 6 STRICTLY_VIRGIN + 10 EXPOSED_BENCHMARK controls
# volbars_eligible = True IFF genuine tick_volume AND Stage 0 JB reduction >= 35%
# (EURUSD explicitly excluded: v14 MT5 archive recorded tick_volume=0 and spread=0)
V18_UNIVERSE: tuple[dict[str, Any], ...] = (
    # --- 6 STRICTLY_VIRGIN (2025-2026 NEVER OPENED!) ---
    {"canonical": "UK100",  "source": "v16", "sector": "Equity_Indices",  "virgin_status": "STRICTLY_VIRGIN",   "volbars_eligible": True,  "jb_red_pct": 51.39},
    {"canonical": "EU50",   "source": "v16", "sector": "Equity_Indices",  "virgin_status": "STRICTLY_VIRGIN",   "volbars_eligible": False, "jb_red_pct": 8.45},
    {"canonical": "AUDNZD", "source": "v16", "sector": "FX_MR_Cross",     "virgin_status": "STRICTLY_VIRGIN",   "volbars_eligible": True,  "jb_red_pct": 65.37},
    {"canonical": "EURCHF", "source": "v16", "sector": "FX_MR_Cross",     "virgin_status": "STRICTLY_VIRGIN",   "volbars_eligible": True,  "jb_red_pct": 54.83},
    {"canonical": "NZDCAD", "source": "v16", "sector": "FX_MR_Cross",     "virgin_status": "STRICTLY_VIRGIN",   "volbars_eligible": True,  "jb_red_pct": 52.25},
    {"canonical": "CADCHF", "source": "v16", "sector": "FX_MR_Cross",     "virgin_status": "STRICTLY_VIRGIN",   "volbars_eligible": False, "jb_red_pct": 34.61},
    # --- 10 EXPOSED_BENCHMARK CONTROLS (replication / reference only) ---
    {"canonical": "XAUUSD", "source": "v15", "sector": "Metals",          "virgin_status": "EXPOSED_BENCHMARK", "volbars_eligible": True,  "jb_red_pct": 64.89},
    {"canonical": "US500",  "source": "v15", "sector": "Equity_Indices",  "virgin_status": "EXPOSED_BENCHMARK", "volbars_eligible": False, "jb_red_pct": -161.44},
    {"canonical": "USTEC",  "source": "v15", "sector": "Equity_Indices",  "virgin_status": "EXPOSED_BENCHMARK", "volbars_eligible": False, "jb_red_pct": -44.20},
    {"canonical": "US30",   "source": "v16", "sector": "Equity_Indices",  "virgin_status": "EXPOSED_BENCHMARK", "volbars_eligible": False, "jb_red_pct": -130.72},
    {"canonical": "EURGBP", "source": "v15", "sector": "FX_MR_SafeHaven", "virgin_status": "EXPOSED_BENCHMARK", "volbars_eligible": True,  "jb_red_pct": 70.93},
    {"canonical": "USDCHF", "source": "v15", "sector": "FX_MR_SafeHaven", "virgin_status": "EXPOSED_BENCHMARK", "volbars_eligible": True,  "jb_red_pct": 82.45},
    {"canonical": "AUDCAD", "source": "v15", "sector": "FX_MR_SafeHaven", "virgin_status": "EXPOSED_BENCHMARK", "volbars_eligible": True,  "jb_red_pct": 80.49},
    {"canonical": "EURUSD", "source": "v14", "sector": "FX_Major",        "virgin_status": "EXPOSED_BENCHMARK", "volbars_eligible": False, "jb_red_pct": None},
    {"canonical": "USDJPY", "source": "v15", "sector": "FX_Trend_Carry",  "virgin_status": "EXPOSED_BENCHMARK", "volbars_eligible": True,  "jb_red_pct": 82.85},
    {"canonical": "GBPJPY", "source": "v15", "sector": "FX_Trend_Carry",  "virgin_status": "EXPOSED_BENCHMARK", "volbars_eligible": True,  "jb_red_pct": 46.64},
)

UNIVERSE_BY_NAME: dict[str, dict[str, Any]] = {u["canonical"]: u for u in V18_UNIVERSE}


def ensure_v18_dirs() -> None:
    for d in (
        LAB_ROOT,
        VAULT_DEV_DIR,
        VAULT_DEV_ALTDATA_DIR,
        VAULT_DEV_MACRO_DIR,
        VAULT_ZONE3_DIR,
        VAULT_ZONE3_ALTDATA_DIR,
        REPORTS_DIR,
        TESTS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def get_rss_mb() -> float:
    return float(psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0))


def _check_ts_series_locked(s: pd.Series, label: str, col: str) -> None:
    ts = pd.to_datetime(s, errors="coerce").dropna()
    if len(ts) == 0:
        return
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_convert("UTC").dt.tz_localize(None)
    mx = ts.max()
    if mx >= ZONE3_LOCK_UTC:
        raise RuntimeError(f"ZONE3 LOCK VIOLATION in {label}.{col}: max={mx} >= {ZONE3_LOCK_UTC}")


def assert_zone3_locked(df: pd.DataFrame, label: str = "df") -> None:
    """Abort immediately if any timestamp column or DatetimeIndex reaches >= 2025-01-01 UTC."""
    if df is None or len(df) == 0:
        return
    if isinstance(df.index, pd.DatetimeIndex):
        idx = df.index
        if idx.tz is not None:
            idx = idx.tz_convert("UTC").tz_localize(None)
        if idx.max() >= ZONE3_LOCK_UTC:
            raise RuntimeError(f"ZONE3 LOCK VIOLATION in {label}.index: max={idx.max()} >= {ZONE3_LOCK_UTC}")
    for col in ("time", "obs_date", "available_date", "date", "start_time", "end_time"):
        if col in df.columns:
            _check_ts_series_locked(df[col], label, col)


def _normalize_utc_naive(series: pd.Series) -> pd.Series:
    ts = pd.to_datetime(series)
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_convert("UTC").dt.tz_localize(None)
    return ts


def load_dev_ohlc(canonical: str, tf: str) -> pd.DataFrame:
    """Read-only loader for v14/v15/v16 vault_dev OHLC bars with strict Zone 3 lock check."""
    meta = UNIVERSE_BY_NAME[canonical]
    src = meta["source"]
    if src == "v14":
        path = V14_VAULT_DEV / f"{canonical}_{tf}.parquet"
    elif src == "v15":
        path = V15_VAULT_DEV / canonical / f"{tf}.parquet"
    else:
        path = V16_VAULT_DEV / canonical / f"{tf}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Read-only dev OHLC not found for {canonical} {tf}: {path}")
    df = pd.read_parquet(path)
    df["time"] = _normalize_utc_naive(df["time"])
    df = df.drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)
    if "spread_median" not in df.columns:
        df["spread_median"] = 0.0
    if "spread_p90" not in df.columns:
        df["spread_p90"] = df["spread_median"]
    assert_zone3_locked(df, f"dev_ohlc_{canonical}_{tf}")
    return df


def load_dev_volbars(canonical: str, allow_real_tick_vol: bool = False) -> pd.DataFrame:
    """Read-only loader for genuine AFML Ch. 2 tick-volume bars (explicitly forbids EURUSD)."""
    meta = UNIVERSE_BY_NAME[canonical]
    if canonical == "EURUSD":
        raise ValueError("EURUSD is explicitly excluded from Real Tick-Volume Bars (v14 tick_volume=0).")
    if not meta["volbars_eligible"] and not (allow_real_tick_vol and meta["jb_red_pct"] is not None and float(meta["jb_red_pct"]) > 0.0):
        raise ValueError(f"{canonical} is not eligible for Real Tick-Volume Bars (JB red={meta['jb_red_pct']}% < 35%).")
    src = meta["source"]
    path = (V15_VAULT_DEV if src == "v15" else V16_VAULT_DEV) / "vol_bars" / f"{canonical}_volbars.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Read-only volbars not found for {canonical}: {path}")
    df = pd.read_parquet(path)
    df["time"] = _normalize_utc_naive(df["time"])
    if "start_time" in df.columns:
        df["start_time"] = _normalize_utc_naive(df["start_time"])
    if "end_time" in df.columns:
        df["end_time"] = _normalize_utc_naive(df["end_time"])
    df = df.sort_values("time").reset_index(drop=True)
    if "spread_p90" not in df.columns:
        df["spread_p90"] = df["spread_median"].astype(float) if "spread_median" in df.columns else 0.0
    assert_zone3_locked(df, f"dev_volbars_{canonical}")
    return df


def load_asset_specs() -> dict[str, dict[str, Any]]:
    """Load audited Exness MT5 specs & spread floors read-only from v14/v15/v16 registries."""
    v15_reg = {a["canonical"]: a for a in json.loads((V15_ROOT / "universe_registry.json").read_text(encoding="utf-8"))["assets"]}
    v16_reg = {a["canonical"]: a for a in json.loads((V16_ROOT / "universe_registry.json").read_text(encoding="utf-8"))["assets"]}
    v15_cost = json.loads((V15_ROOT / "reports" / "stage0_v15_cost_audit.json").read_text(encoding="utf-8")).get("symbols", {})
    v16_cost = json.loads((V16_ROOT / "reports" / "stage0_v16_cost_audit.json").read_text(encoding="utf-8")).get("symbols", {})
    v14_raw_syms = json.loads((V14_ROOT / "reports" / "stage0_exness_spec_audit.json").read_text(encoding="utf-8")).get("symbols", [])
    v14_spec = {a["canonical"]: a for a in v14_raw_syms} if isinstance(v14_raw_syms, list) else v14_raw_syms

    out: dict[str, dict[str, Any]] = {}
    for u in V18_UNIVERSE:
        can = u["canonical"]
        src = u["source"]
        if src == "v14":
            ms = v14_spec[can]
            usd_per_1px = float(ms["usd_per_1px_1lot"])
            point = float(ms["point"])
            comm_rt = 7.0
            floor_sp_usd = 1.00  # Explicit conservative $1.00 spread floor + $7.00 comm = $8.00/lot
            floor_px = floor_sp_usd / usd_per_1px
            swap_l = float(ms.get("swap_long", -5.8))
            swap_s = float(ms.get("swap_short", 0.0))
            mt5_3x = int(ms.get("swap_rollover3days", 3))
            hist_sp_recorded = False
        else:
            reg = v15_reg[can] if src == "v15" else v16_reg[can]
            cost_map = v15_cost if src == "v15" else v16_cost
            ms = reg.get("mt5_spec", {})
            cs = cost_map.get(can, {})
            usd_per_1px = float(ms.get("usd_per_1px_1lot") or reg["default_contract"])
            point = float(ms.get("point") or reg["default_point"])
            default_comm = 0.0 if u["sector"] == "Equity_Indices" else 7.0
            comm_rt = float(ms.get("commission_rt_usd_1lot", default_comm))
            if can in INDEX_FLOOR_PX:
                floor_px = float(INDEX_FLOOR_PX[can])
                if src == "v16" and reg.get("cash_floor_px") is not None:
                    floor_px = max(floor_px, float(reg["cash_floor_px"]))
                if src == "v16" and cs.get("applied_floor_sp_px") is not None:
                    floor_px = max(floor_px, float(cs["applied_floor_sp_px"]))
            elif can == "USDJPY":
                floor_px = 1.00 / max(usd_per_1px, 1e-9)
            else:
                aud_sp_usd = float(cs.get("normal_med_spread_usd_1lot", 0.0))
                if aud_sp_usd <= 0.0:
                    aud_sp_usd = float(cs.get("applied_floor_sp_usd_1lot", cs.get("floor_spread_usd_1lot", 0.0)))
                floor_px = aud_sp_usd / max(usd_per_1px, 1e-9)
            swap_l = float(ms.get("swap_long", 0.0))
            swap_s = float(ms.get("swap_short", 0.0))
            mt5_3x = int(ms.get("swap_rollover3days", 3))
            hist_sp_recorded = True

        py_3x = (mt5_3x - 1) % 7
        out[can] = {
            **u,
            "point": point,
            "usd_per_1px_1lot": usd_per_1px,
            "comm_rt_usd_1lot": comm_rt,
            "floor_sp_px": floor_px,
            "floor_sp_usd_1lot": round(floor_px * usd_per_1px, 4),
            "swap_long_pts": swap_l,
            "swap_short_pts": swap_s,
            "swap_3x_weekday": py_3x,
            "hist_spread_recorded": hist_sp_recorded,
        }
    return out


def utc_naive_to_tz(ts_series: pd.Series, tz: ZoneInfo) -> pd.Series:
    ts = _normalize_utc_naive(ts_series)
    return ts.dt.tz_localize("UTC").dt.tz_convert(tz)


def get_ny_trading_day(ts_series: pd.Series) -> pd.Series:
    """17:00 America/New_York DST-aware rollover trading-day key (YYYY-MM-DD)."""
    ny = utc_naive_to_tz(ts_series, NY_TZ)
    shifted = ny + pd.Timedelta(hours=7)  # >= 17:00 NY rolls to next calendar date
    return shifted.dt.strftime("%Y-%m-%d")


def get_prague_trading_day(ts_series: pd.Series) -> pd.Series:
    """FTMO 2-Step Swing 00:00 Europe/Prague (CET/CEST) DST-aware daily reset key."""
    prg = utc_naive_to_tz(ts_series, PRAGUE_TZ)
    return prg.dt.strftime("%Y-%m-%d")


def load_trial_ledger() -> dict[str, Any]:
    ensure_v18_dirs()
    if not TRIAL_LEDGER_PATH.exists():
        data = {
            "framework": "Aurion_v18_AltData_SMC_AI",
            "max_trial_budget": MAX_TRIAL_BUDGET,
            "trials_used": 0,
            "trials": [],
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        }
        TRIAL_LEDGER_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return data
    return json.loads(TRIAL_LEDGER_PATH.read_text(encoding="utf-8"))


def record_trial(trial_id: str, stage: str, hypothesis: str, n_sub_legs: int, metrics: dict[str, Any]) -> dict[str, Any]:
    ledger = load_trial_ledger()
    existing_idx = {t["trial_id"]: i for i, t in enumerate(ledger["trials"])}
    entry = {
        "trial_id": trial_id,
        "stage": stage,
        "hypothesis": hypothesis,
        "n_sub_legs": int(n_sub_legs),
        "metrics": metrics,
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
    }
    if trial_id in existing_idx:
        ledger["trials"][existing_idx[trial_id]] = entry
    else:
        if len(ledger["trials"]) >= int(ledger["max_trial_budget"]):
            raise RuntimeError(f"Trial budget exceeded ({len(ledger['trials'])} / {ledger['max_trial_budget']})")
        ledger["trials"].append(entry)
    ledger["trials_used"] = len(ledger["trials"])
    ledger["updated_utc"] = datetime.now(timezone.utc).isoformat()
    TRIAL_LEDGER_PATH.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    return ledger
