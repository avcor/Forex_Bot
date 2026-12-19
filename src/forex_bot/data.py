"""Load M1 bars from CSV exports, normalise to one schema, resample to any timeframe.

Canonical schema (index = tz-aware UTC bar-open time, sorted, unique):
    open, high, low, close : bid prices
    spread                 : ask - bid at bar open, in price units (e.g. 0.25 = $0.25/oz)
    tick_volume            : tick count (NOT real volume)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["open", "high", "low", "close", "spread", "tick_volume"]


# ---------------------------------------------------------------------------
# MT5 (XM) export:  Symbols -> Bars -> Export Bars
# Tab-separated: <DATE> <TIME> <OPEN> <HIGH> <LOW> <CLOSE> <TICKVOL> <VOL> <SPREAD>
# Times are broker SERVER time; spread is in points.
# ---------------------------------------------------------------------------
def server_to_utc(ts: pd.DatetimeIndex, base_offset_h: int = 2, us_dst: bool = True) -> pd.DatetimeIndex:
    """Convert naive broker-server timestamps to UTC.

    Most MT5 brokers (XM included, verify on yours) run on UTC+2, moving to UTC+3
    while US daylight saving is active, so that the daily candle closes at 17:00 New York.
    """
    approx_utc = (ts - pd.Timedelta(hours=base_offset_h)).tz_localize("UTC")
    if not us_dst:
        return approx_utc
    ny_dst = approx_utc.tz_convert("America/New_York").map(lambda t: bool(t.dst()))
    return approx_utc - pd.to_timedelta(np.where(ny_dst, 1, 0), unit="h")


def load_mt5_csv(path: str | Path, point: float = 0.01, base_offset_h: int = 2, us_dst: bool = True) -> pd.DataFrame:
    raw = pd.read_csv(path, sep="\t")
    raw.columns = [c.strip("<>").lower() for c in raw.columns]
    ts = pd.to_datetime(raw["date"] + " " + raw["time"], format="%Y.%m.%d %H:%M:%S")
    df = pd.DataFrame(
        {
            "open": raw["open"].to_numpy(float),
            "high": raw["high"].to_numpy(float),
            "low": raw["low"].to_numpy(float),
            "close": raw["close"].to_numpy(float),
            "spread": raw["spread"].to_numpy(float) * point,
            "tick_volume": raw["tickvol"].to_numpy(float),
        },
        index=server_to_utc(pd.DatetimeIndex(ts), base_offset_h, us_dst),
    )
    return _clean(df)


# ---------------------------------------------------------------------------
# Dukascopy web export (separate BID and ASK files, GMT):
# "Gmt time,Open,High,Low,Close,Volume"  with  "03.01.2024 00:00:00.000"
# ---------------------------------------------------------------------------
def _read_dukascopy(path: str | Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    raw.columns = [c.strip().lower() for c in raw.columns]
    tcol = raw.columns[0]
    idx = pd.to_datetime(raw[tcol], format="%d.%m.%Y %H:%M:%S.%f").dt.tz_localize("UTC")
    out = raw.drop(columns=[tcol]).set_index(pd.DatetimeIndex(idx))
    return out


def load_dukascopy_csv(bid_path: str | Path, ask_path: str | Path) -> pd.DataFrame:
    bid = _read_dukascopy(bid_path)
    ask = _read_dukascopy(ask_path)
    bid, ask = bid.align(ask, join="inner", axis=0)
    df = pd.DataFrame(
        {
            "open": bid["open"],
            "high": bid["high"],
            "low": bid["low"],
            "close": bid["close"],
            "spread": ask["open"] - bid["open"],
            "tick_volume": bid["volume"],
        }
    )
    # Dukascopy fills non-trading minutes with flat zero-volume bars: drop them.
    df = df[df["tick_volume"] > 0]
    return _clean(df)


# ---------------------------------------------------------------------------
# HistData.com "Generic ASCII" M1:  20150101 180100;open;high;low;close;0
# BID prices only, no spread, no volume.
# Timestamps: HistData documents "EST without daylight saving", but the XAUUSD
# files follow New York local time WITH daylight saving: read as fixed UTC-5, the
# daily break sits at 22:00-23:00 UTC all year, while the real session (and
# Dukascopy) moves it to 21:00-22:00 UTC in US summer. So: America/New_York.
# DST switches happen on Sunday 02:00 NY, when gold is closed, so no ambiguity.
# ---------------------------------------------------------------------------
def load_histdata_csv(path: str | Path) -> pd.DataFrame:
    raw = pd.read_csv(path, sep=";", header=None, names=["ts", "open", "high", "low", "close", "volume"])
    ts = pd.to_datetime(raw["ts"], format="%Y%m%d %H%M%S")
    idx = pd.DatetimeIndex(ts).tz_localize("America/New_York", ambiguous="raise", nonexistent="raise").tz_convert("UTC")
    df = pd.DataFrame(
        {
            "open": raw["open"].to_numpy(float),
            "high": raw["high"].to_numpy(float),
            "low": raw["low"].to_numpy(float),
            "close": raw["close"].to_numpy(float),
            "spread": np.nan,  # unknown: filled later by the spread model
            "tick_volume": np.nan,
        },
        index=idx,
    )
    return _clean(df)


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df[~df.index.duplicated(keep="last")].sort_index()
    bad = (df["high"] < df[["open", "close"]].max(axis=1)) | (df["low"] > df[["open", "close"]].min(axis=1))
    if bad.any():
        raise ValueError(f"{int(bad.sum())} bars have high/low inconsistent with open/close")
    if (df["spread"] < 0).any():
        raise ValueError("negative spread found")
    return df[COLUMNS]


# ---------------------------------------------------------------------------
# Resample
# ---------------------------------------------------------------------------
def resample(m1: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Resample M1 bars to `tf` (e.g. '15min', '30min', '1h').

    Bars are labelled by their OPEN time. `spread` is the spread at the bar's open,
    because all fills happen at the next bar's open. Empty periods (weekends, breaks)
    are dropped, never forward-filled.
    """
    agg = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "spread": "first",
        "tick_volume": "sum",
    }
    out = m1.resample(tf, label="left", closed="left").agg(agg)
    return out.dropna(subset=["open"])


def save_parquet(df: pd.DataFrame, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)


def load_parquet(path: str | Path) -> pd.DataFrame:
    return pd.read_parquet(path)
