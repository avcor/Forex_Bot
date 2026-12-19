"""Build the yearly 10-second bid/ask files from JForex's cached Dukascopy ticks.

Usage:
    uv run python scripts/build_from_jforex_ticks.py CACHE_DIR OUT_DIR [--end YYYY-MM-DD]
    CACHE_DIR = .../JForex4 Platform/.cache/XAUUSD
    -> OUT_DIR/XAUUSD_<year>_S10.csv  (time_utc, bid, ask, volumes, spread)
    --end is the last UTC day to include.

Cache layout: <year>/<month, 0-based>/<day>/<hour>h_ticks.bi5, all UTC.
Despite the .bi5 name, the cached files are NOT compressed. Each tick is 20 bytes,
big-endian: int32 ms since the hour started, int32 ask, int32 bid (price x 1000),
float32 ask volume, float32 bid volume. An empty file means no quotes that hour.

A bar exists only if at least one tick fell inside it; quiet periods are not padded.
The build stops on a malformed file, a tick out of time order, a price <= 0 or ask < bid,
so nothing is ever repaired silently.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from pyarrow import csv

from forex_bot.data import bar_times

TICK = np.dtype([("ms", ">i4"), ("ask", ">i4"), ("bid", ">i4"), ("ask_volume", ">f4"), ("bid_volume", ">f4")])
HOUR_MS, BAR_MS, PRICE_SCALE = 3_600_000, 10_000, 1000.0


def read_ticks(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    if len(raw) % TICK.itemsize:
        raise ValueError(f"{path}: {len(raw)} bytes is not a whole number of ticks")
    t = np.frombuffer(raw, dtype=TICK)
    if len(t) == 0:
        return t
    ms = t["ms"].astype(np.int64)
    if ms[0] < 0 or ms[-1] >= HOUR_MS or (np.diff(ms) < 0).any():
        raise ValueError(f"{path}: tick times out of order or outside the hour")
    if (t["bid"] <= 0).any() or (t["ask"] < t["bid"]).any():
        raise ValueError(f"{path}: price <= 0 or ask below bid")
    return t


def hour_bars(path: Path, hour: pd.Timestamp) -> pd.DataFrame | None:
    t = read_ticks(path)
    if len(t) == 0:
        return None
    slot = t["ms"].astype(np.int64) // BAR_MS
    first = np.flatnonzero(np.r_[True, np.diff(slot) > 0])
    last = np.r_[first[1:], len(t)] - 1
    out = {}
    for side in ("bid", "ask"):
        p = t[side].astype(np.int64)
        out[f"{side}_open"] = p[first] / PRICE_SCALE
        out[f"{side}_high"] = np.maximum.reduceat(p, first) / PRICE_SCALE
        out[f"{side}_low"] = np.minimum.reduceat(p, first) / PRICE_SCALE
        out[f"{side}_close"] = p[last] / PRICE_SCALE
        out[f"{side}_volume"] = np.add.reduceat(t[f"{side}_volume"].astype(np.float64), first)
    idx = hour + pd.to_timedelta(slot[first] * BAR_MS, unit="ms")
    return pd.DataFrame(out, index=pd.DatetimeIndex(idx, name="time_utc").as_unit("us"))


def write_csv(s10: pd.DataFrame, path: Path) -> None:
    out = s10.copy()
    for col in out.columns:
        if col.endswith("_volume"):  # 6 significant digits: ticks store volume as float32
            v = out[col].to_numpy()
            out[col] = [float(f"{x:.6g}") for x in v]
        else:
            out[col] = out[col].round(3)
    out.index = bar_times(out).tz_convert(None).as_unit("s")  # written as plain "YYYY-MM-DD HH:MM:SS", UTC
    table = pa.Table.from_pandas(out.reset_index(), preserve_index=False)
    csv.write_csv(table, path, csv.WriteOptions(quoting_style="none"))


def build_year(cache: Path, out: Path, year: int, end: pd.Timestamp | None) -> str:
    parts = []
    for path in sorted((cache / str(year)).glob("[0-9][0-9]/[0-9][0-9]/[0-9][0-9]h_ticks.bi5")):
        month, day = int(path.parts[-3]) + 1, int(path.parts[-2])
        hour = pd.Timestamp(year, month, day, int(path.name[:2]), tz="UTC")
        if end is not None and hour.normalize() > end:
            continue
        bars = hour_bars(path, hour)
        if bars is not None:
            parts.append(bars)
    s10 = pd.concat(parts)
    s10["spread_open"] = s10["ask_open"] - s10["bid_open"]
    s10["spread_close"] = s10["ask_close"] - s10["bid_close"]
    if not (s10.index.is_unique and s10.index.is_monotonic_increasing):
        raise ValueError(f"{year}: bars not unique and sorted")
    write_csv(s10, out / f"XAUUSD_{year}_S10.csv")
    return f"{year}: {len(s10):,} bars, {s10.index[0]} -> {s10.index[-1]}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cache", type=lambda s: Path(s).expanduser())
    ap.add_argument("out", type=lambda s: Path(s).expanduser())
    ap.add_argument("--end", type=lambda s: pd.Timestamp(s, tz="UTC"))
    a = ap.parse_args()
    years = sorted(int(p.name) for p in a.cache.iterdir() if p.name.isdigit())
    if not years:
        raise SystemExit(f"no year folders in {a.cache}")
    a.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as ex:
        for f in [ex.submit(build_year, a.cache, a.out, y, a.end) for y in years]:
            print(f.result(), flush=True)


if __name__ == "__main__":
    main()
