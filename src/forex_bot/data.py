"""Load the yearly 10-second bid/ask files and resample them to any timeframe.

Every frame, 10-second or resampled, has the same columns. The index is the bar's OPEN time (UTC):
    bid_open, bid_high, bid_low, bid_close, bid_volume
    ask_open, ask_high, ask_low, ask_close, ask_volume
    spread_open, spread_close : ask - bid at the bar's first and last quote, in $

A bar is only known once it has closed, at index + timeframe. Periods without quotes
(weekends, holidays, the daily break) have no bar; nothing is ever filled in.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from pyarrow import csv

AGG = {
    f"{side}_{field}": how
    for side in ("bid", "ask")
    for field, how in [("open", "first"), ("high", "max"), ("low", "min"), ("close", "last"), ("volume", "sum")]
} | {"spread_open": "first", "spread_close": "last"}
COLUMNS = list(AGG)

S10 = pd.Timedelta("10s")
DAY = pd.Timedelta("1D")


def load_config(path: str | Path) -> dict[str, Any]:
    cfg: dict[str, Any] = yaml.safe_load(Path(path).read_text())
    return cfg


def bar_times(bars: pd.DataFrame) -> pd.DatetimeIndex:
    """The bars' open times. Stops if they are not UTC, so no other timezone gets in unnoticed."""
    times = bars.index
    if not isinstance(times, pd.DatetimeIndex) or str(times.tz) != "UTC":
        raise ValueError("bars must be indexed by UTC time")
    return times


# ---------------------------------------------------------------------------
# 10-second bars
# ---------------------------------------------------------------------------
def load_s10(data_dir: str | Path, year: int, symbol: str = "XAUUSD") -> pd.DataFrame:
    """One year of 10-second bars. Stops on bad data instead of repairing it."""
    path = Path(data_dir).expanduser() / f"{symbol}_{year}_S10.csv"
    df: pd.DataFrame = csv.read_csv(path).to_pandas()
    if list(df.columns) != ["time_utc", *COLUMNS]:
        raise ValueError(f"{path.name}: unexpected columns {list(df.columns)}")
    df = df.set_index(pd.DatetimeIndex(df.pop("time_utc"), name="time_utc").tz_localize("UTC"))
    _check(df, year, path.name)
    return df


def _check(df: pd.DataFrame, year: int, name: str) -> None:
    times = bar_times(df)

    def stop_if(bad: np.ndarray, what: str) -> None:
        if bad.any():
            raise ValueError(f"{name}: {int(bad.sum())} bars with {what}, first at {times[int(bad.argmax())]}")

    if df.empty:
        raise ValueError(f"{name}: no bars")
    stop_if(df.isna().any(axis=1).to_numpy(), "missing values")
    stop_if(times.year != year, f"a time outside {year}")
    stop_if(times != times.floor(S10), "a time off the 10-second grid")
    stop_if(np.r_[False, np.diff(times.asi8) <= 0], "a duplicate or out-of-order time")
    for side in ("bid", "ask"):
        open_, high, low, close = (df[f"{side}_{f}"].to_numpy() for f in ("open", "high", "low", "close"))
        stop_if(low <= 0, f"{side} price <= 0")
        stop_if(
            (high < np.maximum(open_, close)) | (low > np.minimum(open_, close)),
            f"{side} high/low not containing open/close",
        )
    for f in ("open", "close"):
        spread = (df[f"ask_{f}"] - df[f"bid_{f}"]).to_numpy()
        stop_if(spread < 0, f"ask below bid at the {f}")
        stop_if(np.abs(spread - df[f"spread_{f}"].to_numpy()) > 0.0015, f"spread_{f} not equal to ask - bid")


# ---------------------------------------------------------------------------
# Resampling
# ---------------------------------------------------------------------------
def trading_day(times: pd.DatetimeIndex, day_roll_hour: int = 22) -> pd.DatetimeIndex:
    """The opening time of the trading day each time falls in: Monday 22:00 is the start of Tuesday's."""
    roll = pd.Timedelta(hours=day_roll_hour)
    return (times - roll).floor(DAY) + roll


def resample(bars: pd.DataFrame, tf: str, day_roll_hour: int = 22) -> pd.DataFrame:
    """Combine bars into `tf` bars: '5min', '15min', '30min', '1h', '4h', '1D', ...

    Intraday bars are counted from 00:00 UTC. Daily bars run from `day_roll_hour` to
    `day_roll_hour` UTC, so the bar labelled Monday 22:00 is Tuesday's trading day.
    """
    step = pd.Timedelta(tf)
    if step < S10 or step > DAY or step % S10 or DAY % step:
        raise ValueError(f"{tf}: a timeframe must be a multiple of 10 s that divides a day evenly")
    times = bar_times(bars)
    # One group per bar that has quotes, so empty periods never appear at all.
    group = trading_day(times, day_roll_hour) if step == DAY else times.floor(step)
    return bars.groupby(group).agg(AGG).rename_axis("time_utc")


def load_bars(
    data_dir: str | Path, years: Iterable[int], tf: str, symbol: str = "XAUUSD", day_roll_hour: int = 22
) -> pd.DataFrame:
    """`tf` bars for several years, read one file at a time to keep memory low."""
    years = sorted(set(years))
    if not years:
        raise ValueError("no years given")
    parts = [resample(load_s10(data_dir, y, symbol), tf, day_roll_hour) for y in years]
    # Again on the joined parts: a daily bar can start on 31 Dec and end on 1 Jan.
    return resample(pd.concat(parts), tf, day_roll_hour)


def load_split(cfg: dict[str, Any], splits: str | Iterable[str], tf: str | None = None) -> pd.DataFrame:
    """Bars for the named split(s) in the config: 'dev', 'validation', 'holdout'.

    Nothing loads the holdout unless it is named: it is run ONCE, at the end.
    """
    names = [splits] if isinstance(splits, str) else list(splits)
    spans = [tuple(pd.Timestamp(d, tz="UTC") for d in cfg["splits"][n]) for n in names]
    years = {y for start, end in spans for y in range(start.year, end.year + 1)}
    bars = load_bars(cfg["data"]["dir"], years, tf or cfg["timeframe"], cfg["symbol"], cfg["sr"]["day_roll_utc_hour"])
    keep = np.zeros(len(bars), dtype=bool)
    for start, end in spans:
        keep |= (bars.index >= start) & (bars.index < end + DAY)
    return bars[keep]


def side(bars: pd.DataFrame, which: str) -> pd.DataFrame:
    """The 'bid' or 'ask' half as plain open/high/low/close, the shape the indicators expect."""
    if which not in ("bid", "ask"):
        raise ValueError(f"side must be 'bid' or 'ask', not {which!r}")
    fields = ["open", "high", "low", "close"]
    return bars[[f"{which}_{f}" for f in fields]].set_axis(fields, axis=1)
