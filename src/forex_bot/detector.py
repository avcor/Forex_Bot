"""Pattern detection for RSI 2 Hills. Works on bid bars and their RSI, both calculated on the full history."""

from __future__ import annotations

from typing import Literal

import pandas as pd

from forex_bot.data import bar_times

Side = Literal["short", "long"]


def hills(bars: pd.DataFrame, rsi: pd.Series, side: Side, ob: float = 70, os: float = 30) -> pd.DataFrame:
    """Every finished RSI hill, each on the row of the bar that ended it.

    A short hill is an unbroken run of bars with RSI above `ob`; a long hill is the mirror, below `os`.
    RSI exactly at the level is outside, and so is a bar with no RSI yet. Bars are counted, not hours,
    so a hill runs on across a weekend. `bars` are bid open/high/low/close and `rsi` is their RSI.

    A hill is known only when a bar closes with RSI back at or through the level, so it is stored on
    that bar's row. A hill still running at the last bar is not finished and not reported.

    Columns, empty where the bar ended no hill:
        start, end : the open times of the hill's first and last bar
        peak_rsi   : the highest RSI in the hill (the lowest for a long)
        peak_price : the highest high in the hill (the lowest low for a long)
    """
    if side not in ("short", "long"):
        raise ValueError(f"side must be 'short' or 'long', not {side!r}")
    if not rsi.index.equals(bars.index):
        raise ValueError("rsi must be on the same bars, in the same order")
    times = pd.Series(bar_times(bars), index=bars.index)
    # a long hill is a short hill upside down
    sign, level, extreme = (1, ob, "high") if side == "short" else (-1, os, "low")
    inside = sign * rsi > sign * level  # no RSI yet compares False
    hill_number = inside.ne(inside.shift(fill_value=False)).cumsum().where(inside)
    per_hill = (
        pd.DataFrame({"start": times, "end": times, "peak_rsi": sign * rsi, "peak_price": sign * bars[extreme]})
        .groupby(hill_number)
        .agg({"start": "first", "end": "last", "peak_rsi": "max", "peak_price": "max"})
    )
    per_hill[["peak_rsi", "peak_price"]] *= sign
    ended = inside.shift(fill_value=False) & ~inside
    return per_hill.reindex(hill_number.shift().where(ended)).set_axis(bars.index)
