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


def two_hill_signals(
    bars: pd.DataFrame,
    rsi: pd.Series,
    side: Side,
    ob: float = 70,
    os: float = 30,
    max_gap: int = 20,
    reset: float = 50,
    entry_buf: float = 2,
    entry_window: int = 3,
) -> pd.DataFrame:
    """Every entry signal from two RSI hills, each on the row of the signal bar. The trade opens on the next bar.

    A hill ends on the first bar that closes back at or through the level. Hill 2 must start at most
    `max_gap` bars after the bar that ended hill 1, so at most `max_gap` bars lie between them, and none
    of those may close below `reset` (above 100 - `reset` for a long). Each hill pairs with the one
    before it, so a third hill makes a pattern with hill 2.

    The signal is the first close with RSI at or below `ob - entry_buf` (at or above `os + entry_buf` for
    a long), from the bar that ended hill 2 to `entry_window` bars after it. If RSI goes back through
    the level first, that is a new hill, and the signal belongs to it and hill 2.

    Columns, empty where the bar gave no signal: hill1_start, hill1_end, hill1_peak_rsi, hill1_peak_price
    and the same for hill2, as `hills` describes them.
    """
    found = hills(bars, rsi, side, ob, os).dropna()
    first_bar = bars.index.get_indexer(pd.Index(found["start"]))
    ended_on = bars.index.get_indexer(found.index)
    # a long is a short upside down
    sign = 1 if side == "short" else -1
    level, reset_level, trigger = (
        (ob, reset, ob - entry_buf) if side == "short" else (-os, -(100 - reset), -(os + entry_buf))
    )
    flipped_rsi = sign * rsi.to_numpy(float)

    signal_bars, hill2_rows = [], []
    for i in range(1, len(found)):
        between = flipped_rsi[ended_on[i - 1] : first_bar[i]]
        if first_bar[i] - ended_on[i - 1] > max_gap or (between < reset_level).any():
            continue
        for bar in range(ended_on[i], min(ended_on[i] + entry_window + 1, len(bars))):
            if flipped_rsi[bar] > level:
                break
            if flipped_rsi[bar] <= trigger:
                signal_bars.append(bar)
                hill2_rows.append(i)
                break

    at = bars.index[signal_bars]
    hill1 = found.iloc[[i - 1 for i in hill2_rows]].add_prefix("hill1_").set_axis(at)
    hill2 = found.iloc[hill2_rows].add_prefix("hill2_").set_axis(at)
    return pd.concat([hill1, hill2], axis=1).reindex(bars.index)
