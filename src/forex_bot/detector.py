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


def two_hill_setups(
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
    """Every pair of hills in a row, with its outcome, each on the row of the bar where the outcome is known.

    A hill ends on the first bar that closes back at or through the level. Each hill pairs with the one
    before it, so a third hill makes a pattern with hill 2. The outcome is the first of these that applies:
        max_gap      : hill 2 started more than `max_gap` bars after the bar that ended hill 1, so more than
                       `max_gap` bars lie between them. Known when hill 2 ends
        reset        : a bar between the hills closed below `reset` (above 100 - `reset` for a long).
                       Known when hill 2 ends
        signal       : the first close with RSI at or below `ob - entry_buf` (at or above `os + entry_buf`
                       for a long), from the bar that ended hill 2 to `entry_window` bars after it. Known at
                       that close; the trade opens on the next bar
        third_hill   : RSI went back through the level before a signal, starting a hill that pairs with
                       hill 2 instead. Known when that hill starts
        entry_window : the window passed with no signal. Known at the close of its last bar
    A pair whose outcome isn't known by the last bar is not reported.

    Columns, empty where the bar settled no pair: outcome, then hill1_start, hill1_end, hill1_peak_rsi,
    hill1_peak_price and the same for hill2, as `hills` describes them.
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

    known_on, hill2_rows, outcomes = [], [], []
    for i in range(1, len(found)):
        between = flipped_rsi[ended_on[i - 1] : first_bar[i]]
        if first_bar[i] - ended_on[i - 1] > max_gap:
            outcome, bar = "max_gap", ended_on[i]
        elif (between < reset_level).any():
            outcome, bar = "reset", ended_on[i]
        else:
            window_end = ended_on[i] + entry_window
            outcome, bar = "entry_window", window_end
            for bar_in_window in range(ended_on[i], min(window_end + 1, len(bars))):
                if flipped_rsi[bar_in_window] > level:
                    outcome, bar = "third_hill", bar_in_window
                    break
                if flipped_rsi[bar_in_window] <= trigger:
                    outcome, bar = "signal", bar_in_window
                    break
            if bar >= len(bars):
                continue  # the window is still open
        known_on.append(bar)
        hill2_rows.append(i)
        outcomes.append(outcome)

    at = bars.index[known_on]
    outcome_column = pd.Series(outcomes, index=at, dtype=str, name="outcome")
    hill1 = found.iloc[[i - 1 for i in hill2_rows]].add_prefix("hill1_").set_axis(at)
    hill2 = found.iloc[hill2_rows].add_prefix("hill2_").set_axis(at)
    setups = pd.concat([outcome_column, hill1, hill2], axis=1)
    # every pair settles on a different bar (a later pair's hill 2 ends after an earlier pair settles)
    if not setups.index.is_unique:
        raise AssertionError("two hill pairs settled on the same bar")
    return setups.reindex(bars.index)
