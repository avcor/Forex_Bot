"""Pattern detection for RSI 2 Hills. Works on bid bars and their RSI, both calculated on the full history."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd

from forex_bot import indicators
from forex_bot.data import bar_times, trading_day
from forex_bot.indicators import pivots, prev_day_levels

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
    max_gap: int = 24,
    reset: float = 50,
    peak_buf: float = 1,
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
        small_hill   : either hill's peak RSI didn't reach `ob + peak_buf` (`os - peak_buf` for a long).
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
    is_small = (sign * found["peak_rsi"] < level + peak_buf).tolist()
    flipped_rsi = sign * rsi.to_numpy(float)

    known_on, hill2_rows, outcomes = [], [], []
    for i in range(1, len(found)):
        between = flipped_rsi[ended_on[i - 1] : first_bar[i]]
        if first_bar[i] - ended_on[i - 1] > max_gap:
            outcome, bar = "max_gap", ended_on[i]
        elif (between < reset_level).any():
            outcome, bar = "reset", ended_on[i]
        elif is_small[i - 1] or is_small[i]:
            outcome, bar = "small_hill", ended_on[i]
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


def sr_filter(
    bars: pd.DataFrame,
    setups: pd.DataFrame,
    atr: pd.Series,
    side: Side,
    enabled: bool = True,
    pivot_k: int = 5,
    lookback: int = 200,
    merge_atr: float = 1,
    tol_atr: float = 1,
    prev_day: bool = True,
    day_roll_hour: int = 22,
) -> pd.DataFrame:
    """The setups from `two_hill_setups`, with the resistance line each signal was near (support for a long).

    Only signals are checked, on the signal bar, using what was known when it closed. Hill 2's high (low
    for a long) must be within `tol_atr` x the signal bar's ATR of a line from `known_levels`, above or
    below it. Only a line with at least one resistance in it counts (support for a long).

    The nearest line is kept; on a tie, the lowest. With the filter `enabled`, a signal with no line near
    enough becomes outcome `sr`. Switched off, every signal stays a signal, and the line is still recorded
    where there is one.

    Columns added, empty where no line was kept:
        sr_price     : the line. Its swings and previous-day levels are the `known_levels` rows with this line
        sr_confirmed : the open time of the bar from which every level in the line was known
    """
    if side not in ("short", "long"):
        raise ValueError(f"side must be 'short' or 'long', not {side!r}")
    if not (atr.index.equals(bars.index) and setups.index.equals(bars.index)):
        raise ValueError("setups and atr must be on the same bars, in the same order")
    out = setups.copy()
    signals = out[(out["outcome"] == "signal").fillna(False).to_numpy(bool)]
    at = pd.DatetimeIndex(signals.index)
    levels = known_levels(
        bars, at, pd.DatetimeIndex(signals["hill2_start"]), atr, pivot_k, lookback, merge_atr, prev_day, day_roll_hour
    )
    kind = "resistance" if side == "short" else "support"
    lines = levels.loc[levels["kind"] == kind, ["at", "line", "line_confirmed"]].drop_duplicates()
    distance = (lines["line"] - lines["at"].map(signals["hill2_peak_price"])).abs()
    # no ATR yet compares False: nothing is near
    near = lines.assign(distance=distance)[distance <= tol_atr * lines["at"].map(atr)]
    nearest = near.sort_values(["at", "distance", "line"]).drop_duplicates("at").set_index("at")
    if enabled:
        out.loc[at.difference(pd.DatetimeIndex(nearest.index)), "outcome"] = "sr"
    kept = nearest[["line", "line_confirmed"]].set_axis(["sr_price", "sr_confirmed"], axis=1)
    return pd.concat([out, kept.reindex(bars.index)], axis=1)


def merge_levels(prices: np.ndarray, width: float) -> np.ndarray:
    """The line each price belongs to, once prices close together are merged into one line at their average.

    The two closest lines merge first (on a tie, the lowest two), and this repeats until every two lines are
    more than `width` apart. A line's price is the average of all the prices in it.
    With no width yet (NaN), nothing merges.
    """
    order = np.argsort(prices, kind="stable")
    lines = [[price] for price in prices[order].tolist()]
    while len(lines) > 1:
        gaps = np.diff([np.mean(line) for line in lines])
        closest = int(gaps.argmin())
        if not gaps[closest] <= width:
            break
        lines[closest] += lines.pop(closest + 1)
    merged = np.empty(len(prices))
    merged[order] = [np.mean(line) for line in lines for _ in line]
    return merged


def known_levels(
    bars: pd.DataFrame,
    at: pd.DatetimeIndex,
    hill2_start: pd.DatetimeIndex,
    atr: pd.Series,
    pivot_k: int = 5,
    lookback: int = 200,
    merge_atr: float = 1,
    prev_day: bool = True,
    day_roll_hour: int = 22,
) -> pd.DataFrame:
    """Every resistance and support known at the close of each bar in `at`, and the line each one is part of.

    Resistance is a swing high or the previous day's high; support is a swing low or the previous day's low:
        swing     : from `pivots`, confirmed by `pivot_k` bars on each side by that bar. Its bar must be one of
                    the last `lookback` bars up to that bar, and before the setup's `hill2_start` (one for each
                    bar in `at`), so hill 2's own top never counts
        prev_day  : the high and low of the last finished trading day, if `prev_day`; days roll at
                    `day_roll_hour` UTC. Used even when hill 2 made it
    Levels within `merge_atr` x that bar's ATR are merged into one line, resistance and support together, as
    `merge_levels` describes. The lines are what the S/R filter uses.

    One row per level, in the order of `at`, resistance before support, swings (in the order they were
    known) before the previous day's:
        at             : the bar it was known at
        kind           : resistance or support
        source         : swing or prev_day
        price          : the level
        swing_time     : the open time of the swing bar (empty for prev_day)
        confirmed      : the open time of the bar from which the level was known: the bar that confirmed the
                         swing, or the first bar of the trading day
        line           : the price of the merged line it is part of
        line_confirmed : the open time of the bar from which every level in that line was known
    """
    times = bar_times(bars)
    rows_at, hill2_first = times.get_indexer(at), times.get_indexer(hill2_start)
    if (rows_at < 0).any() or (hill2_first < 0).any():
        raise ValueError("every time in `at` and `hill2_start` must be one of the bars")
    swings = pivots(bars, pivot_k)
    previous = prev_day_levels(bars, day_roll_hour)
    day = trading_day(times, day_roll_hour)
    day_opened = pd.Series(times, index=times).groupby(day).transform("first").to_numpy()
    kinds = (("resistance", "high"), ("support", "low"))
    confirmed_on = {name: np.flatnonzero(swings[name].notna().to_numpy()) for _, name in kinds}
    merge_width = merge_atr * atr.to_numpy(float)

    rows: list[tuple[Any, ...]] = []
    for bar, first in zip(rows_at.tolist(), hill2_first.tolist(), strict=True):
        found: list[tuple[Any, ...]] = []
        for kind, name in kinds:
            c = confirmed_on[name]
            c = c[(c <= bar) & (c - pivot_k > bar - lookback) & (c - pivot_k < first)]
            for confirmed in c.tolist():
                price = swings[name].iloc[confirmed]
                found.append((times[bar], kind, "swing", price, times[confirmed - pivot_k], times[confirmed]))
            price = previous[f"prev_{name}"].iloc[bar]
            if prev_day and not np.isnan(price):
                found.append((times[bar], kind, "prev_day", price, pd.NaT, day_opened[bar]))
        lines = merge_levels(np.array([level[3] for level in found], dtype=float), merge_width[bar])
        rows += [(*level, line) for level, line in zip(found, lines.tolist(), strict=True)]
    columns = ["at", "kind", "source", "price", "swing_time", "confirmed", "line"]
    out = pd.DataFrame(rows, columns=columns).astype({"kind": str, "source": str, "price": float, "line": float})
    for column in ("at", "swing_time", "confirmed"):
        out[column] = pd.to_datetime(out[column], utc=True).dt.as_unit(times.unit)
    return out.assign(line_confirmed=out.groupby(["at", "line"])["confirmed"].transform("max"))


def setup_record(bars: pd.DataFrame, cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The annotation record of every setup on both sides, from bid bars and the strategy config.

    RSI and ATR are calculated here, on all of `bars`, never on a window around a setup.

    setups: one row per setup, in the order they were known, shorts before longs on the same bar:
        setup_id         : side and the time it was known, e.g. short-2024-01-10T03:30
        side, outcome    : as `two_hill_setups` and `sr_filter` give them
        known_at         : the bar where the outcome was known; a chart of the setup ends here
        trigger          : the bar whose RSI close gave the entry signal (signal and sr only)
        hill1_*, hill2_* : the two hills, as `hills` gives them
        sr_*             : the S/R line the signal was near, as `sr_filter` gives it
    levels: every resistance and support known at each setup's known_at and the line it is part of, as
        `known_levels` gives them, with the setup_id in place of `at`
    """
    pattern, sr = cfg["pattern"], cfg["sr"]
    rsi = indicators.rsi(bars["close"], cfg["indicators"]["rsi_len"])
    atr = indicators.atr(bars, cfg["indicators"]["atr_len"])
    per_side, levels_per_side = [], []
    for side in ("short", "long"):
        found = two_hill_setups(
            bars,
            rsi,
            side,
            ob=pattern["ob"],
            os=pattern["os"],
            max_gap=pattern["max_gap"],
            reset=pattern["reset"],
            peak_buf=pattern["peak_buf"],
            entry_buf=pattern["entry_buf"],
            entry_window=pattern["entry_window"],
        )
        found = sr_filter(
            bars,
            found,
            atr,
            side,
            enabled=sr["enabled"],
            pivot_k=sr["pivot_k"],
            lookback=sr["lookback"],
            merge_atr=sr["merge_atr"],
            tol_atr=sr["tol_atr"],
            prev_day=sr["prev_day_levels"],
            day_roll_hour=sr["day_roll_utc_hour"],
        )
        found = found.dropna(subset=["outcome"]).rename_axis("known_at").reset_index()
        found.insert(0, "side", side)
        per_side.append(found)
        levels = known_levels(
            bars,
            pd.DatetimeIndex(found["known_at"]),
            pd.DatetimeIndex(found["hill2_start"]),
            atr,
            pivot_k=sr["pivot_k"],
            lookback=sr["lookback"],
            merge_atr=sr["merge_atr"],
            prev_day=sr["prev_day_levels"],
            day_roll_hour=sr["day_roll_utc_hour"],
        )
        levels_per_side.append(levels.assign(side=side))
    setups = pd.concat(per_side, ignore_index=True)
    setups["side"] = setups["side"].astype(str)
    # stable, so on a bar where both sides settle (RSI would need to jump from one side to the other) shorts stay first
    setups = setups.sort_values("known_at", kind="stable", ignore_index=True)
    setups.insert(0, "setup_id", setups["side"] + "-" + setups["known_at"].dt.strftime("%Y-%m-%dT%H:%M"))
    setups["trigger"] = setups["known_at"].where(setups["outcome"].isin(["signal", "sr"]))
    first = ["setup_id", "side", "outcome", "known_at", "trigger"]
    setups = setups[first + [c for c in setups.columns if c not in first]]

    levels = setups[["setup_id", "side", "known_at"]].merge(
        pd.concat(levels_per_side, ignore_index=True), left_on=["side", "known_at"], right_on=["side", "at"]
    )
    return setups, levels.drop(columns=["side", "known_at", "at"])
