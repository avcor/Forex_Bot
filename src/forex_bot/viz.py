"""Charts drawn from the annotation record (`detector.setup_record`). They show what the bot recorded, nothing else."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from forex_bot.data import bar_times, side, trading_day

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
RESISTANCE, SUPPORT, LINE, HILL, ASK = "#e34948", "#2a78d6", "#0b7a4b", "#f2a600", "#9c9c9c"

MIN_WIDTH, WIDTH_PER_BAR, HEIGHT = 20.0, 0.09, 12.0  # inches; long charts get wider, so candles stay readable
BARS_BEFORE_HILL1 = 10  # so a chart never starts inside hill 1


def blind_sample(setups: pd.DataFrame, detections: int, rejected: int, rng: np.random.Generator) -> pd.DataFrame:
    """Random setups for blind labelling, in random order, so the order doesn't show which ones the bot accepted.

    A detection is a setup with outcome `signal`; a rejected one has any other outcome.
    """
    is_signal = setups["outcome"] == "signal"
    parts = []
    for name, group, count in (
        ("detections", setups[is_signal], detections),
        ("rejected", setups[~is_signal], rejected),
    ):
        if len(group) < count:
            raise ValueError(f"{count} {name} wanted, but the record has only {len(group)}")
        parts.append(group.sample(count, random_state=rng))
    return pd.concat(parts).sample(frac=1, random_state=rng).reset_index(drop=True)


def blind_chart(
    bars: pd.DataFrame, rsi: pd.Series, setup: pd.Series, levels: pd.DataFrame, cfg: dict[str, Any], name: str
) -> Figure:
    """One setup as it looked when its outcome was known: price above, RSI below, no later candle.

    `bars` have bid and ask columns, as `data.load_split` gives them. `rsi` is of the bid closes, calculated
    on the full history. `setup` is one row of the record and `levels` are that setup's rows.

    The last candle is `known_at`: for a signal, the bar whose close gave it, just before the trade would open.
    The chart goes back far enough to check every level by eye: the whole `sr.lookback` and the previous day.
    Candles are bid. Triangles and diamonds are the levels; a merged line is solid from the bar where all its
    levels were known, and dotted back to the first of them.
    Whether the bot accepted the setup, and which line it used, is left out on purpose: that is the answer
    the labels are compared with.
    """
    if not rsi.index.equals(bars.index):
        raise ValueError("rsi must be on the same bars, in the same order")
    if not (levels["setup_id"] == setup["setup_id"]).all():
        raise ValueError(f"levels of another setup given for {setup['setup_id']}")
    last = _row(bar_times(bars), setup["known_at"])
    # cut before anything is drawn or measured, so not even the price scale can hint at what came next
    seen = bars.iloc[: last + 1]
    first = _first_bar(bar_times(seen), setup, levels, cfg)
    seen, seen_rsi = seen.iloc[first:], rsi.iloc[first : last + 1]
    times = bar_times(seen)

    figure = Figure(
        figsize=(max(MIN_WIDTH, WIDTH_PER_BAR * len(seen)), HEIGHT), layout="constrained", facecolor="white"
    )
    price_axes, rsi_axes = figure.subplots(2, 1, sharex=True, height_ratios=[3, 1])
    _draw_candles(price_axes, seen)
    _draw_levels(price_axes, times, levels)
    _draw_rsi(rsi_axes, seen_rsi, setup["side"], cfg)
    for axes in (price_axes, rsi_axes):
        _draw_hills(axes, times, setup)
        _draw_time_axis(axes, times, cfg["sr"]["day_roll_utc_hour"])
    rsi_axes.set_xlabel("UTC. Vertical lines: a new trading day", color=MUTED)
    spread = seen["spread_close"].iloc[-1]
    price_axes.set_title(
        f"{name}   {cfg['symbol']} {cfg['timeframe']}, {setup['side']}   spread at the last close ${spread:.2f}",
        loc="left",
        color=INK,
        fontsize=14,
    )
    return figure


def _row(times: pd.DatetimeIndex, time: pd.Timestamp) -> int:
    """The row of the bar that opened at `time`."""
    row = int(times.get_indexer(pd.DatetimeIndex([time]))[0])
    if row < 0:
        raise ValueError(f"no bar at {time}")
    return row


def _first_bar(times: pd.DatetimeIndex, setup: pd.Series, levels: pd.DataFrame, cfg: dict[str, Any]) -> int:
    """The row the chart starts on; `times` end at the chart's last bar."""
    sr = cfg["sr"]
    starts = [
        _row(times, setup["hill1_start"]) - BARS_BEFORE_HILL1,
        len(times) - sr["lookback"] - sr["pivot_k"],  # the oldest swing, with the bars on its left that confirm it
    ]
    if (levels["source"] == "prev_day").any():
        day = trading_day(times, sr["day_roll_utc_hour"])
        previous = day[day < day[-1]][-1]
        starts.append(int(np.argmax(day == previous)))
    return max(0, min(starts))


def _draw_candles(axes: Axes, seen: pd.DataFrame) -> None:
    x = np.arange(len(seen))
    ask = side(seen, "ask")
    for field in ("high", "low"):
        axes.step(x, ask[field], where="mid", color=ASK, linewidth=0.6, alpha=0.6, zorder=1)
    bid = side(seen, "bid")
    axes.vlines(x, bid["low"], bid["high"], color=INK, linewidth=0.8, zorder=2)
    rising = (bid["close"] >= bid["open"]).to_numpy()
    axes.bar(
        x,
        (bid["close"] - bid["open"]).abs(),
        bottom=bid[["open", "close"]].min(axis=1),
        width=0.7,
        color=np.where(rising, "white", INK).tolist(),
        edgecolor=INK,
        linewidth=0.8,
        zorder=3,
    )
    # a bar's zero baseline must not decide the scale
    low, high = bid["low"].min(), ask["high"].max()
    margin = 0.04 * (high - low)
    axes.set_ylim(low - margin, high + margin)
    axes.set_ylabel("Price, $", color=MUTED)


def _draw_levels(axes: Axes, times: pd.DatetimeIndex, levels: pd.DataFrame) -> None:
    end = len(times) - 0.5
    markers = {"resistance": ("v", RESISTANCE), "support": ("^", SUPPORT)}
    for _, merged in levels.groupby("line"):
        price = merged["line"].iloc[0]
        started = []
        for level in merged.to_dict("records"):
            marker, color = markers[level["kind"]]
            swing = level["source"] == "swing"
            started.append(_row(times, level["swing_time"] if swing else level["confirmed"]))
            marker = marker if swing else "D"
            axes.plot(started[-1], level["price"], marker=marker, color=color, markersize=7, zorder=5)
        confirmed = _row(times, merged["line_confirmed"].iloc[0])
        axes.hlines(price, min(started), confirmed, color=LINE, linewidth=1, linestyle="dotted", zorder=4)
        axes.hlines(price, confirmed, end, color=LINE, linewidth=2, zorder=4)
    axes.legend(
        handles=[
            Line2D([], [], color=LINE, linewidth=2, label="S/R line: the average of the levels merged into it"),
            Line2D([], [], color=LINE, linewidth=1, linestyle="dotted", label="Before all its levels were known"),
            Line2D([], [], color=RESISTANCE, marker="v", linestyle="none", label="Swing high"),
            Line2D([], [], color=SUPPORT, marker="^", linestyle="none", label="Swing low"),
            Line2D([], [], color=RESISTANCE, marker="D", linestyle="none", label="Previous day's high"),
            Line2D([], [], color=SUPPORT, marker="D", linestyle="none", label="Previous day's low"),
            Patch(color=HILL, alpha=0.25, label="Hills 1 and 2"),
            Line2D([], [], color=ASK, linewidth=0.8, label="Ask high and low (candles are bid)"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.01),
        ncols=8,
        frameon=False,
        labelcolor=MUTED,
    )


def _draw_rsi(axes: Axes, seen_rsi: pd.Series, setup_side: str, cfg: dict[str, Any]) -> None:
    pattern, rsi_exit = cfg["pattern"], cfg["exits"]["rsi_exit"]
    if setup_side == "short":
        trigger, others = pattern["ob"] - pattern["entry_buf"], [pattern["ob"], pattern["reset"], rsi_exit]
    else:
        trigger = pattern["os"] + pattern["entry_buf"]
        others = [pattern["os"], 100 - pattern["reset"], 100 - rsi_exit]
    for value in (trigger, *others):
        axes.axhline(value, color=MUTED, linewidth=0.8, linestyle="dotted", zorder=1)
    # on the right, because on the left it would sit on top of the hill level's number
    axes.annotate(f"{trigger:g}", (1, trigger), xycoords=("axes fraction", "data"), va="center", color=MUTED)
    axes.plot(np.arange(len(seen_rsi)), seen_rsi, color=INK, linewidth=1.5, zorder=3)
    axes.set_ylim(0, 100)
    axes.set_yticks(sorted(others))
    axes.set_ylabel(f"RSI({cfg['indicators']['rsi_len']})", color=MUTED)


def _draw_hills(axes: Axes, times: pd.DatetimeIndex, setup: pd.Series) -> None:
    for number in (1, 2):
        start, end = (_row(times, setup[f"hill{number}_{edge}"]) for edge in ("start", "end"))
        axes.axvspan(start - 0.5, end + 0.5, color=HILL, alpha=0.25, linewidth=0, zorder=0)
        axes.annotate(
            str(number),  # one digit, because hills can be a bar apart
            ((start + end) / 2, 1),
            xycoords=("data", "axes fraction"),
            xytext=(0, -4),
            textcoords="offset points",
            ha="center",
            va="top",
            color=INK,
        )


def _draw_time_axis(axes: Axes, times: pd.DatetimeIndex, day_roll_hour: int) -> None:
    """Bars are evenly spaced, so a weekend takes no room; the ticks carry the real times."""
    day = trading_day(times, day_roll_hour)
    new_day = np.flatnonzero(day[1:] != day[:-1]) + 1
    axes.set_xticks(new_day, [times[i].strftime("%a %d %b %Y\n%H:%M") for i in new_day.tolist()])
    axes.grid(axis="x", color=GRID, linewidth=1)
    axes.set_axisbelow(True)
    axes.set_xlim(-1, len(times))
    axes.tick_params(colors=MUTED)
    axes.spines[["top", "right"]].set_visible(False)
