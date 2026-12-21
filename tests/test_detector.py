from itertools import pairwise

import numpy as np
import pandas as pd
import pytest

from forex_bot.detector import hills, two_hill_signals
from no_lookahead import assert_no_lookahead

NAN = float("nan")


def bars_with(
    rsi_values: list[float],
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    times: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """30-minute bars from 2024-01-10 00:00 UTC, or at the given times, with made-up RSI values."""
    n = len(rsi_values)
    index = (
        pd.DatetimeIndex(times, tz="UTC")
        if times
        else pd.date_range("2024-01-10 00:00", periods=n, freq="30min", tz="UTC", name="time_utc")
    )
    high = pd.Series(highs or [2010.0] * n, index=index, dtype=float)
    low = pd.Series(lows or [1990.0] * n, index=index, dtype=float)
    bars = pd.DataFrame({"open": 2000.0, "high": high, "low": low, "close": 2000.0}, index=index)
    return bars, pd.Series(rsi_values, index=index, dtype=float)


def found(bars: pd.DataFrame, rsi_values: pd.Series, side: str) -> list[tuple[int, int, int, float, float]]:
    """(bar that ended it, first bar, last bar, peak RSI, peak price) for every hill found."""
    out = hills(bars, rsi_values, side)
    assert out.notna().all(axis=1).eq(out.notna().any(axis=1)).all(), "a row is either a whole hill or empty"
    pos = bars.index.get_loc
    return [(pos(t), pos(h.start), pos(h.end), h.peak_rsi, h.peak_price) for t, h in out.dropna().iterrows()]


def test_short_hill_is_stored_on_the_bar_that_ended_it():
    bars, r = bars_with([50, 71, 75, 72, 69, 50], highs=[2001, 2003, 2002, 2005, 2009, 2001])
    # the highest high is on the last hill bar, not the peak-RSI bar; bar 4 ended it, so its 2009 doesn't count
    assert found(bars, r, "short") == [(4, 1, 3, 75, 2005)]
    assert found(bars, r, "long") == []


def test_long_hill_is_the_mirror():
    bars, r = bars_with([50, 29, 25, 28, 31, 50], lows=[1999, 1997, 1998, 1995, 1990, 1999])
    assert found(bars, r, "long") == [(4, 1, 3, 25, 1995)]
    assert found(bars, r, "short") == []


def test_rsi_exactly_at_the_level_is_outside():
    bars, r = bars_with([69, 70, 71, 70, 69])
    assert found(bars, r, "short") == [(3, 2, 2, 71, 2010)]
    bars, r = bars_with([31, 30, 29, 30, 31])
    assert found(bars, r, "long") == [(3, 2, 2, 29, 1990)]


def test_one_bar_between_two_runs_makes_two_hills():
    bars, r = bars_with([71, 80, 70, 75, 60])
    assert found(bars, r, "short") == [(2, 0, 1, 80, 2010), (4, 3, 3, 75, 2010)]


def test_hill_still_running_at_the_last_bar_is_not_reported():
    bars, r = bars_with([60, 75, 80, 60, 72, 74])
    assert found(bars, r, "short") == [(3, 1, 2, 80, 2010)]


def test_bars_without_rsi_are_outside():
    bars, r = bars_with([NAN, NAN, 80, 60, 20, 40])
    assert found(bars, r, "short") == [(3, 2, 2, 80, 2010)]
    assert found(bars, r, "long") == [(5, 4, 4, 20, 1990)]


def test_hill_runs_on_across_the_weekend():
    times = ["2024-01-12 21:00", "2024-01-12 21:30", "2024-01-14 23:00", "2024-01-14 23:30", "2024-01-15 00:00"]
    bars, r = bars_with([60, 75, 80, 72, 60], times=times)
    assert found(bars, r, "short") == [(4, 1, 3, 80, 2010)]


def random_rsi_and_bars(n: int, seed: int) -> tuple[pd.DataFrame, pd.Series]:
    """RSI that wanders around 50 and often crosses 70 and 30, rounded so that it lands exactly on them too."""
    rng = np.random.default_rng(seed)
    swing = np.zeros(n)
    for i in range(1, n):
        swing[i] = 0.9 * swing[i - 1] + rng.normal(0, 8)
    rsi_values = np.clip(50 + swing, 0, 100).round()
    rsi_values[:14] = NAN  # the RSI warm-up
    highs = (2000 + rng.normal(0, 5, n)).round()
    return bars_with(list(rsi_values), highs=list(highs), lows=list(highs - 10))


@pytest.mark.parametrize("side", ["short", "long"])
def test_hills_match_a_plain_loop(side):
    bars, r = random_rsi_and_bars(600, seed=1)
    rsi_values, price = r.tolist(), bars["high" if side == "short" else "low"].tolist()
    is_inside = (lambda x: x > 70) if side == "short" else (lambda x: x < 30)
    peak = max if side == "short" else min
    expected, first = [], None
    for i, x in enumerate(rsi_values):
        if is_inside(x) and first is None:
            first = i
        elif not is_inside(x) and first is not None:
            expected.append((i, first, i - 1, peak(rsi_values[first:i]), peak(price[first:i])))
            first = None
    assert len(expected) > 10
    assert found(bars, r, side) == expected


@pytest.mark.parametrize("side", ["short", "long"])
def test_hills_never_look_ahead(side):
    bars, r = random_rsi_and_bars(120, seed=9)
    hill_lengths = [last - first for _, first, last, _, _ in found(bars, r, side)]
    assert sum(length > 0 for length in hill_lengths) >= 3, "one-bar hills can't show a hill seen too early"
    assert_no_lookahead(lambda b: hills(b, r.loc[b.index], side), bars)


def test_wrong_input_stops():
    bars, r = bars_with([50, 75, 60])
    with pytest.raises(ValueError, match="'short' or 'long'"):
        hills(bars, r, "up")
    with pytest.raises(ValueError, match="same bars"):
        hills(bars, r.iloc[1:], "short")


def signals(short_rsi: list[float], side: str, **params) -> list[tuple[int, int, int, int, int]]:
    """(signal bar, hill 1 first and last bar, hill 2 first and last bar) for every signal.

    The values are written for a short; a long gets them mirrored (100 - RSI), so one table tests both sides.
    """
    bars, r = bars_with(short_rsi if side == "short" else [100 - x for x in short_rsi])
    out = two_hill_signals(bars, r, side, **params)
    assert out.notna().all(axis=1).eq(out.notna().any(axis=1)).all(), "a row is either a whole signal or empty"
    pos = bars.index.get_loc
    return [
        (pos(t), pos(s.hill1_start), pos(s.hill1_end), pos(s.hill2_start), pos(s.hill2_end))
        for t, s in out.dropna().iterrows()
    ]


SIDES = pytest.mark.parametrize("side", ["short", "long"])


@SIDES
def test_signal_carries_both_hills(side):
    short_rsi = [60, 75, 65, 60, 72, 74, 66, 60]
    bars, r = bars_with(short_rsi if side == "short" else [100 - x for x in short_rsi])
    out = two_hill_signals(bars, r, side).dropna()
    t = bars.index
    peak = {"short": (75, 74, 2010), "long": (25, 26, 1990)}[side]
    expected = pd.DataFrame(
        {
            "hill1_start": [t[1]],
            "hill1_end": [t[1]],
            "hill1_peak_rsi": [float(peak[0])],
            "hill1_peak_price": [float(peak[2])],
            "hill2_start": [t[4]],
            "hill2_end": [t[5]],
            "hill2_peak_rsi": [float(peak[1])],
            "hill2_peak_price": [float(peak[2])],
        },
        index=t[[6]],
    )
    pd.testing.assert_frame_equal(out, expected, check_freq=False)


@SIDES
def test_hill_2_starts_at_most_max_gap_bars_after_the_bar_that_ended_hill_1(side):
    assert signals([75, 60, 60, 60, 75, 60], side, max_gap=3) == [(5, 0, 0, 4, 4)]  # 3 bars between
    assert signals([75, 60, 60, 60, 60, 75, 60], side, max_gap=3) == []  # 4 bars between
    assert signals([75] + [60] * 20 + [75, 60], side) == [(22, 0, 0, 21, 21)]  # the default 20
    assert signals([75] + [60] * 21 + [75, 60], side) == []


@SIDES
def test_a_close_below_reset_between_the_hills_cancels(side):
    assert signals([75, 55, 49, 55, 75, 60], side) == []
    assert signals([75, 49, 75, 60], side) == []  # the bar that ended hill 1 is between them too
    assert signals([75, 55, 50, 55, 75, 60], side) == [(5, 0, 0, 4, 4)]  # exactly at reset is fine


@SIDES
def test_signal_is_the_first_close_at_or_below_ob_minus_entry_buf(side):
    assert signals([75, 60, 75, 68], side) == [(3, 0, 0, 2, 2)]  # the bar that ends hill 2 can be the signal
    assert signals([75, 60, 75, 69, 68.5, 68, 60], side) == [(5, 0, 0, 2, 2)]
    assert signals([75, 60, 75, 69, 60], side, entry_buf=10) == [(4, 0, 0, 2, 2)]


@SIDES
def test_signal_comes_at_most_entry_window_bars_after_the_bar_that_ended_hill_2(side):
    assert signals([75, 60, 75, 69, 69, 69, 68], side) == [(6, 0, 0, 2, 2)]
    assert signals([75, 60, 75, 69, 69, 69, 69, 68], side) == []
    assert signals([75, 60, 75, 69, 68], side, entry_window=0) == []


@SIDES
def test_a_third_hill_pairs_with_hill_2(side):
    assert signals([75, 60, 75, 60, 75, 60], side) == [(3, 0, 0, 2, 2), (5, 2, 2, 4, 4)]
    # hill 3 starts before hills 1+2 gave a signal, so the signal belongs to hills 2+3
    assert signals([75, 60, 75, 69, 75, 66], side) == [(5, 2, 2, 4, 4)]


@SIDES
def test_no_signal_until_the_signal_bar_has_closed(side):
    assert signals([75, 60, 75], side) == []  # hill 2 still running
    assert signals([75, 60, 75, 69, 69], side) == []  # window still open


def plain_signals(rsi_values: list[float], side: str) -> list[tuple[int, int, int, int, int]]:
    """The plan's rules with the default numbers, read bar by bar. A long is mirrored into a short first."""
    x = rsi_values if side == "short" else [100 - v for v in rsi_values]
    runs, first = [], None
    for i, v in enumerate(x):
        if v > 70 and first is None:
            first = i
        elif not v > 70 and first is not None:
            runs.append((first, i - 1))
            first = None
    out = []
    for (first1, last1), (first2, last2) in pairwise(runs):
        if first2 - (last1 + 1) > 20 or any(v < 50 for v in x[last1 + 1 : first2]):
            continue
        for t in range(last2 + 1, min(last2 + 5, len(x))):
            if x[t] > 70:
                break
            if x[t] <= 68:
                out.append((t, first1, last1, first2, last2))
                break
    return out


@SIDES
def test_signals_match_a_plain_loop(side):
    bars, r = random_rsi_and_bars(2000, seed=3)
    expected = plain_signals(r.tolist(), side)
    assert len(expected) > 10
    got = two_hill_signals(bars, r, side).dropna()
    pos = bars.index.get_loc
    assert [
        (pos(t), pos(s.hill1_start), pos(s.hill1_end), pos(s.hill2_start), pos(s.hill2_end)) for t, s in got.iterrows()
    ] == expected


@SIDES
def test_signals_never_look_ahead(side):
    bars, r = random_rsi_and_bars(150, seed=9)
    assert two_hill_signals(bars, r, side).notna().any(axis=1).sum() >= 2
    assert_no_lookahead(lambda b: two_hill_signals(b, r.loc[b.index], side), bars)
