from itertools import pairwise

import numpy as np
import pandas as pd
import pytest

from forex_bot.data import trading_day
from forex_bot.detector import hills, merge_levels, sr_filter, two_hill_setups
from forex_bot.indicators import atr, pivots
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


Setup = tuple[str, int, int, int, int, int]


def as_tuples(bars: pd.DataFrame, out: pd.DataFrame) -> list[Setup]:
    """(outcome, bar where it was known, hill 1 first and last bar, hill 2 first and last bar) for every setup."""
    assert out.notna().all(axis=1).eq(out.notna().any(axis=1)).all(), "a row is either a whole setup or empty"
    pos = bars.index.get_loc
    return [
        (s.outcome, pos(t), pos(s.hill1_start), pos(s.hill1_end), pos(s.hill2_start), pos(s.hill2_end))
        for t, s in out.dropna().iterrows()
    ]


def setups(short_rsi: list[float], side: str, **params) -> list[Setup]:
    """The setups found in made-up RSI values.

    The values are written for a short; a long gets them mirrored (100 - RSI), so one table tests both sides.
    """
    bars, r = bars_with(short_rsi if side == "short" else [100 - x for x in short_rsi])
    return as_tuples(bars, two_hill_setups(bars, r, side, **params))


SIDES = pytest.mark.parametrize("side", ["short", "long"])


@SIDES
def test_setup_carries_both_hills(side):
    short_rsi = [60, 75, 65, 60, 72, 74, 66, 60]
    bars, r = bars_with(short_rsi if side == "short" else [100 - x for x in short_rsi])
    out = two_hill_setups(bars, r, side).dropna()
    t = bars.index
    peak = {"short": (75, 74, 2010), "long": (25, 26, 1990)}[side]
    expected = pd.DataFrame(
        {
            "outcome": ["signal"],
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
    assert setups([75, 60, 60, 60, 75, 60], side, max_gap=3) == [("signal", 5, 0, 0, 4, 4)]  # 3 bars between
    assert setups([75, 60, 60, 60, 60, 75, 60], side, max_gap=3) == [("max_gap", 6, 0, 0, 5, 5)]  # 4 bars between
    assert setups([75] + [60] * 24 + [75, 60], side) == [("signal", 26, 0, 0, 25, 25)]  # the default 24
    assert setups([75] + [60] * 25 + [75, 60], side) == [("max_gap", 27, 0, 0, 26, 26)]
    assert setups([75] + [40] * 25 + [75, 60], side) == [("max_gap", 27, 0, 0, 26, 26)]  # max_gap is checked first


@SIDES
def test_a_close_below_reset_between_the_hills_cancels(side):
    assert setups([75, 55, 49, 55, 75, 60], side) == [("reset", 5, 0, 0, 4, 4)]
    assert setups([75, 49, 75, 60], side) == [("reset", 3, 0, 0, 2, 2)]  # the bar that ended hill 1 is between too
    assert setups([75, 55, 50, 55, 75, 60], side) == [("signal", 5, 0, 0, 4, 4)]  # exactly at reset is fine


@SIDES
def test_both_hills_must_peak_at_least_peak_buf_beyond_the_level(side):
    assert setups([71, 60, 71, 60], side) == [("signal", 3, 0, 0, 2, 2)]  # exactly 71 (29 for a long) is enough
    assert setups([70.9, 60, 75, 60], side) == [("small_hill", 3, 0, 0, 2, 2)]
    assert setups([75, 60, 70.9, 60], side) == [("small_hill", 3, 0, 0, 2, 2)]
    assert setups([70.9, 60, 70.5, 72, 60], side) == [("small_hill", 4, 0, 0, 2, 3)]
    assert setups([75, 60, 70.5, 72, 60], side) == [("signal", 4, 0, 0, 2, 3)]  # the hill's peak counts, not its start
    assert setups([72, 60, 72, 60], side, peak_buf=3) == [("small_hill", 3, 0, 0, 2, 2)]
    assert setups([70.5, 49, 75, 60], side) == [("reset", 3, 0, 0, 2, 2)]  # reset is checked first


@SIDES
def test_signal_is_the_first_close_at_or_below_ob_minus_entry_buf(side):
    assert setups([75, 60, 75, 68], side) == [("signal", 3, 0, 0, 2, 2)]  # the bar that ends hill 2 can signal
    assert setups([75, 60, 75, 69, 68.5, 68, 60], side) == [("signal", 5, 0, 0, 2, 2)]
    assert setups([75, 60, 75, 69, 60], side, entry_buf=10) == [("signal", 4, 0, 0, 2, 2)]


@SIDES
def test_signal_comes_at_most_entry_window_bars_after_the_bar_that_ended_hill_2(side):
    assert setups([75, 60, 75, 69, 69, 69, 68], side) == [("signal", 6, 0, 0, 2, 2)]
    assert setups([75, 60, 75, 69, 69, 69, 69, 68], side) == [("entry_window", 6, 0, 0, 2, 2)]
    assert setups([75, 60, 75, 69, 68], side, entry_window=0) == [("entry_window", 3, 0, 0, 2, 2)]


@SIDES
def test_a_third_hill_pairs_with_hill_2(side):
    assert setups([75, 60, 75, 60, 75, 60], side) == [("signal", 3, 0, 0, 2, 2), ("signal", 5, 2, 2, 4, 4)]
    # hill 3 starts before hills 1+2 gave a signal, so the signal belongs to hills 2+3
    assert setups([75, 60, 75, 69, 75, 66], side) == [("third_hill", 4, 0, 0, 2, 2), ("signal", 5, 2, 2, 4, 4)]


@SIDES
def test_nothing_is_reported_before_the_outcome_is_known(side):
    assert setups([75, 60, 75], side) == []  # hill 2 still running
    assert setups([75] + [60] * 25 + [75], side) == []  # too far apart, but hill 2 hasn't ended
    assert setups([75, 49, 75], side) == []  # reset, but hill 2 hasn't ended
    assert setups([75, 60, 75, 69, 69], side) == []  # window still open


def plain_setups(rsi_values: list[float], side: str) -> list[Setup]:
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
        hills_at = (first1, last1, first2, last2)
        if first2 - (last1 + 1) > 24:
            out.append(("max_gap", last2 + 1, *hills_at))
            continue
        if any(v < 50 for v in x[last1 + 1 : first2]):
            out.append(("reset", last2 + 1, *hills_at))
            continue
        if max(x[first1 : last1 + 1]) < 71 or max(x[first2 : last2 + 1]) < 71:
            out.append(("small_hill", last2 + 1, *hills_at))
            continue
        for t in range(last2 + 1, last2 + 5):
            if t >= len(x):
                break
            if x[t] > 70:
                out.append(("third_hill", t, *hills_at))
                break
            if x[t] <= 68:
                out.append(("signal", t, *hills_at))
                break
        else:
            out.append(("entry_window", last2 + 4, *hills_at))
    return sorted(out, key=lambda setup: setup[1])


# RSI levels for a random walk: a few just inside 68-70 and 30-32, so RSI can linger there and miss the window
RSI_LEVELS = [
    20,
    25,
    29,
    29.5,
    30,
    30.5,
    31,
    31.5,
    32,
    35,
    40,
    45,
    49,
    50,
    51,
    55,
    60,
    65,
    68,
    68.5,
    69,
    69.5,
    70,
    70.5,
    71,
    75,
    80,
]


def random_setups_data(n: int, seed: int) -> tuple[pd.DataFrame, pd.Series]:
    """RSI that steps up to 4 levels at a time through RSI_LEVELS, so every kind of setup outcome happens."""
    rng = np.random.default_rng(seed)
    level = np.zeros(n, dtype=int)
    level[0] = len(RSI_LEVELS) // 2
    for i in range(1, n):
        level[i] = np.clip(level[i - 1] + rng.integers(-4, 5), 0, len(RSI_LEVELS) - 1)
    rsi_values = np.array(RSI_LEVELS)[level]
    rsi_values[:14] = NAN  # the RSI warm-up
    highs = (2000 + rng.normal(0, 5, n)).round()
    return bars_with(list(rsi_values), highs=list(highs), lows=list(highs - 10))


@SIDES
def test_setups_match_a_plain_loop(side):
    bars, r = random_setups_data(3000, seed=2)
    expected = plain_setups(r.tolist(), side)
    assert {setup[0] for setup in expected} == {
        "signal",
        "max_gap",
        "reset",
        "small_hill",
        "third_hill",
        "entry_window",
    }
    assert as_tuples(bars, two_hill_setups(bars, r, side)) == expected


@SIDES
def test_setups_never_look_ahead(side):
    bars, r = random_setups_data(300, seed=604)
    assert two_hill_setups(bars, r, side)["outcome"].nunique() == 6
    assert_no_lookahead(lambda b: two_hill_setups(b, r.loc[b.index], side), bars)


SrRow = tuple[str, int, float | None, int | None]
MIRROR = 4000  # a long's prices are the short's turned upside down around 2000


def sr_rows(bars: pd.DataFrame, out: pd.DataFrame, side: str) -> list[SrRow]:
    """(outcome, bar, line, bar it was known from) for every setup; a long's line mirrored back."""
    pos = bars.index.get_loc

    def bar_of(t: pd.Timestamp) -> int | None:
        return None if pd.isna(t) else pos(t)

    rows = []
    for t, s in out.dropna(subset=["outcome"]).iterrows():
        price = None if pd.isna(s.sr_price) else (s.sr_price if side == "short" else MIRROR - s.sr_price)
        rows.append((s.outcome, pos(t), price, bar_of(s.sr_confirmed)))
    return rows


def sr_case(
    short_rsi: list[float],
    short_highs: list[float],
    side: str,
    atr_values: float | list[float] = 4.0,
    times: list[str] | None = None,
    **params,
) -> list[SrRow]:
    """Setups after the S/R filter, from made-up RSI, highs and ATR. Written for a short; a long gets the mirror."""
    if side == "short":
        rsi_values, highs, lows = short_rsi, short_highs, [h - 10 for h in short_highs]
    else:
        lows = [MIRROR - h for h in short_highs]
        rsi_values, highs = [100 - x for x in short_rsi], [low + 10 for low in lows]
    bars, r = bars_with(rsi_values, highs=highs, lows=lows, times=times)
    average_range = pd.Series(atr_values, index=bars.index, dtype=float)
    return sr_rows(bars, sr_filter(bars, two_hill_setups(bars, r, side), average_range, side, **params), side)


# hill 1 on bar 4, hill 2 on bar 6, signal on bar 7; a swing high on bar 2, confirmed on bar 4 with pivot_k=2
SR_RSI = [60, 60, 60, 60, 75, 60, 75, 60]


def sr_highs(hill2_top: float) -> list[float]:
    return [2010, 2010, 2020, 2010, 2010, 2010, hill2_top, 2010]


@SIDES
def test_sr_level_is_recorded_on_the_signal(side):
    short_rsi = SR_RSI
    lows = [MIRROR - h for h in sr_highs(2021)]
    if side == "short":
        bars, r = bars_with(short_rsi, highs=sr_highs(2021), lows=[h - 10 for h in sr_highs(2021)])
    else:
        bars, r = bars_with([100 - x for x in short_rsi], highs=[low + 10 for low in lows], lows=lows)
    setups_found = two_hill_setups(bars, r, side)
    out = sr_filter(bars, setups_found, pd.Series(4.0, index=bars.index), side, pivot_k=2)
    t = bars.index
    expected = setups_found.assign(
        sr_price=pd.Series([2020.0 if side == "short" else 1980.0], index=t[[7]]),
        sr_confirmed=pd.Series([t[4]], index=t[[7]]),
    )
    pd.testing.assert_frame_equal(out, expected, check_freq=False)


@SIDES
def test_hill_2_top_may_be_within_tol_atr_on_either_side_of_the_level(side):
    # ATR 4 x 1 = 4 either side of 2020
    for top in (2016, 2024):
        assert sr_case(SR_RSI, sr_highs(top), side, pivot_k=2) == [("signal", 7, 2020, 4)]
    for top in (2015.5, 2024.5):
        assert sr_case(SR_RSI, sr_highs(top), side, pivot_k=2) == [("sr", 7, None, None)]
    assert sr_case(SR_RSI, sr_highs(2022.5), side, pivot_k=2, tol_atr=0.5) == [("sr", 7, None, None)]


@SIDES
def test_the_signal_bar_atr_sets_the_tolerance(side):
    wide_on_signal, narrow_on_signal = [0.5] * 7 + [4.0], [4.0] * 7 + [0.5]
    assert sr_case(SR_RSI, sr_highs(2021), side, wide_on_signal, pivot_k=2) == [("signal", 7, 2020, 4)]
    assert sr_case(SR_RSI, sr_highs(2021), side, narrow_on_signal, pivot_k=2) == [("sr", 7, None, None)]
    no_atr_yet = [4.0] * 7 + [NAN]
    assert sr_case(SR_RSI, sr_highs(2020), side, no_atr_yet, pivot_k=2) == [("sr", 7, None, None)]


@SIDES
def test_a_swing_counts_only_once_confirmed_by_the_signal_bar(side):
    # signal on bar 5; the swing on bar 3 is confirmed on bar 5 with pivot_k=2, on bar 6 with pivot_k=3
    short_rsi, highs = [60, 75, 60, 60, 75, 60, 60, 60], [2010, 2010, 2010, 2020, 2019, 2010, 2010, 2010]
    assert sr_case(short_rsi, highs, side, pivot_k=2) == [("signal", 5, 2020, 5)]
    assert sr_case(short_rsi, highs, side, pivot_k=3) == [("sr", 5, None, None)]


@SIDES
def test_a_swing_counts_only_from_the_last_lookback_bars(side):
    # the swing is on bar 2 and the signal on bar 7: bars 2-7 are the last 6
    assert sr_case(SR_RSI, sr_highs(2021), side, pivot_k=2, lookback=6) == [("signal", 7, 2020, 4)]
    assert sr_case(SR_RSI, sr_highs(2021), side, pivot_k=2, lookback=5) == [("sr", 7, None, None)]


@SIDES
def test_hill_2_top_is_not_its_own_resistance_but_hill_1_top_is(side):
    # hill 1 on bar 3, hill 2 on bars 5-7, signal on bar 8; hill 2's top on bar 5 is confirmed on bar 7
    short_rsi = [60, 60, 60, 75, 60, 75, 75, 75, 60]
    own_top = [2010, 2010, 2010, 2010, 2010, 2030, 2010, 2010, 2010]
    assert sr_case(short_rsi, own_top, side, pivot_k=2) == [("sr", 8, None, None)]
    double_top = [2010, 2010, 2010, 2029, 2010, 2028, 2010, 2010, 2010]
    assert sr_case(short_rsi, double_top, side, pivot_k=2) == [("signal", 8, 2029, 5)]


@SIDES
def test_the_nearest_level_is_kept(side):
    # swings on bar 1 (2019) and bar 3 (2021.5), both near hill 2's 2021 on bar 7
    short_rsi = [60, 60, 60, 60, 60, 75, 60, 75, 60]
    highs = [2010, 2019, 2010, 2021.5, 2010, 2010, 2010, 2021, 2010]
    assert sr_case(short_rsi, highs, side, pivot_k=1, merge_atr=0) == [("signal", 8, 2021.5, 4)]
    highs = [2010, 2021.5, 2010, 2019, 2010, 2010, 2010, 2021, 2010]
    assert sr_case(short_rsi, highs, side, pivot_k=1, merge_atr=0) == [("signal", 8, 2021.5, 2)]


# bars 0-3 are on the trading day that ends at 22:00 UTC, bars 4-7 on the next
NEXT_DAY_AT_4 = [f"2024-01-10 {h}" for h in ("20:00", "20:30", "21:00", "21:30", "22:00", "22:30", "23:00", "23:30")]


@SIDES
def test_previous_day_high_is_a_level(side):
    highs = [2010, 2020, 2010, 2010, 2010, 2010, 2021, 2010]  # bar 1 is too early to be a swing
    assert sr_case(SR_RSI, highs, side, times=NEXT_DAY_AT_4, pivot_k=2) == [("signal", 7, 2020, 4)]
    no_prev_day = sr_case(SR_RSI, highs, side, times=NEXT_DAY_AT_4, pivot_k=2, prev_day=False)
    assert no_prev_day == [("sr", 7, None, None)]
    same_day = [t.replace("10 2", "11 0") for t in NEXT_DAY_AT_4]  # 00:00-03:30, all one day
    assert sr_case(SR_RSI, highs, side, times=same_day, pivot_k=2) == [("sr", 7, None, None)]


@SIDES
def test_previous_day_high_counts_even_when_hill_2_made_it(side):
    # hill 2 on bars 3-4 peaks on bar 3, the last bar before 22:00; the signal comes on bar 5, the next day
    short_rsi, highs = [60, 75, 60, 75, 75, 60, 60, 60], [2010, 2010, 2010, 2030, 2010, 2010, 2010, 2010]
    times = ["2024-01-10 19:30", *NEXT_DAY_AT_4[:7]]
    assert sr_case(short_rsi, highs, side, times=times, pivot_k=2) == [("signal", 5, 2030, 5)]


@SIDES
def test_switched_off_the_signal_stays_and_the_level_is_still_recorded(side):
    assert sr_case(SR_RSI, sr_highs(2021), side, pivot_k=2, enabled=False) == [("signal", 7, 2020, 4)]
    assert sr_case(SR_RSI, sr_highs(2030), side, pivot_k=2, enabled=False) == [("signal", 7, None, None)]


@SIDES
def test_close_resistances_merge_into_one_line_known_when_the_last_one_was(side):
    # swings on bar 1 (2019) and bar 3 (2022): 3 apart with ATR 4, so one line at 2020.5, known from bar 4
    short_rsi = [60, 60, 60, 60, 60, 75, 60, 75, 60]
    highs = [2010, 2019, 2010, 2022, 2010, 2010, 2010, 2021, 2010]
    assert sr_case(short_rsi, highs, side, pivot_k=1) == [("signal", 8, 2020.5, 4)]
    assert sr_case(short_rsi, highs, side, pivot_k=1, merge_atr=0.5) == [("signal", 8, 2022, 4)]


@SIDES
def test_a_line_needs_a_resistance_in_it_and_a_support_moves_its_price(side):
    # hill 2 (2010) is right at the swing low on bar 2 (2010, known on bar 4): support alone doesn't count
    lows, highs = [2015, 2015, 2010, 2015, 2015, 2015, 2000, 2000], [2030] * 6 + [2010, 2005]
    bars, r = bars_with(SR_RSI, highs=highs, lows=lows)
    if side == "long":
        bars, r = bars_with(
            [100 - x for x in SR_RSI], highs=[MIRROR - x for x in lows], lows=[MIRROR - x for x in highs]
        )
    average_range = pd.Series(4.0, index=bars.index)
    found_setups = two_hill_setups(bars, r, side)
    assert sr_rows(bars, sr_filter(bars, found_setups, average_range, side, pivot_k=2), side) == [("sr", 7, None, None)]
    # a swing high of 2032 on bar 3 is 22 above the low; with an ATR of 22 they merge at 2021, 11 from hill 2
    bars.loc[bars.index[3], "high" if side == "short" else "low"] = 2032 if side == "short" else MIRROR - 2032
    out = sr_filter(bars, found_setups, average_range * 5.5, side, pivot_k=2)
    assert sr_rows(bars, out, side) == [("signal", 7, 2021, 5)]


def test_merge_levels_joins_the_closest_first_and_averages_every_price():
    # 10 and 11 merge first (10.5); 13 is then 2.5 away, so with width 2 it stays apart
    assert merge_levels(np.array([13.0, 10.0, 11.0]), 2).tolist() == [13, 10.5, 10.5]
    # with width 2.5 it joins: the average of all three, not of 10.5 and 13
    assert merge_levels(np.array([13.0, 10.0, 11.0]), 2.5) == pytest.approx([34 / 3] * 3)
    # a chain of close prices doesn't become one line: 1 2 3 4 -> 1.5 and 3.5, 2 apart
    assert merge_levels(np.array([1.0, 2.0, 3.0, 4.0]), 1).tolist() == [1.5, 1.5, 3.5, 3.5]
    assert merge_levels(np.array([1.0, 1.0, 2.0]), 0).tolist() == [1, 1, 2]
    assert merge_levels(np.array([1.0, 1.1]), NAN).tolist() == [1, 1.1]
    assert merge_levels(np.array([]), 1).tolist() == []


@SIDES
def test_only_signals_are_checked(side):
    # a reset with a level right at hill 2's top: still a reset, and no level recorded
    short_rsi, highs = [60, 60, 60, 60, 75, 40, 75, 60], sr_highs(2020)
    assert sr_case(short_rsi, highs, side, pivot_k=2) == [("reset", 7, None, None)]


def plain_sr(bars: pd.DataFrame, setups_found: pd.DataFrame, average_range: pd.Series, side: str) -> list[SrRow]:
    """The S/R rules with the default numbers, read bar by bar from the setups, in the real prices of both sides."""
    days = list(trading_day(bars.index))
    k = 5
    out = []
    pos = bars.index.get_loc
    for t, s in setups_found.dropna(subset=["outcome"]).iterrows():
        bar, width = pos(t), average_range[t]
        if s.outcome != "signal":
            out.append((s.outcome, bar, None, None))
            continue
        levels = []  # (price, does it count for this side, bar it was known from)
        for name, sign, counts in (("high", 1, side == "short"), ("low", -1, side == "long")):
            x = [sign * v for v in bars[name].tolist()]
            for j in range(max(k, bar - 199), pos(s.hill2_start)):
                if j + k <= bar and x[j] > max(x[j - k : j]) and x[j] >= max(x[j + 1 : j + k + 1]):
                    levels.append((sign * x[j], counts, j + k))
            earlier_days = [d for d in days[:bar] if d < days[bar]]
            if earlier_days:
                extreme = max(x[i] for i in range(bar) if days[i] == earlier_days[-1])
                levels.append((sign * extreme, counts, days.index(days[bar])))
        lines = [[level] for level in sorted(levels)]

        def average(line: list) -> float:
            return sum(price for price, _, _ in line) / len(line)

        while len(lines) > 1:
            gap, i = min((average(b) - average(a), i) for i, (a, b) in enumerate(pairwise(lines)))
            if gap > width:
                break
            lines[i : i + 2] = [lines[i] + lines[i + 1]]
        near = [
            (abs(s.hill2_peak_price - average(line)), average(line), max(known for _, _, known in line))
            for line in lines
            if any(counts for _, counts, _ in line) and abs(s.hill2_peak_price - average(line)) <= width
        ]
        if near:
            _, price, known = min(near)
            out.append(("signal", bar, price if side == "short" else MIRROR - price, known))
        else:
            out.append(("sr", bar, None, None))
    return out


def random_sr_bars(n: int, seed: int) -> tuple[pd.DataFrame, pd.Series]:
    """The RSI of random_setups_data on prices that wander, so some hills meet a level and some don't."""
    bars, r = random_setups_data(n, seed)
    rng = np.random.default_rng(seed)
    close = (2000 + np.cumsum(rng.normal(0, 3, n))).round()
    bars = bars.assign(open=np.r_[2000, close[:-1]], close=close)
    bars["high"] = np.maximum(bars["open"], bars["close"]) + rng.integers(0, 3, n)
    bars["low"] = np.minimum(bars["open"], bars["close"]) - rng.integers(0, 3, n)
    return bars, r


def random_sr_data(n: int, seed: int, side: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    bars, r = random_sr_bars(n, seed)
    return bars, two_hill_setups(bars, r, side), atr(bars)


@SIDES
def test_sr_filter_matches_a_plain_loop(side):
    bars, setups_found, average_range = random_sr_data(3000, seed=2, side=side)
    expected = plain_sr(bars, setups_found, average_range, side)
    assert {"sr", "signal"} <= {outcome for outcome, *_ in expected}
    result = sr_rows(bars, sr_filter(bars, setups_found, average_range, side), side)
    assert [(outcome, bar, known) for outcome, bar, _, known in result] == [
        (outcome, bar, known) for outcome, bar, _, known in expected
    ]
    prices, expected_prices = ([row[2] for row in rows if row[2] is not None] for rows in (result, expected))
    assert prices == pytest.approx(expected_prices)


@SIDES
def test_sr_filter_never_looks_ahead(side):
    bars, r = random_sr_bars(300, seed=460)
    # wider settings than the defaults, so that 300 bars have a near swing that
    # is confirmed only after its signal: the one a filter that looks ahead would wrongly use
    params = {"pivot_k": 10, "tol_atr": 1.5, "lookback": 30, "merge_atr": 0.2}

    def calculate(b: pd.DataFrame) -> pd.DataFrame:
        return sr_filter(b, two_hill_setups(b, r.loc[b.index], side), atr(b), side, **params)

    outcomes = calculate(bars)
    assert {"sr", "signal"} <= set(outcomes["outcome"].dropna())
    swings, average_range = pivots(bars, 10)["high" if side == "short" else "low"], atr(bars)
    pos = bars.index.get_loc
    seen_too_late = [
        (pos(t), confirmed)
        for t, s in outcomes.dropna(subset=["outcome"]).iterrows()
        if s.outcome in ("signal", "sr")
        for confirmed in range(pos(t) + 1, min(pos(t) + 11, len(bars)))
        if confirmed - 10 < pos(s.hill2_start)
        and abs(swings.iloc[confirmed] - s.hill2_peak_price) <= 1.5 * average_range.iloc[pos(t)]
    ]
    assert seen_too_late, "no swing is confirmed after its signal, so this would not catch a filter that looks ahead"
    assert_no_lookahead(calculate, bars)


def test_sr_filter_wrong_input_stops():
    bars, r = bars_with(SR_RSI)
    found_setups, average_range = two_hill_setups(bars, r, "short"), pd.Series(4.0, index=bars.index)
    with pytest.raises(ValueError, match="'short' or 'long'"):
        sr_filter(bars, found_setups, average_range, "up")
    with pytest.raises(ValueError, match="same bars"):
        sr_filter(bars, found_setups, average_range.iloc[1:], "short")
    with pytest.raises(ValueError, match="same bars"):
        sr_filter(bars, found_setups.iloc[1:], average_range, "short")
