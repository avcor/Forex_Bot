from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from forex_bot.indicators import atr, pivots, prev_day_levels, rma, rsi, sma
from no_lookahead import assert_no_lookahead


def make_bars(n: int, start: str = "2024-01-10 00:00", seed: int = 0) -> pd.DataFrame:
    """A random walk of 30-minute bars. Prices are rounded coarsely so that equal highs and lows happen."""
    rng = np.random.default_rng(seed)
    close = 2000 + np.cumsum(rng.normal(0, 1, n))
    open_ = np.r_[2000, close[:-1]]
    high = np.maximum(open_, close) + rng.random(n)
    low = np.minimum(open_, close) - rng.random(n)
    index = pd.date_range(start, periods=n, freq="30min", tz="UTC", name="time_utc")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=index).round(0)


def _naive_rsi(close: list[float], n: int) -> list[float]:
    """Textbook Wilder RSI, written as plainly as possible to cross-check the vectorised one."""
    gains = [max(close[i] - close[i - 1], 0) for i in range(1, len(close))]
    losses = [max(close[i - 1] - close[i], 0) for i in range(1, len(close))]
    out = [np.nan] * len(close)
    ag = sum(gains[:n]) / n
    al = sum(losses[:n]) / n
    out[n] = 100 - 100 / (1 + ag / al)
    for i in range(n, len(gains)):
        ag = (ag * (n - 1) + gains[i]) / n
        al = (al * (n - 1) + losses[i]) / n
        out[i + 1] = 100 - 100 / (1 + ag / al)
    return out


def test_rsi_matches_textbook_wilder():
    rng = np.random.default_rng(0)
    close = list(2000 + np.cumsum(rng.normal(0, 1, 300)))
    got = rsi(pd.Series(close), 14).to_numpy()
    want = np.array(_naive_rsi(close, 14))
    assert np.isnan(got[:14]).all()
    np.testing.assert_allclose(got[14:], want[14:], rtol=1e-10)


def test_rsi_matches_tradingview():
    """The fixture holds real XAUUSD closes and the RSI that TradingView's own ta.rsi(close, 14) confirmed.

    Checked on 2026-12-20 with a Pine Script: the 350 values after bar 250 agreed within 0.0000005, and so did
    the earlier ones that could be compared. Don't regenerate the rsi column from our code: then this test would
    only compare the code with itself.
    """
    bars = pd.read_csv(Path(__file__).parent / "fixtures" / "tradingview_rsi_xauusd_m30.csv")
    assert bars["rsi"].notna().sum() == 586
    np.testing.assert_allclose(rsi(bars["close"], 14), bars["rsi"], rtol=0, atol=1e-5)


def test_rsi_extremes():
    up = pd.Series(np.arange(50, dtype=float))
    assert rsi(up, 14).iloc[-1] == pytest.approx(100.0)
    down = pd.Series(np.arange(50, 0, -1, dtype=float))
    assert rsi(down, 14).iloc[-1] == pytest.approx(0.0)


def test_rma_seed_is_sma():
    x = pd.Series([1.0, 2, 3, 4, 5, 6])
    r = rma(x, 3)
    assert np.isnan(r.iloc[1])
    assert r.iloc[2] == pytest.approx(2.0)
    assert r.iloc[3] == pytest.approx(2.0 + (4 - 2.0) / 3)


def test_atr_constant_range():
    n = 40
    df = pd.DataFrame({"open": [10.0] * n, "high": [11.0] * n, "low": [9.0] * n, "close": [10.0] * n})
    assert atr(df, 14).iloc[-1] == pytest.approx(2.0)


def test_sma():
    s = sma(pd.Series([1.0, 2, 3, 4]), 2)
    assert np.isnan(s.iloc[0])
    assert s.iloc[3] == 3.5


@pytest.mark.parametrize(
    "calculate",
    [
        lambda b: rsi(b.close, 14),
        lambda b: atr(b, 14),
        lambda b: sma(b.close, 10),
        lambda b: pivots(b, 3),
        prev_day_levels,
    ],
    ids=["rsi", "atr", "sma", "pivots", "prev_day_levels"],
)
def test_indicators_never_look_ahead(calculate):
    assert_no_lookahead(calculate, make_bars(60, start="2024-01-10 12:00"))  # crosses 22:00


def bars_with(highs: list[float], lows: list[float] | None = None) -> pd.DataFrame:
    """30-minute bars from 00:00 with the given highs, and lows that make no swing unless given."""
    df = make_bars(len(highs))
    return df.assign(high=highs, low=lows or [0.0] * len(highs))


def swings(df: pd.DataFrame, name: str, k: int) -> list[tuple[int, int, float]]:
    """(bar that confirmed it, swing bar, price) for every swing found."""
    found = pivots(df, k)[[name, f"{name}_time"]].dropna()
    return [
        (df.index.get_loc(confirmed), df.index.get_loc(swing), price) for confirmed, price, swing in found.itertuples()
    ]


def test_swing_high_is_stored_where_it_was_confirmed():
    df = bars_with([1, 2, 5, 3, 1, 2, 4, 3, 2])
    assert swings(df, "high", k=2) == [(4, 2, 5), (8, 6, 4)]
    assert swings(df, "low", k=2) == []


def test_swing_low_is_the_mirror():
    lows = [9.0, 8, 5, 7, 9, 8, 6, 7, 8]
    assert swings(bars_with([10] * 9, lows), "low", k=2) == [(4, 2, 5), (8, 6, 6)]


def test_equal_highs_give_one_swing_at_the_first():
    assert swings(bars_with([1, 2, 5, 5, 2, 1, 1]), "high", k=2) == [(4, 2, 5)]
    assert swings(bars_with([1, 2, 5, 3, 5, 2, 1]), "high", k=2) == [(4, 2, 5)]


def test_a_swing_needs_k_bars_on_each_side():
    assert swings(bars_with([5, 2, 1, 1, 1]), "high", k=2) == []  # only bars after it
    assert swings(bars_with([3, 5, 2, 1, 1]), "high", k=2) == []  # one bar before it
    assert swings(bars_with([1, 2, 5, 3]), "high", k=2) == []  # not confirmed yet
    with pytest.raises(ValueError, match="at least 1"):
        pivots(make_bars(5), 0)


@pytest.mark.parametrize("k", [1, 3, 5])
def test_swings_match_a_plain_loop(k):
    df = make_bars(400)
    for name, sign in (("high", 1), ("low", -1)):
        p = (sign * df[name]).tolist()
        expected = [
            (i + k, i, sign * p[i])
            for i in range(k, len(p) - k)
            if all(p[i] > x for x in p[i - k : i]) and all(p[i] >= x for x in p[i + 1 : i + k + 1])
        ]
        assert expected
        assert swings(df, name, k) == expected


def bars_at(rows: dict[str, tuple[float, float]]) -> pd.DataFrame:
    """Bars at the given times with the given (high, low)."""
    df = pd.DataFrame(list(rows.values()), columns=["high", "low"], index=pd.DatetimeIndex(list(rows), tz="UTC"))
    return df.assign(open=df.low, close=df.high)


def test_levels_switch_to_the_finished_day_at_22_utc():
    levels = prev_day_levels(
        bars_at(
            {
                "2024-01-08 22:00": (10, 5),  # Tuesday's trading day starts
                "2024-01-09 12:00": (12, 6),
                "2024-01-09 21:30": (11, 4),  # its last bar
                "2024-01-09 22:00": (20, 15),  # Wednesday's starts
                "2024-01-10 21:30": (21, 14),
                "2024-01-10 22:00": (30, 25),
            }
        )
    )
    assert levels.iloc[:3].isna().all(axis=None)
    assert levels.iloc[3:].to_numpy().tolist() == [[12, 4], [12, 4], [21, 14]]


def test_monday_uses_friday_and_holidays_are_skipped():
    levels = prev_day_levels(
        bars_at(
            {
                "2024-03-27 12:00": (9, 1),  # Wednesday
                "2024-03-28 12:00": (12, 4),  # Thursday; Good Friday has no bars
                "2024-03-31 22:00": (20, 15),  # Sunday evening, already Monday's trading day
                "2024-04-01 12:00": (22, 13),
                "2024-04-02 12:00": (30, 25),
            }
        )
    )
    assert levels.iloc[2:].to_numpy().tolist() == [[12, 4], [12, 4], [22, 13]]


def test_day_levels_match_a_plain_loop():
    rng = np.random.default_rng(0)
    df = make_bars(48 * 10)
    df = df[rng.random(len(df)) < 0.5]  # gaps
    levels = prev_day_levels(df, day_roll_hour=22)
    for t, row in levels.iterrows():
        day_start = t.normalize() + pd.Timedelta(hours=22)
        if day_start > t:
            day_start -= pd.Timedelta(days=1)
        previous = df[(df.index >= day_start - pd.Timedelta(days=1)) & (df.index < day_start)]
        if previous.empty:
            assert row.isna().all()
        else:
            assert row.tolist() == [previous.high.max(), previous.low.min()]
