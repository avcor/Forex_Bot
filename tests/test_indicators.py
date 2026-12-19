import numpy as np
import pandas as pd
import pytest

from forex_bot.indicators import atr, rma, rsi, sma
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
    [lambda b: rsi(b.close, 14), lambda b: atr(b, 14), lambda b: sma(b.close, 10)],
    ids=["rsi", "atr", "sma"],
)
def test_indicators_never_look_ahead(calculate):
    assert_no_lookahead(calculate, make_bars(60))
