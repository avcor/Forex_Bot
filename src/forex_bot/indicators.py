"""Indicators. RSI and ATR use Wilder smoothing (RMA), same as TradingView's ta.rsi / ta.atr."""

from __future__ import annotations

import numpy as np
import pandas as pd

from forex_bot.data import bar_times


def rma(x: pd.Series, length: int) -> pd.Series:
    """Wilder's moving average, seeded with the SMA of the first `length` values (TradingView ta.rma)."""
    values = x.to_numpy(float)
    out = np.full(len(values), np.nan)
    alpha = 1.0 / length
    start = None
    # first index where we have `length` consecutive non-NaN values
    run = 0
    for i, v in enumerate(values):
        run = run + 1 if not np.isnan(v) else 0
        if run == length:
            start = i
            break
    if start is None:
        return pd.Series(out, index=x.index)
    out[start] = values[start - length + 1 : start + 1].mean()
    for i in range(start + 1, len(values)):
        out[i] = alpha * values[i] + (1 - alpha) * out[i - 1]
    return pd.Series(out, index=x.index)


def rsi(close: pd.Series, length: int = 14) -> pd.Series:
    delta = close.diff()
    up = rma(delta.clip(lower=0), length)
    down = rma((-delta).clip(lower=0), length)
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = up / down
        out = 100 - 100 / (1 + rs)
    out = out.where(down != 0, 100.0)
    out = out.where(~((up == 0) & (down == 0)), 50.0)
    return out.where(up.notna())


def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    tr.iloc[0] = df["high"].iloc[0] - df["low"].iloc[0]
    return tr


def atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    return rma(true_range(df), length)


def sma(x: pd.Series, length: int) -> pd.Series:
    return x.rolling(length, min_periods=length).mean()


def pivots(df: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """Swing highs and lows, each on the row of the bar that confirmed it.

    A swing high is a high above the highs of the `k` bars on each side; a swing low is the mirror.
    It is known only when the k-th bar after it closes, so that is the row it is stored on.
    When neighbouring bars share the same high, the first one is the swing.

    Columns, empty where the bar confirmed nothing:
        high, low           : the swing's price
        high_time, low_time : the open time of the swing bar itself, `k` bars earlier
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, not {k}")
    times = pd.Series(bar_times(df), index=df.index)
    out = {}
    for name, sign in (("high", 1), ("low", -1)):
        price = sign * df[name]  # a swing low is a swing high upside down
        candidate = price.shift(k)
        highest_after = price.rolling(k).max()
        highest_before = highest_after.shift(k + 1)
        confirmed = (candidate > highest_before) & (candidate >= highest_after)
        out[name] = df[name].shift(k).where(confirmed)
        out[f"{name}_time"] = times.shift(k).where(confirmed)
    return pd.DataFrame(out)
