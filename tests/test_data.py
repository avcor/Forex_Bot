import numpy as np
import pandas as pd
import pytest

from forex_bot.data import COLUMNS, load_bars, load_s10, load_split, resample, side


def make_s10(times, seed=0) -> pd.DataFrame:
    """Random but valid 10-second bid/ask bars at the given times."""
    rng = np.random.default_rng(seed)
    idx = pd.DatetimeIndex(times, name="time_utc")
    idx = idx if idx.tz else idx.tz_localize("UTC")
    n = len(idx)
    df = pd.DataFrame(index=idx)
    for s, base in (("bid", 2000.0), ("ask", 2100.0)):
        o, c = base + rng.normal(0, 5, n), base + rng.normal(0, 5, n)
        df[f"{s}_open"], df[f"{s}_close"] = o, c
        df[f"{s}_high"] = np.maximum(o, c) + rng.random(n)
        df[f"{s}_low"] = np.minimum(o, c) - rng.random(n)
        df[f"{s}_volume"] = rng.random(n)
    df = df.round(3)
    df["spread_open"] = df["ask_open"] - df["bid_open"]
    df["spread_close"] = df["ask_close"] - df["bid_close"]
    return df[COLUMNS]


def write_year(folder, df, year, symbol="XAUUSD"):
    out = df.copy()
    out.index = out.index.tz_convert(None).strftime("%Y-%m-%d %H:%M:%S")
    out.to_csv(folder / f"{symbol}_{year}_S10.csv", index_label="time_utc")


def naive_resample(df, seconds):
    """Plain loop over rows, to cross-check the vectorised version."""
    bars = {}
    for t, r in zip(df.index, df.to_dict("records"), strict=True):
        key = pd.Timestamp(int(t.timestamp()) // seconds * seconds, unit="s", tz="UTC")
        if key not in bars:
            bars[key] = dict(r)
            continue
        b = bars[key]
        for s in ("bid", "ask"):
            b[f"{s}_high"] = max(b[f"{s}_high"], r[f"{s}_high"])
            b[f"{s}_low"] = min(b[f"{s}_low"], r[f"{s}_low"])
            b[f"{s}_close"] = r[f"{s}_close"]
            b[f"{s}_volume"] += r[f"{s}_volume"]
        b["spread_close"] = r["spread_close"]
    return pd.DataFrame.from_dict(bars, orient="index")[COLUMNS]


@pytest.mark.parametrize(("tf", "seconds"), [("5min", 300), ("15min", 900), ("30min", 1800), ("1h", 3600)])
def test_resample_matches_plain_loop(tf, seconds):
    times = pd.date_range("2024-01-10 10:00", periods=3000, freq="10s", tz="UTC")
    s10 = make_s10(times[np.random.default_rng(1).random(3000) < 0.7])  # 30% of slots had no quote
    got = resample(s10, tf)
    pd.testing.assert_frame_equal(
        got, naive_resample(s10, seconds), check_freq=False, check_names=False, check_index_type=False
    )


def test_bar_holds_only_its_own_period():
    s10 = make_s10(["2024-01-10 10:29:50", "2024-01-10 10:30:00", "2024-01-10 10:59:50", "2024-01-10 11:00:00"])
    bar = resample(s10, "30min").loc["2024-01-10 10:30"]
    assert bar.bid_open == s10.bid_open.iloc[1]
    assert bar.ask_open == s10.ask_open.iloc[1]
    assert bar.bid_close == s10.bid_close.iloc[2]
    assert bar.spread_close == s10.spread_close.iloc[2]


def test_empty_periods_have_no_bar():
    s10 = make_s10(["2024-01-12 21:59:50", "2024-01-14 23:00:00"])  # weekend in between
    assert list(resample(s10, "1h").index.strftime("%d %H:%M")) == ["12 21:00", "14 23:00"]


def test_daily_bar_rolls_at_22_utc():
    s10 = make_s10(["2024-01-09 21:59:50", "2024-01-09 22:00:00", "2024-01-10 21:59:50", "2024-01-10 22:00:00"])
    days = resample(s10, "1D")
    assert list(days.index.strftime("%d %H:%M")) == ["08 22:00", "09 22:00", "10 22:00"]
    assert days.bid_close.iloc[1] == s10.bid_close.iloc[2]


@pytest.mark.parametrize("tf", ["5s", "15s", "7min", "2D"])
def test_uneven_timeframes_are_refused(tf):
    with pytest.raises(ValueError, match="timeframe"):
        resample(make_s10(["2024-01-10 10:00:00"]), tf)


def test_load_bars_joins_years_and_the_new_year_daily_bar(tmp_path):
    a = make_s10(["2023-12-31 21:00:00", "2023-12-31 23:00:00"], seed=1)
    b = make_s10(["2024-01-01 01:00:00", "2024-01-01 23:00:00"], seed=2)
    write_year(tmp_path, a, 2023)
    write_year(tmp_path, b, 2024)
    both = pd.concat([a, b])
    for tf in ("30min", "1D"):
        got = load_bars(tmp_path, [2024, 2023], tf)
        pd.testing.assert_frame_equal(got, resample(both, tf), check_index_type=False)
    assert len(load_bars(tmp_path, [2023, 2024], "1D")) == 3


def test_load_split_stays_inside_its_dates(tmp_path):
    for y in (2021, 2022, 2023):
        write_year(tmp_path, make_s10([f"{y}-01-01 00:00:00", f"{y}-12-31 23:59:50"]), y)
    cfg = {
        "symbol": "XAUUSD",
        "timeframe": "30min",
        "data": {"dir": str(tmp_path)},
        "sr": {"day_roll_utc_hour": 22},
        "splits": {"dev": ["2021-01-01", "2021-12-31"], "validation": ["2022-01-01", "2022-12-31"]},
    }
    dev = load_split(cfg, "dev")
    assert len(dev) == 2
    assert set(dev.index.year) == {2021}
    assert set(load_split(cfg, ["dev", "validation"], "1h").index.year) == {2021, 2022}


def test_bad_files_stop_the_load(tmp_path):
    times = ["2024-01-10 10:00:00", "2024-01-10 10:00:10", "2024-01-10 10:00:20"]

    def refuses(match, change=lambda d: d, t=times):
        write_year(tmp_path, change(make_s10(t)), 2024)
        with pytest.raises(ValueError, match=match):
            load_s10(tmp_path, 2024)

    write_year(tmp_path, make_s10(times), 2024)
    assert len(load_s10(tmp_path, 2024)) == 3
    refuses("duplicate or out-of-order", t=[times[0], times[0], times[1]])
    refuses("duplicate or out-of-order", t=[times[1], times[0], times[2]])
    refuses("10-second grid", t=["2024-01-10 10:00:05"])
    refuses("outside 2024", t=["2023-01-10 10:00:00"])
    refuses("bid high/low", lambda d: d.assign(bid_high=1.0))
    refuses("ask below bid", lambda d: d.assign(bid_open=3000.0, bid_high=3000.0))
    refuses("spread_open", lambda d: d.assign(spread_open=0.0))
    refuses("missing values", lambda d: d.assign(ask_volume=np.nan))
    refuses("unexpected columns", lambda d: d.drop(columns="ask_volume"))


def test_side_gives_plain_ohlc():
    s10 = make_s10(["2024-01-10 10:00:00"])
    assert list(side(s10, "ask").columns) == ["open", "high", "low", "close"]
    assert side(s10, "ask").high.iloc[0] == s10.ask_high.iloc[0]
    with pytest.raises(ValueError, match="must be 'bid' or 'ask'"):
        side(s10, "mid")


def test_times_must_be_utc():
    s10 = make_s10(["2024-01-10 10:00:00"])
    for wrong in (s10.tz_localize(None), s10.tz_convert("Asia/Kolkata"), s10.reset_index(drop=True)):
        with pytest.raises(ValueError, match="UTC"):
            resample(wrong, "30min")
