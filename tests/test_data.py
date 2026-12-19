import pandas as pd
import pytest

from forex_bot.data import load_dukascopy_csv, load_mt5_csv, resample, server_to_utc


def test_server_to_utc_winter_and_summer():
    ts = pd.DatetimeIndex(["2024-01-10 12:00:00", "2024-07-10 12:00:00"])
    utc = server_to_utc(ts)
    assert utc[0] == pd.Timestamp("2024-01-10 10:00", tz="UTC")  # UTC+2 in winter
    assert utc[1] == pd.Timestamp("2024-07-10 09:00", tz="UTC")  # UTC+3 during US DST


def test_load_mt5_csv(tmp_path):
    p = tmp_path / "gold.csv"
    p.write_text(
        "<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\t<VOL>\t<SPREAD>\n"
        "2024.01.10\t12:00:00\t2030.10\t2031.00\t2029.90\t2030.50\t120\t0\t18\n"
        "2024.01.10\t12:01:00\t2030.50\t2030.80\t2030.20\t2030.30\t95\t0\t20\n"
    )
    df = load_mt5_csv(p)
    assert df.index[0] == pd.Timestamp("2024-01-10 10:00", tz="UTC")
    assert df["spread"].iloc[0] == pytest.approx(0.18)
    assert list(df.columns) == ["open", "high", "low", "close", "spread", "tick_volume"]


def test_load_dukascopy_csv(tmp_path):
    hdr = "Gmt time,Open,High,Low,Close,Volume\n"
    (tmp_path / "bid.csv").write_text(
        hdr + "10.01.2024 10:00:00.000,2030.1,2031.0,2029.9,2030.5,0.12\n"
        "10.01.2024 10:01:00.000,2030.5,2030.5,2030.5,2030.5,0\n"
    )
    (tmp_path / "ask.csv").write_text(
        hdr + "10.01.2024 10:00:00.000,2030.4,2031.3,2030.2,2030.8,0.12\n"
        "10.01.2024 10:01:00.000,2030.8,2030.8,2030.8,2030.8,0\n"
    )
    df = load_dukascopy_csv(tmp_path / "bid.csv", tmp_path / "ask.csv")
    assert len(df) == 1  # zero-volume filler bar dropped
    assert df["spread"].iloc[0] == pytest.approx(0.3)


def test_resample_ohlc_and_gaps():
    idx = pd.date_range("2024-01-10 10:00", periods=30, freq="1min", tz="UTC")
    m1 = pd.DataFrame(
        {
            "open": range(30),
            "high": [x + 1 for x in range(30)],
            "low": [x - 1 for x in range(30)],
            "close": [x + 0.5 for x in range(30)],
            "spread": [0.2 + 0.01 * x for x in range(30)],
            "tick_volume": [1] * 30,
        },
        index=idx,
    ).astype(float)
    m1 = m1.drop(m1.index[15:30])  # second 15-min bucket entirely empty
    out = resample(m1, "15min")
    assert len(out) == 1
    bar = out.iloc[0]
    assert (bar.open, bar.high, bar.low, bar.close) == (0, 15, -1, 14.5)
    assert bar.spread == pytest.approx(0.2)
    assert bar.tick_volume == 15


def test_load_histdata_csv_follows_new_york_dst(tmp_path):
    from forex_bot.data import load_histdata_csv

    p = tmp_path / "h.csv"
    p.write_text(
        "20150115 180100;1250.1;1250.5;1250.0;1250.2;0\n"  # winter: NY = UTC-5
        "20150615 180100;1180.1;1180.5;1180.0;1180.2;0\n"  # summer: NY = UTC-4
    )
    df = load_histdata_csv(p)
    assert df.index[0] == pd.Timestamp("2015-01-15 23:01", tz="UTC")
    assert df.index[1] == pd.Timestamp("2015-06-15 22:01", tz="UTC")
    assert df["spread"].isna().all()
