import copy

import pandas as pd
import pytest

from forex_bot.data import load_config
from forex_bot.detector import known_levels, setup_record, sr_filter, two_hill_setups
from forex_bot.indicators import atr, rsi
from test_detector import random_sr_bars

CFG = load_config("configs/rsi_2hills.yaml")

# bars 0-3 are on the trading day that ends at 22:00 UTC, bars 4-7 on the next
TIMES = pd.DatetimeIndex(
    [f"2024-01-10 {h}" for h in ("20:00", "20:30", "21:00", "21:30", "22:00", "22:30", "23:00", "23:30")], tz="UTC"
)
HIGHS = [2010, 2015, 2010, 2012, 2010, 2018, 2010, 2010]
LOWS = [1990, 1995, 1985, 1990, 1992, 1990, 1993, 1990]


def level_bars() -> pd.DataFrame:
    return pd.DataFrame({"open": 2000.0, "high": HIGHS, "low": LOWS, "close": 2000.0}, index=TIMES, dtype=float)


def levels_at(rows: list[int], hill2_start: int = 7, atr_value: float = 1.0, **params) -> pd.DataFrame:
    average_range = pd.Series(atr_value, index=TIMES)
    return known_levels(level_bars(), TIMES[rows], TIMES[[hill2_start] * len(rows)], average_range, **params)


def level_rows(out: pd.DataFrame) -> list[tuple]:
    """(bar, kind, source, price, swing bar, bar it was known from) for every level."""

    def bar_of(t: pd.Timestamp) -> int | None:
        return None if pd.isna(t) else TIMES.get_loc(t)

    return [
        (bar_of(r.at), r.kind, r.source, r.price, bar_of(r.swing_time), bar_of(r.confirmed)) for r in out.itertuples()
    ]


def test_known_levels_lists_every_resistance_and_support_known_at_the_bar():
    # with pivot_k=1: swing highs on bars 1, 3, 5 (known on 2, 4, 6); swing lows on bars 2, 5 (known on 3, 6);
    # the first day's high is 2015 and its low 1985, known from bar 4, the first bar of the next day
    out = levels_at([3, 6], pivot_k=1, lookback=5)
    assert level_rows(out) == [
        (3, "resistance", "swing", 2015, 1, 2),
        (3, "support", "swing", 1985, 2, 3),
        (6, "resistance", "swing", 2012, 3, 4),  # bar 1 is not one of the last 5 bars up to bar 6
        (6, "resistance", "swing", 2018, 5, 6),
        (6, "resistance", "prev_day", 2015, None, 4),
        (6, "support", "swing", 1985, 2, 3),
        (6, "support", "swing", 1990, 5, 6),
        (6, "support", "prev_day", 1985, None, 4),
    ]


def test_known_levels_counts_the_last_lookback_bars_and_waits_for_confirmation():
    six = level_rows(levels_at([6], pivot_k=1, lookback=6))
    assert (6, "resistance", "swing", 2015, 1, 2) in six
    # with pivot_k=2 the swing low on bar 2 is known only on bar 4; bar 3 is no swing high (bar 1 is higher)
    assert level_rows(levels_at([3], pivot_k=2, lookback=6)) == []
    assert level_rows(levels_at([4], pivot_k=2, lookback=6)) == [
        (4, "resistance", "prev_day", 2015, None, 4),
        (4, "support", "swing", 1985, 2, 4),
        (4, "support", "prev_day", 1985, None, 4),
    ]


def test_known_levels_leaves_out_swings_from_hill_2_on_and_the_previous_day_when_switched_off():
    # hill 2 starts on bar 5, so the swings on bar 5 don't count
    assert level_rows(levels_at([6], hill2_start=5, pivot_k=1, lookback=5, prev_day=False)) == [
        (6, "resistance", "swing", 2012, 3, 4),
        (6, "support", "swing", 1985, 2, 3),
    ]


def test_known_levels_gives_each_level_its_merged_line():
    # with an ATR of 4: 2012 and 2015 merge at 2013.5, then 2018 is 4.5 away; 1985 twice, and 1990 is 5 away
    out = levels_at([6], atr_value=4, pivot_k=1, lookback=5)
    assert [(r.price, r.line, TIMES.get_loc(r.line_confirmed)) for r in out.itertuples()] == [
        (2012, 2013.5, 4),
        (2018, 2018, 6),
        (2015, 2013.5, 4),
        (1985, 1985, 4),
        (1990, 1990, 6),
        (1985, 1985, 4),
    ]


def test_known_levels_stops_on_a_time_that_is_not_a_bar():
    no_bar = pd.DatetimeIndex(["2024-01-10 20:10"], tz="UTC")
    with pytest.raises(ValueError, match="one of the bars"):
        known_levels(level_bars(), no_bar, TIMES[[0]], pd.Series(1.0, index=TIMES))


def odd_config() -> dict:
    """Numbers unlike the defaults, so a value passed to the wrong argument shows."""
    cfg = copy.deepcopy(CFG)
    cfg["indicators"].update(rsi_len=9, atr_len=21)
    cfg["pattern"].update(ob=65, os=25, max_gap=15, reset=45, peak_buf=2, entry_buf=3, entry_window=4)
    cfg["sr"].update(pivot_k=3, lookback=100, merge_atr=0.6, tol_atr=1.7, prev_day_levels=False, day_roll_utc_hour=21)
    return cfg


@pytest.mark.parametrize("cfg", [CFG, odd_config()], ids=["config", "odd numbers"])
def test_record_uses_the_config_numbers_on_both_sides(cfg):
    bars, _ = random_sr_bars(1500, seed=0)
    setups, levels = setup_record(bars, cfg)
    ind, pattern, sr = cfg["indicators"], cfg["pattern"], cfg["sr"]
    r, average_range = rsi(bars["close"], ind["rsi_len"]), atr(bars, ind["atr_len"])
    for side in ("short", "long"):
        direct = two_hill_setups(
            bars,
            r,
            side,
            pattern["ob"],
            pattern["os"],
            pattern["max_gap"],
            pattern["reset"],
            pattern["peak_buf"],
            pattern["entry_buf"],
            pattern["entry_window"],
        )
        direct = sr_filter(
            bars,
            direct,
            average_range,
            side,
            sr["enabled"],
            sr["pivot_k"],
            sr["lookback"],
            sr["merge_atr"],
            sr["tol_atr"],
            sr["prev_day_levels"],
            sr["day_roll_utc_hour"],
        ).dropna(subset=["outcome"])
        mine = setups[setups["side"] == side].set_index("known_at")
        assert len(direct) >= 5
        pd.testing.assert_frame_equal(
            mine[direct.columns], direct.rename_axis("known_at"), check_freq=False, check_names=False
        )
        expected = known_levels(
            bars,
            pd.DatetimeIndex(direct.index),
            pd.DatetimeIndex(direct["hill2_start"]),
            average_range,
            sr["pivot_k"],
            sr["lookback"],
            sr["merge_atr"],
            sr["prev_day_levels"],
            sr["day_roll_utc_hour"],
        )
        own = levels[levels["setup_id"].isin(mine["setup_id"])]
        ids = own["setup_id"].map(mine.reset_index().set_index("setup_id")["known_at"]).rename("at")
        pd.testing.assert_frame_equal(own.drop(columns="setup_id").reset_index(drop=True), expected.drop(columns="at"))
        assert ids.tolist() == expected["at"].tolist()
        # every line the filter kept is one of the lines on the setup's chart
        kept = mine.dropna(subset=["sr_price"])
        assert len(kept) > 0
        for setup in kept.itertuples():
            assert setup.sr_price in set(own.loc[own["setup_id"] == setup.setup_id, "line"])


def test_record_ids_order_and_trigger():
    bars, _ = random_sr_bars(1500, seed=0)
    setups, levels = setup_record(bars, CFG)
    assert list(setups.columns[:5]) == ["setup_id", "side", "outcome", "known_at", "trigger"]
    assert setups["setup_id"].is_unique
    assert setups["setup_id"].iloc[0] == f"{setups['side'].iloc[0]}-{setups['known_at'].iloc[0]:%Y-%m-%dT%H:%M}"
    assert setups["known_at"].is_monotonic_increasing
    triggered = setups["outcome"].isin(["signal", "sr"])
    assert {"signal", "sr", "max_gap"} <= set(setups["outcome"])
    assert setups["trigger"][triggered].eq(setups["known_at"][triggered]).all()
    assert setups["trigger"][~triggered].isna().all()
    assert set(levels["setup_id"]) == set(setups["setup_id"])
    assert set(levels["kind"]) == {"resistance", "support"}
    assert set(levels["source"]) == {"swing", "prev_day"}


def test_record_never_looks_ahead():
    """CLAUDE.md rule 10: the record from bars cut at any point is the full record up to that point."""
    bars, _ = random_sr_bars(400, seed=3)
    full_setups, full_levels = setup_record(bars, CFG)
    assert full_setups["side"].nunique() == 2
    assert len(full_setups) >= 5
    # cutting right at a setup, or a bar either side, shows a value that used later bars; every 7th bar
    # also shows a setup that later bars wrongly took away
    at_setups = bars.index.get_indexer(pd.Index(full_setups["known_at"]))
    cuts = {n for row in at_setups for n in (row, row + 1, row + 2)} | set(range(1, len(bars) + 1, 7))
    for n in sorted(cuts & set(range(1, len(bars) + 1))):
        setups, levels = setup_record(bars.iloc[:n], CFG)
        expected = full_setups[full_setups["known_at"] <= bars.index[n - 1]]
        pd.testing.assert_frame_equal(setups, expected.reset_index(drop=True))
        expected_levels = full_levels[full_levels["setup_id"].isin(expected["setup_id"])]
        pd.testing.assert_frame_equal(levels, expected_levels.reset_index(drop=True))
