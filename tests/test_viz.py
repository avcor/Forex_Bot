import io

import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_rgba

from forex_bot.data import load_config
from forex_bot.detector import setup_record
from forex_bot.indicators import rsi
from forex_bot.viz import LINE, RESISTANCE, SUPPORT, blind_chart, blind_sample
from test_detector import random_sr_bars

CFG = load_config("configs/rsi_2hills.yaml")
SPREAD = 0.5


@pytest.fixture(scope="module")
def recorded() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame]:
    """Bid and ask bars, their RSI, and the record of their setups."""
    bid, _ = random_sr_bars(1500, seed=0)
    setups, levels = setup_record(bid, CFG)
    bars = pd.concat([bid.add_prefix("bid_"), (bid + SPREAD).add_prefix("ask_")], axis=1).assign(spread_close=SPREAD)
    return bars, rsi(bid["close"]), setups, levels


def draw(recorded, setup: pd.Series, bars: pd.DataFrame | None = None):
    full, r, _, levels = recorded
    bars = full if bars is None else bars
    own = levels[levels["setup_id"] == setup["setup_id"]]
    return blind_chart(bars, r.reindex(bars.index), setup, own, CFG, "Chart 01")


def pixels(figure) -> bytes:
    out = io.BytesIO()
    figure.savefig(out, dpi=40)
    return out.getvalue()


def one_of_each(setups: pd.DataFrame) -> pd.DataFrame:
    """The last setup of every outcome on both sides, away from the start of the data."""
    return setups.groupby(["side", "outcome"]).tail(1)


def test_chart_never_shows_a_later_bar(recorded):
    """CLAUDE.md rule 10: whatever happens after known_at, the picture is the same."""
    bars, _, setups, _ = recorded
    for _, setup in one_of_each(setups).iterrows():
        later = bars.index > setup["known_at"]
        changed = bars.copy()
        changed.loc[later] *= 3
        assert pixels(draw(recorded, setup)) == pixels(draw(recorded, setup, changed)), setup["setup_id"]
        assert pixels(draw(recorded, setup)) == pixels(draw(recorded, setup, bars[~later])), setup["setup_id"]


def test_last_candle_is_the_bar_the_setup_was_known_at(recorded):
    bars, r, setups, _ = recorded
    for _, setup in one_of_each(setups).iterrows():
        price_axes, rsi_axes = draw(recorded, setup).axes
        rsi_line = rsi_axes.lines[-1].get_ydata()
        assert rsi_line[-1] == r[setup["known_at"]]
        candles = price_axes.containers[0]
        assert len(candles) == len(rsi_line)
        known = bars.loc[setup["known_at"]]
        body = candles[-1]
        assert body.get_y() == min(known["bid_open"], known["bid_close"])
        assert body.get_height() == pytest.approx(abs(known["bid_open"] - known["bid_close"]))


def test_chart_does_not_give_away_the_answer(recorded):
    _, _, setups, _ = recorded
    setup = setups[setups["outcome"] == "signal"].iloc[-1]
    other = setup.copy()
    other["outcome"], other["trigger"] = "sr", pd.NaT
    other[["sr_price", "sr_confirmed"]] = [np.nan, pd.NaT]
    assert pixels(draw(recorded, setup)) == pixels(draw(recorded, other))


def test_every_level_is_marked_and_its_line_is_solid_only_once_known(recorded):
    bars, _, setups, levels = recorded
    for _, setup in one_of_each(setups).iterrows():
        price_axes, rsi_axes = draw(recorded, setup).axes
        first = bars.index.get_loc(setup["known_at"]) + 1 - len(rsi_axes.lines[-1].get_ydata())
        assert first >= 0
        own = levels[levels["setup_id"] == setup["setup_id"]]
        assert len(own) > 0
        solid = [
            (collection.get_segments()[0][0][1], collection.get_segments()[0][0][0])
            for collection in price_axes.collections
            if tuple(collection.get_color()[0]) == to_rgba(LINE) and collection.get_linewidth()[0] == 2
        ]
        expected = {(r.line, bars.index.get_loc(r.line_confirmed) - first) for r in own.itertuples()}
        assert sorted(solid) == sorted(expected)
        look = {
            ("resistance", "swing"): ("v", RESISTANCE),
            ("support", "swing"): ("^", SUPPORT),
            ("resistance", "prev_day"): ("D", RESISTANCE),
            ("support", "prev_day"): ("D", SUPPORT),
        }
        marked = [
            (line.get_ydata()[0], line.get_xdata()[0], line.get_marker(), line.get_color())
            for line in price_axes.lines
            if line.get_marker() in ("v", "^", "D")
        ]
        assert sorted(marked) == sorted(
            (
                r.price,
                bars.index.get_loc(r.swing_time if r.source == "swing" else r.confirmed) - first,
                *look[r.kind, r.source],
            )
            for r in own.itertuples()
        )


def test_chart_goes_back_over_the_whole_lookback(recorded):
    bars, _, setups, _ = recorded
    setup = setups.iloc[-1]
    assert bars.index.get_loc(setup["known_at"]) > 400
    shown = len(draw(recorded, setup).axes[1].lines[-1].get_ydata())
    assert shown >= CFG["sr"]["lookback"] + CFG["sr"]["pivot_k"]


def test_chart_stops_on_levels_of_another_setup(recorded):
    bars, r, setups, levels = recorded
    with pytest.raises(ValueError, match="another setup"):
        blind_chart(bars, r, setups.iloc[-1], levels, CFG, "Chart 01")


def made_up_setups() -> pd.DataFrame:
    outcomes = ["signal"] * 50 + ["sr"] * 10 + ["max_gap"] * 10
    return pd.DataFrame({"setup_id": [f"s{i}" for i in range(70)], "outcome": outcomes})


def test_sample_has_the_wanted_numbers_mixed_together():
    sample = blind_sample(made_up_setups(), 30, 10, np.random.default_rng(1))
    accepted = sample["outcome"] == "signal"
    assert (accepted.sum(), (~accepted).sum()) == (30, 10)
    assert sample["setup_id"].is_unique
    assert not accepted.iloc[:30].all()


def test_sample_repeats_with_the_seed_and_changes_with_it():
    first, again, other = (
        blind_sample(made_up_setups(), 30, 10, np.random.default_rng(seed))["setup_id"].tolist() for seed in (1, 1, 2)
    )
    assert first == again
    assert first != other


def test_sample_stops_when_there_are_too_few():
    with pytest.raises(ValueError, match="30 rejected wanted"):
        blind_sample(made_up_setups(), 30, 30, np.random.default_rng(1))
