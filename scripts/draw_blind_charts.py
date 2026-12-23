"""Draw the blind charts of plan §5.1: 30 random detections and 10 random rejected setups, development data only.

Usage:
    uv run python scripts/draw_blind_charts.py --seed N
    -> data/blind_charts/seed_<N>/charts/01.png ... 40.png  (label these)
    -> data/blind_charts/seed_<N>/answer_key.csv            (what the bot decided; open it after labelling)

The charts don't say which setups the bot accepted. A failed check needs a new seed, and setups in the
answer key of another seed's folder are left out, because the rules were changed to fit those. The same
seed with the same other folders draws the same charts. An existing folder is never overwritten, because
its charts may already be labelled.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from forex_bot import indicators
from forex_bot.data import load_config, load_split, side
from forex_bot.detector import setup_record
from forex_bot.viz import blind_chart, blind_sample

REPO = Path(__file__).resolve().parent.parent
DETECTIONS, REJECTED = 30, 10  # plan §5.1
DPI = 100


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    seed = ap.parse_args().seed
    out = REPO / "data" / "blind_charts" / f"seed_{seed}"
    if out.exists():
        raise SystemExit(f"{out} already exists; use a new seed")

    cfg = load_config(REPO / "configs" / "rsi_2hills.yaml")
    bars = load_split(cfg, "dev")
    bid = side(bars, "bid")
    rsi = indicators.rsi(bid["close"], cfg["indicators"]["rsi_len"])
    setups, levels = setup_record(bid, cfg)
    # by hill 2, because a rule change can move the bar where a setup is settled, and with it the setup_id
    hill2 = ["side", "hill2_start"]
    keys = [
        pd.read_csv(path, usecols=hill2, parse_dates=["hill2_start"]) for path in out.parent.glob("*/answer_key.csv")
    ]
    labelled = pd.MultiIndex.from_frame(pd.concat([setups[hill2].head(0), *keys]))
    is_new = ~pd.MultiIndex.from_frame(setups[hill2]).isin(labelled)
    sample = blind_sample(setups[is_new], DETECTIONS, REJECTED, np.random.default_rng(seed))
    sample.insert(0, "chart", [f"{number:02d}" for number in range(1, len(sample) + 1)])

    (out / "charts").mkdir(parents=True)
    for _, setup in sample.iterrows():
        own_levels = levels[levels["setup_id"] == setup["setup_id"]]
        figure = blind_chart(bars, rsi, setup, own_levels, cfg, f"Chart {setup['chart']}")
        figure.savefig(out / "charts" / f"{setup['chart']}.png", dpi=DPI)
    sample.to_csv(out / "answer_key.csv", index=False)
    print(f"{len(sample)} charts from {bars.index[0]:%Y-%m-%d} to {bars.index[-1]:%Y-%m-%d} in {out / 'charts'}")


if __name__ == "__main__":
    main()
