# forex-bot

Tests rule-based XAUUSD strategies on historical bid/ask data. Research only: it never places a trade.

The first strategy is **RSI 2 Hills**: when RSI makes two peaks above 70 near resistance, go short; the mirror goes long.

## Start
Needs [uv](https://docs.astral.sh/uv/). It installs the right Python by itself.
```bash
uv sync
tool/git/setup.sh
tool/check.sh
```

## Data
The tests need no data. Real runs read one file a year, `XAUUSD_<year>_S10.csv`: 10-second bid and ask bars in UTC.
The folder is `data.dir` in `configs/rsi_2hills.yaml`. Market data is never committed.

```python
from forex_bot.data import load_config, load_split, side

cfg = load_config("configs/rsi_2hills.yaml")
bars = load_split(cfg, "dev", "30min")  # 2015-2021
bid = side(bars, "bid")  # plain open/high/low/close
```

## Layout
| Path | What it does |
|---|---|
| `src/forex_bot/data.py` | Load and check the yearly files, combine bars into any timeframe |
| `src/forex_bot/indicators.py` | RSI, ATR and SMA; swing highs and lows; the previous day's high and low |
| `src/forex_bot/detector.py` | RSI hills, every two-hill setup with its outcome (signal or why it was cancelled), the S/R filter with the merged line each signal was near (`sr.enabled` in the config turns it on or off), and the record of every setup with every resistance and support known at it, for shorts and longs |
| `src/forex_bot/viz.py` | Draw a recorded setup as a chart that stops where its outcome was known, and pick random setups to label |
| `configs/` | Strategy settings |
| `scripts/` | Command-line tools, such as building the yearly files from ticks and drawing the blind charts |
| `tests/` | Tests, on made-up data |
| `tool/` | The checks and git hooks |

## Contributing
[CONTRIBUTING.md](CONTRIBUTING.md) covers branches and commits, [CLAUDE.md](CLAUDE.md) the code rules.
