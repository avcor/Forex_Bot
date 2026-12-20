from collections.abc import Callable

import pandas as pd


def assert_no_lookahead(calculate: Callable, bars: pd.DataFrame) -> None:
    """CLAUDE.md rule 10: cutting off the future must not change any value before the cut."""
    full = calculate(bars)
    assert full.notna().to_numpy().any(), "nothing was calculated, so this would prove nothing"
    for n in range(1, len(bars)):
        until_now = calculate(bars.iloc[:n])
        if isinstance(full, pd.Series):
            pd.testing.assert_series_equal(until_now, full.iloc[:n], check_freq=False)
        else:
            pd.testing.assert_frame_equal(until_now, full.iloc[:n], check_freq=False)
