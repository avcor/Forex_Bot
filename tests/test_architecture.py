import ast
from pathlib import Path

import forex_bot

# CLAUDE.md rule 40: a module imports only from modules to its left.
LAYERS = ["data", "indicators", "detector", "backtest", "report", "viz"]


def imported_modules(source: str) -> set[str]:
    """The forex_bot modules a file imports."""
    found = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            package = "forex_bot." if node.level else ""
            base = package + (node.module or "")
            names = [base, *(f"{base.rstrip('.')}.{alias.name}" for alias in node.names)]
        else:
            continue
        found |= {name.split(".")[1] for name in names if name.startswith("forex_bot.")}
    return found & set(LAYERS)


def test_modules_import_only_from_their_left():
    for path in Path(forex_bot.__file__).parent.glob("*.py"):
        if path.stem == "__init__":
            continue
        assert path.stem in LAYERS, f"{path.name} has no place in the layer order; add it to LAYERS and rule 40"
        allowed = set(LAYERS[: LAYERS.index(path.stem)])
        wrong = imported_modules(path.read_text()) - allowed
        assert not wrong, f"{path.name} must not import {sorted(wrong)}"


def test_every_way_of_importing_is_seen():
    for line in (
        "import forex_bot.backtest",
        "from forex_bot.backtest import run",
        "from forex_bot import backtest",
        "from .backtest import run",
        "from . import backtest",
    ):
        assert imported_modules(line) == {"backtest"}, line
