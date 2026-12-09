"""Dependency-free task definitions (importable without the simulator)."""

COLORS = ("red", "blue")
TRAYS = ("left", "right")
COMBOS = [(c, t) for c in COLORS for t in TRAYS]  # instruction idx: 0 red-left, 1 red-right, 2 blue-left, 3 blue-right


def instruction_text(color: str, tray: str) -> str:
    return f"Put the {color} cube in the {tray} tray."
