"""Colours and spacing for the desktop interface. Roadmap Chunk 7.2 task 3.

The verdict colours are the same *semantics* the terminal uses (red flagged,
green benign, amber failed) expressed as hex rather than Rich style strings --
`voxa/ui/formatters.py` cannot share the literals because the two toolkits take
different types, but the mapping from verdict to meaning is the thing that must
not diverge, and a test asserts both cover exactly the three verdict states.

Attribution colours deliberately reuse the verdict palette: a SHAP value that
pushes toward ransomware is drawn in the ransomware colour, so a user does not
have to learn a second colour language to read the chart.
"""

from __future__ import annotations

# Verdict palette. Chosen for contrast against a light window background and to
# stay distinguishable in the most common form of colour blindness, where red
# and green are confused -- which is why the badge also carries the verdict in
# words and the gauge carries a number, rather than relying on colour alone.
#
# Keyed `str`, not `Verdict`, although every key below *is* a verdict: the
# lookup helpers take whatever string a result carries and fall back for an
# unknown one, which is the whole point of them. A `dict[Verdict, str]` would
# make every one of those lookups a type error silenced by an ignore comment.
# `tests/integration/test_gui.py` asserts the keys are exactly the three
# verdicts, so the narrowing is enforced where it belongs.
VERDICT_COLORS: dict[str, str] = {
    "ransomware": "#b3261e",
    "benign": "#1b6b3a",
    "error": "#8a5a00",
}

VERDICT_BACKGROUNDS: dict[str, str] = {
    "ransomware": "#fce8e6",
    "benign": "#e6f4ea",
    "error": "#fef7e0",
}

VERDICT_WORDS: dict[str, str] = {
    "ransomware": "RANSOMWARE",
    "benign": "BENIGN",
    "error": "COULD NOT SCAN",
}

# Signed SHAP contributions, drawn in the palette of the verdict they argue for.
PUSHES_TOWARD_RANSOMWARE = VERDICT_COLORS["ransomware"]
PUSHES_TOWARD_BENIGN = VERDICT_COLORS["benign"]

TEXT_MUTED = "#5f6368"
BORDER = "#dadce0"
SURFACE = "#ffffff"
SURFACE_ALT = "#f8f9fa"

GAP = 12
PAD = 16


def verdict_color(verdict: str) -> str:
    """Falls back to muted grey rather than raising, so a verdict state added to
    the contract later renders plainly instead of crashing the window."""
    return VERDICT_COLORS.get(verdict, TEXT_MUTED)


def verdict_background(verdict: str) -> str:
    return VERDICT_BACKGROUNDS.get(verdict, SURFACE_ALT)


def verdict_word(verdict: str) -> str:
    return VERDICT_WORDS.get(verdict, verdict.upper())


__all__ = [
    "BORDER",
    "GAP",
    "PAD",
    "PUSHES_TOWARD_BENIGN",
    "PUSHES_TOWARD_RANSOMWARE",
    "SURFACE",
    "SURFACE_ALT",
    "TEXT_MUTED",
    "VERDICT_BACKGROUNDS",
    "VERDICT_COLORS",
    "VERDICT_WORDS",
    "verdict_background",
    "verdict_color",
    "verdict_word",
]
