"""Rendering for the command line. Roadmap Chunk 7.1 tasks 2, 3 and 4.

Kept separate from `cli.py` so that *what a result looks like* and *how a
command is wired* can change independently -- and so the exit-code policy is
one testable function rather than a `raise typer.Exit` scattered through six
command bodies.

Everything here is pure: a function takes a `ScanResult` (or a list of them)
and either returns a value or writes to a `Console` it was handed. Nothing
constructs its own console, opens a database, or decides to exit. That is what
makes the table-rendering tests above assertions about strings rather than
about process behaviour.

The rendering rules enforced here are the ones `docs/scan_result_contract.md`
sets out: branch on `verdict` and never on a probability, never recompute the
verdict against a hardcoded 0.5, show both model scores separately, and treat
an empty rule list as "nothing fired" rather than "safe".
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from voxa.core.features.spec import FEATURE_NAMES
from voxa.core.models.scan_result import ScanResult

# Task 4: meaningful exit codes, so the tool composes into scripts.
EXIT_BENIGN = 0
EXIT_RANSOMWARE = 1
EXIT_ERROR = 2

# Chunk 7.2 task 6 requires this line in the GUI; the proposal's wording applies
# just as much to a terminal, and keeping one constant means the two interfaces
# cannot drift into saying different things about what VOXA is.
CAUTION = (
    "VOXA is a research tool for pre-execution triage, not a replacement for "
    "commercial antivirus. A benign verdict is not a guarantee."
)

_VERDICT_STYLE = {
    "ransomware": "bold white on red",
    "benign": "bold white on green",
    "error": "bold white on yellow",
}

_VERDICT_WORD = {
    "ransomware": "RANSOMWARE",
    "benign": "BENIGN",
    "error": "ERROR",
}


def verdict_text(verdict: str) -> Text:
    """A coloured badge. Falls back to plain text for an unknown verdict rather
    than raising -- a renderer should not be the thing that crashes on a value
    the contract later adds."""
    return Text(
        f" {_VERDICT_WORD.get(verdict, verdict.upper())} ",
        style=_VERDICT_STYLE.get(verdict, "bold"),
    )


def exit_code_for(result: ScanResult) -> int:
    if result.verdict == "ransomware":
        return EXIT_RANSOMWARE
    if result.verdict == "error":
        return EXIT_ERROR
    return EXIT_BENIGN


def exit_code_for_batch(results: Sequence[ScanResult]) -> int:
    """Worst finding wins, with a detection outranking a failure: a script that
    gets exit 1 should go and look, and "one file failed to parse" must not
    mask "one file was flagged". An empty batch is not an error -- an empty
    directory is a legitimate outcome, reported in the summary line."""
    verdicts = {result.verdict for result in results}
    if "ransomware" in verdicts:
        return EXIT_RANSOMWARE
    if "error" in verdicts:
        return EXIT_ERROR
    return EXIT_BENIGN


def format_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.1f} MB"


def format_probability(value: float) -> str:
    return f"{value:.4f}"


def result_json(result: ScanResult) -> dict[str, Any]:
    """Task 2's machine-readable form. `mode="json"` so datetimes become ISO
    strings and tuples become lists -- the output validates against
    `docs/scan_result_schema.json` and re-parses into an equal `ScanResult`,
    which is the contract test's criterion."""
    return result.model_dump(mode="json")


def render_result(
    result: ScanResult,
    console: Console,
    show_features: bool = False,
    show_caution: bool = True,
) -> None:
    """Task 2: verdict, confidence, per-model scores and top explanation
    features. An error result takes the short path -- there is no confidence to
    report and printing zeros beside the word ERROR would read as a measurement
    rather than a placeholder."""
    if result.verdict == "error":
        _render_error(result, console)
        return

    header = Text.assemble(
        verdict_text(result.verdict),
        "  ",
        (result.file_name, "bold"),
        f"  ({format_size(result.file_size)})",
    )
    console.print(Panel(header, expand=False, border_style="dim"))

    summary = Table(show_header=False, box=None, padding=(0, 2, 0, 0))
    summary.add_column(style="dim")
    summary.add_column()
    summary.add_row("Confidence", f"{result.ensemble_confidence:.1%} (calibrated)")
    # Both model scores separately, so the hybrid design is visible rather than
    # hidden behind one blended number.
    summary.add_row("XGBoost", format_probability(result.xgb_probability))
    summary.add_row("TabNet", format_probability(result.tabnet_probability))
    summary.add_row(
        "Models",
        "agree" if result.models_agreed else Text("DISAGREE", style="bold yellow"),
    )
    summary.add_row("SHA-256", result.sha256 or "unavailable")
    summary.add_row("Scanned", result.scanned_at.isoformat(sep=" ", timespec="seconds"))
    summary.add_row("Duration", f"{result.duration_ms:.0f} ms")
    summary.add_row("Model / spec", f"{result.model_version} / {result.spec_version}")
    console.print(summary)

    _render_explanations(result, console)
    _render_rules(result, console)

    if show_features:
        _render_features(result, console)

    if show_caution:
        console.print()
        console.print(Text(CAUTION, style="dim italic"))


def _render_error(result: ScanResult, console: Console) -> None:
    header = Text.assemble(verdict_text("error"), "  ", (result.file_name, "bold"))
    console.print(Panel(header, expand=False, border_style="dim"))
    # Already a short, non-technical `user_message` from voxa/core/exceptions.py
    # -- safe to print verbatim, and never a stack trace (task 5).
    console.print(f"  {result.error_message or 'The file could not be analyzed.'}")
    if result.sha256:
        console.print(Text(f"  SHA-256 {result.sha256}", style="dim"))


def _render_explanations(result: ScanResult, console: Console) -> None:
    if not result.explanations:
        return
    console.print()
    console.print(Text("Why:", style="bold"))
    table = Table(show_header=True, header_style="dim", box=None, padding=(0, 2, 0, 0))
    table.add_column("#", width=2)
    table.add_column("Feature")
    table.add_column("SHAP", justify="right")
    table.add_column("Explanation")
    for entry in result.explanations:
        # Sign, not just magnitude: positive pushes toward ransomware.
        direction = "red" if entry.attribution_value > 0 else "green"
        table.add_row(
            str(entry.rank),
            entry.feature_name,
            Text(f"{entry.attribution_value:+.4f}", style=direction),
            entry.rendered_text,
        )
    console.print(table)


def _render_rules(result: ScanResult, console: Console) -> None:
    """Shown alongside the model output, never instead of it. The "nothing
    fired" wording matters: an empty list is not a clean bill of health, and
    `voxa/core/rules.py` says so in its own docstring."""
    console.print()
    console.print(Text("Suspicious characteristics:", style="bold"))
    if not result.suspicious_characteristics:
        console.print(Text("  None of the heuristics fired (not the same as 'safe').", style="dim"))
        return
    for finding in result.suspicious_characteristics:
        console.print(f"  - {finding}")


def _render_features(result: ScanResult, console: Console) -> None:
    """The full 23 in frozen order, with the ones the model ignored marked as such.

    A feature that was constant across the training split is replaced with the training
    constant before either model runs (ADR 0004), so its real value -- shown here,
    because that is what the analyst asked for -- had no influence on the verdict
    printed above it. Printing `image_base 5368709120` beside a confidence score and
    saying nothing implies the one informed the other.

    The marking is omitted rather than guessed when no bundle is loaded in this process:
    `unused_feature_names()` does not force a model load just to label a column.
    """
    if not result.features:
        return
    from voxa.core.inference.engine import unused_feature_names

    unused = set(unused_feature_names())
    console.print()
    table = Table(title="Extracted features (frozen order)", title_style="bold", box=None)
    table.add_column("#", justify="right", style="dim", width=3)
    table.add_column("Feature")
    table.add_column("Value", justify="right")
    table.add_column("Used by model")
    for index, name in enumerate(FEATURE_NAMES):
        value = result.features[name]
        rendered = f"{value:.4f}" if value % 1 else f"{int(value)}"
        is_unused = name in unused
        style = "dim" if is_unused else None
        table.add_row(
            str(index),
            Text(name, style=style) if style else name,
            Text(rendered, style=style) if style else rendered,
            Text("no — constant in training", style="dim") if is_unused else "yes",
        )
    console.print(table)
    if unused:
        console.print(
            Text(
                f"{len(unused)} feature(s) were constant across the training split and are "
                "replaced with the training constant before either model runs, so the "
                "values above are real but did not affect the verdict "
                "(docs/adr/0004-constant-feature-neutralisation.md).",
                style="dim",
            )
        )


def render_history(results: Sequence[ScanResult], console: Console) -> None:
    """Task 2's table form for FR-9. `scan_id` is deliberately absent: the
    repository returns `ScanResult`s, which carry no primary key, so `show`
    and `export` take the id the user already has from the database rather
    than one invented for display. `history --json` carries the full records."""
    if not results:
        console.print(Text("No scans in history.", style="dim"))
        return

    table = Table(box=None, header_style="bold dim")
    table.add_column("Scanned")
    table.add_column("File")
    table.add_column("Verdict")
    table.add_column("Conf.", justify="right")
    table.add_column("XGB", justify="right")
    table.add_column("TabNet", justify="right")
    table.add_column("SHA-256")

    for result in results:
        confidence = "-" if result.verdict == "error" else f"{result.ensemble_confidence:.1%}"
        xgb = "-" if result.verdict == "error" else format_probability(result.xgb_probability)
        tabnet = "-" if result.verdict == "error" else format_probability(result.tabnet_probability)
        table.add_row(
            result.scanned_at.isoformat(sep=" ", timespec="seconds"),
            result.file_name,
            verdict_text(result.verdict),
            confidence,
            xgb,
            tabnet,
            (result.sha256[:16] + "...") if result.sha256 else "unavailable",
        )
    console.print(table)


def render_summary(results: Sequence[ScanResult], console: Console) -> None:
    """Task 3's end-of-run summary: counts by verdict and failures."""
    counts = Counter(result.verdict for result in results)
    total = len(results)
    console.print()
    console.print(
        Text.assemble(
            (f"{total} file(s) scanned", "bold"),
            "  -  ",
            (f"{counts.get('ransomware', 0)} flagged", "red"),
            ", ",
            (f"{counts.get('benign', 0)} benign", "green"),
            ", ",
            (f"{counts.get('error', 0)} failed", "yellow"),
        )
    )
    failures = [r for r in results if r.verdict == "error"]
    if failures:
        console.print(Text("Failed files:", style="bold yellow"))
        for failure in failures:
            console.print(f"  - {failure.file_name}: {failure.error_message}")


__all__ = [
    "CAUTION",
    "EXIT_BENIGN",
    "EXIT_ERROR",
    "EXIT_RANSOMWARE",
    "exit_code_for",
    "exit_code_for_batch",
    "format_probability",
    "format_size",
    "render_history",
    "render_result",
    "render_summary",
    "result_json",
    "verdict_text",
]
