"""The `voxa` command. Roadmap Chunk 7.1.

Every capability the GUI will have, scriptable: `scan`, `scan-dir`, `history`,
`show`, `export`, `version`. Rendering lives in `voxa/ui/formatters.py`; this
module is wiring, error mapping and exit codes.

Two decisions worth stating, because both are invisible until they bite:

**Machine-readable output is kept clean.** With `--json`, the JSON document is
the only thing on stdout -- progress bars, warnings and the caution line all go
to stderr. Otherwise `voxa scan f.exe --json | jq` would break on a progress
bar, which defeats the point of having the flag (task 2).

**No stack trace ever reaches the user** (task 5). Every command body runs
inside `error_boundary`, which maps known failures to the short
`user_message` that `voxa/core/exceptions.py` already carries for exactly this
purpose, and unknown ones to a single line plus a pointer to `--verbose`. The
traceback is available, but only when asked for.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Annotated, get_args

import typer
from rich.console import Console
from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn

from voxa.core.models.scan_result import SCAN_RESULT_SCHEMA_VERSION, ScanResult, Verdict
from voxa.db.repository import ScanRepository
from voxa.db.session import open_repository
from voxa.ui.formatters import (
    CAUTION,
    EXIT_ERROR,
    exit_code_for,
    exit_code_for_batch,
    render_history,
    render_result,
    render_summary,
    result_json,
)
from voxa.ui.messages import failure_message

app = typer.Typer(
    name="voxa",
    help=(
        "Pre-execution ransomware detection for Windows PE files. "
        "VOXA analyses files statically and never executes them."
    ),
    no_args_is_help=True,
    add_completion=False,
)

# Only these are scanned by `scan-dir`. Matching on suffix rather than sniffing
# every file keeps a directory scan from hashing gigabytes of unrelated data;
# `scan` on a single file has no such filter, so an oddly-named PE can still be
# scanned deliberately.
SCANNABLE_SUFFIXES = (".exe", ".dll")

# Derived from the frozen contract rather than retyped, so a fourth verdict
# would become selectable here the moment the contract allowed it.
VERDICT_CHOICES: tuple[str, ...] = get_args(Verdict)

JsonOption = Annotated[
    bool,
    typer.Option("--json", help="Emit JSON on stdout and nothing else."),
]
VerboseOption = Annotated[
    bool,
    typer.Option("--verbose", "-v", help="Show the full traceback if something fails."),
]
DbOption = Annotated[
    Path | None,
    typer.Option("--db", help="Scan-history database. Defaults to the per-user path."),
]


@dataclass(frozen=True)
class Outputs:
    """Three streams, not two, because `--json` needs to move *human* output to
    stderr while the JSON document itself still goes to stdout. Conflating
    "where prose goes" with "where data goes" is how `voxa scan f.exe --json |
    jq` ends up reading an empty stdout."""

    human: Console  # prose and tables: stdout normally, stderr under --json
    err: Console  # errors, warnings and the progress bar: always stderr
    data: Console  # the JSON document: always stdout


def _outputs(json_output: bool) -> Outputs:
    err = Console(stderr=True)
    data = Console()
    return Outputs(human=err if json_output else data, err=err, data=data)


@contextmanager
def error_boundary(err: Console, verbose: bool) -> Iterator[None]:
    """Task 5. The wording comes from `voxa/ui/messages.py`, which the GUI uses
    too (Chunk 7.2 task 7 is the same requirement) -- mapping exceptions to
    words separately in each interface would guarantee the two eventually
    disagree about what the same failure is called. All this adds is the
    terminal's prefix, colour and `--verbose` traceback."""
    try:
        yield
    except typer.Exit:
        raise
    except Exception as exc:
        failure = failure_message(exc)
        label = "Unexpected error" if failure.unexpected else "Error"
        err.print(f"[red]{label}:[/red] {failure.message}")
        if failure.hint:
            err.print(f"[dim]{failure.hint}[/dim]")
        if verbose:
            err.print_exception()
        elif failure.unexpected:
            err.print("[dim]Re-run with --verbose for the full traceback.[/dim]")
        raise typer.Exit(EXIT_ERROR) from exc


def build_scan_service(repository: ScanRepository | None):
    """The seam the tests replace. Imported lazily because constructing a
    `ScanService` loads the booster, the TabNet archive, two calibrators and a
    SHAP explainer -- `voxa version` and `voxa history` must not pay for that,
    and importing at module scope would make them."""
    from voxa.services.scan_service import ScanService

    return ScanService(repository=repository)


def _discover(directory: Path, recursive: bool) -> list[Path]:
    pattern = "**/*" if recursive else "*"
    return sorted(
        path
        for path in directory.glob(pattern)
        if path.is_file() and path.suffix.lower() in SCANNABLE_SUFFIXES
    )


def _emit_json(console: Console, payload: object) -> None:
    """`print_json` would re-wrap and re-highlight; a plain write keeps stdout
    byte-for-byte parseable."""
    console.file.write(json.dumps(payload, indent=2) + "\n")


# -- commands --------------------------------------------------------------


@app.command()
def scan(
    path: Annotated[Path, typer.Argument(help="The .exe or .dll to analyse.")],
    json_output: JsonOption = False,
    verbose: VerboseOption = False,
    features: Annotated[
        bool, typer.Option("--features", help="Also print the full 23-feature table.")
    ] = False,
    save: Annotated[
        bool, typer.Option("--save/--no-save", help="Record the scan in history.")
    ] = True,
    db: DbOption = None,
):
    """Scan one file. Exit code 0 benign, 1 ransomware, 2 error."""
    o = _outputs(json_output)
    with error_boundary(o.err, verbose):
        # Both checks are here rather than left to the extractor so the message
        # names the actual problem: `extract_features` on a missing path raises
        # an OSError whose text is about opening a file, and on a directory it
        # would report "not a Windows executable", neither of which tells the
        # user what to do differently.
        if not path.exists():
            o.err.print(f"[red]Error:[/red] {path} does not exist.")
            raise typer.Exit(EXIT_ERROR)
        if path.is_dir():
            o.err.print(
                f"[red]Error:[/red] {path} is a directory. Use `voxa scan-dir` to scan a folder."
            )
            raise typer.Exit(EXIT_ERROR)

        with _maybe_repository(save, db) as repository:
            result = build_scan_service(repository).scan(path)

        if json_output:
            _emit_json(o.data, result_json(result))
        else:
            render_result(result, o.human, show_features=features)

        raise typer.Exit(exit_code_for(result))


@app.command("scan-dir")
def scan_dir(
    directory: Annotated[Path, typer.Argument(help="The folder to analyse.")],
    recursive: Annotated[
        bool, typer.Option("--recursive", "-r", help="Include subdirectories.")
    ] = False,
    json_output: JsonOption = False,
    verbose: VerboseOption = False,
    save: Annotated[
        bool, typer.Option("--save/--no-save", help="Record each scan in history.")
    ] = True,
    db: DbOption = None,
):
    """Scan every .exe and .dll in a folder.

    Exit code is the worst finding: 1 if anything was flagged, else 2 if
    anything failed, else 0. A detection outranks a failure so that one
    unparseable file cannot mask a flagged one.
    """
    o = _outputs(json_output)
    with error_boundary(o.err, verbose):
        if not directory.is_dir():
            o.err.print(f"[red]Error:[/red] {directory} is not a folder.")
            raise typer.Exit(EXIT_ERROR)

        paths = _discover(directory, recursive)
        if not paths:
            suffixes = " or ".join(SCANNABLE_SUFFIXES)
            o.err.print(f"No {suffixes} files found in {directory}.")
            if json_output:
                _emit_json(o.data, [])
            raise typer.Exit(exit_code_for_batch([]))

        results = _scan_with_progress(paths, o.err, save, db, quiet=json_output)

        if json_output:
            _emit_json(o.data, [result_json(result) for result in results])
        else:
            for result in results:
                render_result(result, o.human, show_caution=False)
                o.human.print()
            render_summary(results, o.human)
            o.human.print()
            o.human.print(f"[dim italic]{CAUTION}[/dim italic]")

        raise typer.Exit(exit_code_for_batch(results))


def _scan_with_progress(
    paths: Sequence[Path],
    err: Console,
    save: bool,
    db: Path | None,
    quiet: bool,
) -> list[ScanResult]:
    """Task 3's progress bar. It renders on stderr even in human mode, because
    a bar interleaved with result panels on stdout is unreadable and because
    `--json` must leave stdout alone."""
    with _maybe_repository(save, db) as repository:
        service = build_scan_service(repository)
        if quiet:
            return service.scan_batch(paths)

        with Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            TextColumn("{task.fields[current]}"),
            console=err,
            transient=True,
        ) as progress:
            task = progress.add_task("Scanning", total=len(paths), current="")

            def advance(index: int, total: int, result: ScanResult) -> None:
                progress.update(task, completed=index, current=result.file_name)

            return service.scan_batch(paths, progress=advance)


@contextmanager
def _maybe_repository(save: bool, db: Path | None) -> Iterator[ScanRepository | None]:
    if not save:
        yield None
        return
    with open_repository(db) as repository:
        yield repository


@app.command()
def history(
    limit: Annotated[int, typer.Option("--limit", "-n", help="How many scans to show.")] = 20,
    verdict: Annotated[
        str | None,
        typer.Option("--verdict", help="Only ransomware, benign or error."),
    ] = None,
    json_output: JsonOption = False,
    verbose: VerboseOption = False,
    db: DbOption = None,
):
    """List recent scans, newest first (FR-9)."""
    o = _outputs(json_output)
    with error_boundary(o.err, verbose):
        if verdict is not None and verdict not in VERDICT_CHOICES:
            o.err.print(
                f"[red]Error:[/red] unknown verdict {verdict!r}. "
                f"Choose one of {', '.join(VERDICT_CHOICES)}."
            )
            raise typer.Exit(EXIT_ERROR)
        if limit < 1:
            o.err.print("[red]Error:[/red] --limit must be at least 1.")
            raise typer.Exit(EXIT_ERROR)

        with open_repository(db) as repository:
            results = repository.list_recent(limit=limit, verdict=verdict)  # type: ignore[arg-type]

        if json_output:
            _emit_json(o.data, [result_json(result) for result in results])
        else:
            render_history(results, o.human)


@app.command()
def show(
    scan_id: Annotated[int, typer.Argument(help="The scan id from `voxa history --json`.")],
    json_output: JsonOption = False,
    verbose: VerboseOption = False,
    features: Annotated[
        bool, typer.Option("--features", help="Also print the full 23-feature table.")
    ] = False,
    db: DbOption = None,
):
    """Reopen a stored scan in full, without re-scanning the file."""
    o = _outputs(json_output)
    with error_boundary(o.err, verbose):
        with open_repository(db) as repository:
            result = repository.get_by_id(scan_id)

        if result is None:
            o.err.print(f"[red]Error:[/red] no scan with id {scan_id}.")
            raise typer.Exit(EXIT_ERROR)

        if json_output:
            _emit_json(o.data, result_json(result))
        else:
            render_result(result, o.human, show_features=features)


@app.command()
def export(
    scan_id: Annotated[int, typer.Argument(help="The scan id to export.")],
    export_format: Annotated[str, typer.Option("--format", help="json or pdf.")] = "json",
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Write here instead of stdout."),
    ] = None,
    verbose: VerboseOption = False,
    db: DbOption = None,
):
    """Export a stored scan.

    JSON goes to stdout unless `--output` names a file. A PDF is binary, so
    `--format pdf` requires `--output` rather than writing bytes into a terminal.
    Both formats come from `voxa/services/report_service.py`, the same code the
    GUI's export buttons call, so a report cannot differ by interface.
    """
    # `export` has no `--json`: JSON *is* one of its formats, so the document
    # always goes to stdout and every message to stderr.
    o = _outputs(json_output=True)
    with error_boundary(o.err, verbose):
        if export_format not in ("json", "pdf"):
            o.err.print(f"[red]Error:[/red] unknown format {export_format!r}. Choose json or pdf.")
            raise typer.Exit(EXIT_ERROR)
        if export_format == "pdf" and output is None:
            o.err.print(
                "[red]Error:[/red] a PDF is binary, so --format pdf needs --output "
                "to name a file."
            )
            raise typer.Exit(EXIT_ERROR)

        with open_repository(db) as repository:
            result = repository.get_by_id(scan_id)

        if result is None:
            o.err.print(f"[red]Error:[/red] no scan with id {scan_id}.")
            raise typer.Exit(EXIT_ERROR)

        from voxa.services.report_service import build_json, write_json, write_pdf

        if export_format == "pdf":
            assert output is not None  # guarded above
            o.err.print(f"Wrote {write_pdf(result, output)}.")
            return

        if output is None:
            o.data.file.write(build_json(result))
            return
        o.err.print(f"Wrote {write_json(result, output)}.")


@app.command()
def version(json_output: JsonOption = False):
    """Show component versions.

    Reports the two frozen contract versions as well as the package version: a
    stored result or a JSON document is only interpretable against the feature
    spec and the `ScanResult` schema it was produced under, so a bug report
    needs all three. The model bundle's version is deliberately not loaded
    here -- that would mean loading the models to answer a version query.
    """
    o = _outputs(json_output)
    from voxa.core.features.spec import FEATURE_COUNT, FEATURE_SPEC_VERSION

    try:
        package_version = metadata.version("voxa")
    except metadata.PackageNotFoundError:  # pragma: no cover - editable install edge case
        package_version = "unknown"

    payload = {
        "voxa": package_version,
        "feature_spec_version": FEATURE_SPEC_VERSION,
        "feature_count": FEATURE_COUNT,
        "scan_result_schema_version": SCAN_RESULT_SCHEMA_VERSION,
    }
    if json_output:
        _emit_json(o.data, payload)
        return
    for key, value in payload.items():
        o.human.print(f"{key:<28} {value}")


@app.command()
def gui(
    path: Annotated[
        Path | None,
        typer.Argument(help="Preselect this file in the window (it is not scanned yet)."),
    ] = None,
    verbose: VerboseOption = False,
    db: DbOption = None,
):
    """Open the desktop interface (Chunk 7.2's scan view)."""
    o = _outputs(json_output=False)
    with error_boundary(o.err, verbose):
        if path is not None and not path.exists():
            o.err.print(f"[red]Error:[/red] {path} does not exist.")
            raise typer.Exit(EXIT_ERROR)
        try:
            # Imported here, not at module scope: a machine with no Qt platform
            # plugin must still be able to run `voxa scan`, and PyQt6 is a
            # heavy import besides.
            from voxa.ui.gui.app import run_gui
        except ImportError as exc:
            o.err.print(
                "[red]Error:[/red] the desktop interface needs PyQt6, which is not "
                "available in this environment."
            )
            raise typer.Exit(EXIT_ERROR) from exc
        raise typer.Exit(run_gui(db_path=db, file_to_scan=path))


@app.command()
def serve(
    port: Annotated[int, typer.Option("--port", help="Port to listen on.")] = 8000,
    verbose: VerboseOption = False,
    db: DbOption = None,
):
    """Open the local web interface in a browser.

    Binds to 127.0.0.1 only. VOXA analyses suspected malware, so a scanner
    reachable over a network would be a service that accepts malware uploads
    from strangers; `voxa/ui/web/server.py` refuses any other bind address.
    """
    o = _outputs(json_output=False)
    with error_boundary(o.err, verbose):
        try:
            from voxa.ui.web.server import run as run_server
        except ImportError as exc:
            o.err.print(
                "[red]Error:[/red] the web interface needs fastapi and uvicorn, which "
                "are not available in this environment."
            )
            raise typer.Exit(EXIT_ERROR) from exc

        url = f"http://127.0.0.1:{port}"
        o.human.print(f"VOXA web interface on [bold]{url}[/bold]")
        o.human.print("[dim]Local only - nothing is uploaded anywhere. Ctrl+C to stop.[/dim]")
        run_server(port=port, db_path=db)


__all__ = ["app", "build_scan_service", "error_boundary"]


if __name__ == "__main__":  # pragma: no cover
    app()
