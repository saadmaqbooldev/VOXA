"""Frozen-build entry point. Roadmap Chunk 9.1 task 1.

A packaged VOXA has to serve two audiences from one binary: someone who
double-clicks it and expects a window, and someone who types
`voxa.exe scan sample.exe` in a terminal and expects the CLI. This launcher
routes between them on argv alone -- no arguments means the GUI, anything else
is handed to Typer unchanged, so every command, flag and exit code documented
for the CLI behaves identically in the frozen build.

Running from source goes through `voxa.ui.cli:app` (the `voxa` console script in
pyproject.toml) and never touches this file; it exists only so the bundle has a
single script to freeze.
"""

from __future__ import annotations

import multiprocessing
import sys


def main() -> int:
    # PyInstaller re-executes the bundled binary for each child process, so a
    # library that spawns one (torch's DataLoader, joblib's loky backend) would
    # relaunch the whole application instead. This call makes the child
    # short-circuit back into the worker. It must run before anything else and
    # is a no-op unfrozen.
    multiprocessing.freeze_support()

    if len(sys.argv) > 1:
        from voxa.ui.cli import app

        app()
        return 0

    from voxa.ui.gui.app import run_gui

    return run_gui()


if __name__ == "__main__":
    raise SystemExit(main())
