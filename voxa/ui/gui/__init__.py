"""The PyQt6 desktop interface. Roadmap Chunk 7.2 (scan view) and 7.3
(history view and export).

Nothing in this package is imported by `voxa/ui/cli.py`, so the CLI does not
depend on PyQt6 being importable -- a headless machine can still run
`voxa scan` even if Qt is missing or its platform plugin fails to load.
"""
