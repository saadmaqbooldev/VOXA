"""Presentation widgets for the scan view. Roadmap Chunk 7.2.

Each widget takes already-computed values and draws them. None of them reads a
file, loads a model, queries the database or decides what a verdict means --
that keeps them testable without a scan and keeps the decisions in one place
(`voxa/core/`), where they are tested properly.
"""
