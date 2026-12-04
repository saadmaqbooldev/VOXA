# ADR 0002: CLI + PyQt6 as the primary deliverable, Next.js as optional stretch

- **Status:** Accepted — approved 2026-09-23 (see `docs/charter.md`)
- **Date:** 2026-09-23
- **Deciders:** Saad Maqbool, M. Taimoor Azam

## Context

The proposal's technology list names Python, Next.js and HTML alongside
Tkinter/PyQt/CLI, but also describes VOXA as a lightweight, offline, standalone
desktop/CLI tool (A-2 in the roadmap). A web frontend and an offline standalone tool
pull in different directions: Next.js implies a browser client and typically a running
server process, neither of which is required — or desirable — for a tool whose core
requirement (FR-7) is "runs offline, no cloud, no VirusTotal".

## Decision

1. The graded deliverable is a CLI (Typer) plus a PyQt6 desktop GUI, both driving the
   single `scan()` entry point defined in Chunk 6.3. This satisfies the "lightweight
   standalone tool" requirement directly, with no server process and no browser
   dependency.
2. A Next.js dashboard is retained only as an optional Phase 10 stretch item
   (roadmap Chunk 10.4), built — if attempted at all — as a static, localhost-only
   client over a FastAPI loopback API used purely for scan-history visualisation.
3. The dashboard, if built, **may read from the SQLite scan history but must never sit
   on the detection path.** `scan()` must work correctly with the dashboard absent,
   unbuilt, or turned off.

## Consequences

- All FR-8 report fields and the FR-9 history view must be fully usable from the CLI and
  the PyQt6 GUI alone; the dashboard is decoration, not a requirement gate.
- Packaging (Chunk 9.x, PyInstaller) only has to bundle the CLI and PyQt6 GUI, keeping
  the project's biggest packaging risk (heavy native deps: PyTorch, XGBoost, SHAP)
  contained to one dependency graph.
- If time runs out before Phase 10, the dashboard is dropped entirely with no loss to
  the core grade, per the roadmap's own risk register (§12, "Scope creep into the
  Next.js dashboard").

## Alternatives considered

- **Next.js as the primary interface, Python as a backend service.** Rejected: turns an
  offline standalone tool into a client/server app, works against FR-7, and adds a
  second language/runtime to package and demo.
- **Drop Next.js from the proposal entirely, treat it as a documentation typo.** Rejected
  in favour of keeping it as an explicit, scoped-down stretch item — it is named in the
  source document, so silently deleting it is less defensible in the viva than
  acknowledging and bounding it.
