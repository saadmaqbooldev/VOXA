# ADR 0003: Isolated-machine, never-executed sample handling

- **Status:** Accepted — approved 2026-09-23 (see `docs/charter.md`)
- **Date:** 2026-09-23
- **Deciders:** Saad Maqbool, M. Taimoor Azam

## Context

This project acquires and stores live ransomware samples (via BODMAS's labelled corpus
and any supplementary malicious corpus) to train and evaluate a detector. That is
categorically different risk from ordinary source code: a mishandled sample can infect
a developer's machine or spread across shared/department storage, and "we wrote an AI
tool to detect ransomware, then ran ransomware on our laptop" is not a position anyone
wants to defend to the department. FR-2 and FR-7 also require, as a correctness
property and not just a safety one, that no VOXA code path ever executes a scanned file.

## Decision

1. **One designated analysis machine or VM** is used for anything that touches live
   samples: host-only or no networking, pre-session snapshots, no shared folders with a
   host that matters. Full procedure in `docs/safe_handling.md`.
2. **Samples are never committed to Git, cloud storage, or email**, in any form. They
   are kept password-protected and inert (standard encrypted-archive convention) on the
   analysis machine only. `.gitignore` already excludes `data/raw/`, `*.exe`, `*.dll`.
3. **No code in `voxa/core/` or `voxa/services/` may invoke, load, or map a scanned file
   as executable code.** This is enforced two ways: a manual code-review checklist item,
   and an automated CI guard (`scripts/check_execution_guard.py`, wired into
   `.github/workflows/ci.yml`) that fails the build if `subprocess`, `os.system`,
   `os.startfile`, `os.exec*`, `exec(`, `eval(`, or `ctypes.WinDLL`/`ctypes.CDLL` appear
   under those two packages.
4. **Repository fixtures are benign, self-compiled, or clearly-licensed only.** Anything
   used in `tests/fixtures/` must be safe to hand to a stranger; live samples never
   enter the repository, at any stage, permanently.
5. This procedure must be followed **from the start of Phase 1's dataset work**, not
   retrofitted later — Chunk 8.1 is deliberately scheduled as P0.4 on the master
   checklist rather than in numeric Phase 8 order.

## Consequences

- Dataset acquisition (Chunk 1.1) cannot proceed on a shared or networked machine once
  live malicious samples (as opposed to BODMAS/EMBER's pre-extracted feature vectors)
  are involved; BODMAS and EMBER themselves ship features, not raw binaries, which
  lowers immediate risk, but any supplementary raw-binary corpus is treated as live and
  subject to this ADR in full.
- The CI execution guard is a coarse static check (pattern match on source), not a
  sandboxed dynamic verification — it catches the obvious classes of accidental
  execution, not a determined attempt to obfuscate one. That limitation is stated here
  rather than implied to be stronger than it is.
- An incident procedure (suspected execution of a sample) is documented in
  `docs/safe_handling.md` and must be followed immediately if triggered: isolate the
  machine, rebuild from snapshot, report to the supervisor.

## Alternatives considered

- **No isolated machine, rely on antivirus on the normal dev machine.** Rejected:
  defeats the purpose of a pre-execution detector project and risks the shared
  department network.
- **Store samples in a private cloud bucket instead of local encrypted storage.**
  Rejected: violates FR-7's offline posture in spirit even though only the storage step,
  not detection, would touch the network, and adds a credential-management surface with
  no offsetting benefit for a project of this size.
