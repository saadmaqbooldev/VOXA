# Safe sample handling procedure

Per roadmap Chunk 8.1, scheduled as checklist item P0.4 (week 1, not week 20) because it
must be in place **before** Phase 1's dataset work begins. See `docs/adr/0003-sample-handling.md`
for the rationale. This document is the followed procedure, not the rationale.

**Status:** approved 2026-09-23 (`docs/charter.md`). Binding for both developers.

## Scope

This procedure applies to anything that is, or could be, a live malicious binary:
supplementary raw-binary malware corpora collected beyond BODMAS/EMBER, any sample
obtained for manual inspection, and any file a false-negative investigation pulls in.

BODMAS and EMBER as used by this project ship **pre-extracted feature vectors and
hashes, not raw binaries** (see `docs/datasets.md`), which is lower risk than raw
samples but not zero risk — treat downloaded archives from either source with the
storage and transfer rules below until confirmed to contain no executable payloads.

## 1. Acquisition

- Only acquire samples through the channels recorded in `docs/datasets.md` (BODMAS
  institutional access, EMBER's public repository) or, for any supplementary corpus, a
  source the supervisor has approved in writing.
- Download directly onto the designated analysis machine (§2), never onto a shared
  machine or a personal laptop used for anything else.
- Verify checksums immediately after download and record them in `docs/datasets.md`.

## 2. Storage

- **One designated analysis machine: an isolated local VM, host-only networking.** No
  shared folders with a host machine that matters. Take a clean snapshot before each
  session that touches live samples. Department-approved 2026-09-23.
- Live samples are stored **password-protected and inert** — the standard convention is
  a password-protected `.zip` or `.7z` archive using a non-default, non-guessable
  password kept out of the repository and out of any file that leaves the analysis
  machine. Never store a sample loose (unarchived) on disk.
- Samples never enter: Git (any branch, any commit — `.gitignore` blocks `*.exe`,
  `*.dll`, `data/raw/`), cloud storage, email, chat tools, or any removable media that
  will later touch another machine.

## 3. Transfer

- Default: don't transfer live samples between machines at all — do the work on the
  analysis machine.
- If a transfer is unavoidable (e.g. moving to the analysis machine from a download
  location), it happens only in password-protected archive form, over a channel neither
  developer would consider sensitive if intercepted (i.e. treat the archive as already
  compromised in transit and rely on the password, not the channel, for protection).

## 4. Use

- No VOXA code path may invoke, load, or map a sample as executable code. This is
  enforced by:
  - A manual review checklist item on every PR that touches `voxa/core/` or
    `voxa/services/`.
  - An automated CI guard, `scripts/check_execution_guard.py`, run in
    `.github/workflows/ci.yml` on every push and PR, which fails the build if any of
    `subprocess`, `os.system`, `os.startfile`, `os.exec*`, bare `exec(`/`eval(`, or
    `ctypes.WinDLL`/`ctypes.CDLL` appear under those two packages.
  - `pefile` is opened read-only in binary mode only (`voxa/core/features/parser.py`,
    once written) — never via any API that maps the file for execution.
- Feature extraction, training-data building, and manual inspection all happen on the
  analysis machine. Trained model artifacts (weights, not samples) are the only thing
  that may move from the analysis machine to a normal dev machine or into Git-adjacent
  storage (`models/`, which is itself gitignored — see roadmap Chunk 9.x for how
  packaged artifacts are actually distributed).

## 5. Destruction

- Once a sample is no longer needed for a specific experiment, delete the archive and
  empty the trash on the analysis machine.
- At the end of the project, or if either developer leaves the project, all live samples
  on the analysis machine are deleted and the VM/machine is reset to a clean snapshot.

## 6. Repository fixtures

- Only benign, self-compiled, or clearly-licensed files go into `tests/fixtures/`. Every
  fixture must be safe to hand to a stranger without a second thought. Live or
  ambiguous-provenance samples never enter the repository at any point, even
  temporarily, even on a feature branch.

## 7. Incident procedure

If a sample is suspected to have run, been double-clicked, or otherwise executed on any
machine:

1. **Isolate immediately.** Disconnect the machine from any network (unplug/disable
   Wi-Fi); do not shut down if forensic state might matter, but do stop using it.
2. **Do not attempt cleanup on the affected machine.** Do not try to "fix it" — that
   machine's disk state is no longer trusted.
3. **Report to the supervisor the same day**, describing what ran, when, and on which
   machine.
4. **Rebuild from the last clean snapshot** (analysis VM) or reimage (bare-metal analysis
   machine). Do not resume work on unverified state.
5. **Record the incident** in this file's revision history (a dated addendum, not a
   deletion of this section) once resolved, so the pattern is visible for the final
   report's limitations/lessons-learned section.

## Sign-off

- **Supervisor:** Ms. Namra Tahir — approved 2026-09-23.
- **Department approval for storage location/machine:** approved 2026-09-23 — isolated,
  host-only-networked local VM.
