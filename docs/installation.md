# Installing and running VOXA

Roadmap Chunk 9.1. Two ways to run VOXA: the packaged build (no Python needed)
and from source (for development).

---

## Option 1 — the packaged build

**Requirements:** 64-bit Windows 10 or 11. Nothing else. No Python, no pip, no
internet connection.

1. Download `VOXA-<version>-windows-x64.zip` from the release.
2. Extract it anywhere you can write to — your Desktop, a USB stick, a folder in
   Documents. **Do not extract into `C:\Program Files`**: the folder works there
   but needs administrator rights to extract, and gains nothing.
3. Open the extracted `VOXA` folder.
4. Run `voxa.exe` with no arguments to open the window, or use it from a terminal
   for the command line.

```
VOXA\
  voxa.exe              <- run this
  models\               <- the detection models
  _internal\            <- everything else; do not move or delete
```

The whole folder is the application. Moving `voxa.exe` out of it will not work.

### Expect a SmartScreen warning the first time

The executable is **not code-signed**, so Windows will show:

> *Windows protected your PC — Microsoft Defender SmartScreen prevented an
> unrecognised app from starting.*

Click **More info** → **Run anyway**.

This is expected and is not evidence of a problem. Code-signing certificates cost
several hundred pounds a year, which a student project does not have. It is worth
knowing what the warning actually means: Windows has not seen this file before and
it carries no publisher signature. It is not a malware detection.

### Your antivirus may also object

A tool that analyses malware tends to look like one. Two things make VOXA more
likely than average to be flagged:

- PyInstaller bundles are a common malware packaging format, so the format itself
  carries a reputation penalty.
- `models\` contains tree structures and feature names drawn from malware
  analysis, and `voxa\core\features\api_groups.py` contains a keyword list of
  ransomware-associated API names.

The build deliberately avoids making this worse: **UPX compression is disabled**,
because compressed executables are a strong antivirus heuristic — and because
VOXA's own `max_section_entropy` feature would flag a UPX-packed binary. Shipping
a tool that its own model would call suspicious is not defensible.

If your antivirus quarantines it, add an exclusion for the extracted folder, or
run it on the analysis VM described in `docs/safe_handling.md`.

### Known issue: a console window appears behind the GUI

`voxa.exe` is built as a console application so that the command line works from
the same binary. When you launch the GUI by double-clicking, an empty console
window appears behind it. It is harmless; closing it closes the application.

The fix is a second, windowed executable sharing the same bundle. It is recorded
here rather than left as a surprise.

---

## Option 2 — from source

**Requirements:** Python 3.11 (exactly — 3.12+ is not supported), Git.

```powershell
git clone https://github.com/saadmaqbooldev/VOXA.git
cd VOXA
py -3.11 -m venv .venv
.venv\Scripts\pip install -e ".[dev]"
```

Model artifacts are **not** in the repository (ADR-0003 — nothing resembling a
model of malware belongs in version control). Either copy a `models\` folder from
a release, or regenerate it:

```powershell
.venv\Scripts\python -m training.models.export_inference_bundle
```

Verify the install:

```powershell
.venv\Scripts\voxa version
.venv\Scripts\python -c "from voxa.core.inference.engine import get_engine; print(get_engine().self_test().verdict)"
```

The second command runs the golden-vector self-test. If it raises
`SelfTestFailure`, the model artifacts do not match what the code expects and
VOXA will refuse to scan — which is the intended behaviour, not a bug.

---

## Using it

### Desktop

Run `voxa.exe` with no arguments, or `voxa.exe gui`. Drag a `.exe` or `.dll` onto
the drop area, or click to browse, then press **Scan**.

The first scan of each session takes noticeably longer than the rest — it loads
the XGBoost booster, the TabNet archive, two calibrators and the SHAP explainer.
The progress bar says *Loading detection models* while this happens. Later scans
in the same session reuse them and complete in well under a second for a typical
executable.

### Command line

```powershell
voxa.exe scan C:\path\to\sample.exe       # one file
voxa.exe scan-dir C:\folder --recursive   # a folder
voxa.exe history --limit 20               # past scans
voxa.exe show 42                          # reopen a stored scan
voxa.exe export 42 --format pdf -o r.pdf  # one-page report
voxa.exe scan sample.exe --json           # machine-readable
```

Exit codes, so it composes into scripts: **0** benign, **1** ransomware detected,
**2** error. For `scan-dir` the worst finding wins, with a detection outranking a
failure.

### Where your data goes

| What | Where |
| --- | --- |
| Scan history | `%LOCALAPPDATA%\VOXA\voxa_scans.db` |
| Logs | `%LOCALAPPDATA%\VOXA\logs\` |

Nothing is written to the installation folder, and **nothing leaves the machine**.
There is no network call anywhere in the scanning path — that is a documented
requirement (FR-7), not a configuration option.

To remove VOXA: delete the extracted folder and `%LOCALAPPDATA%\VOXA`.

---

## Before you trust a result

VOXA is a research tool for pre-execution triage. It is **not** a replacement for
commercial antivirus, and a benign verdict is not a guarantee.

Two measured limitations are worth knowing before you use it on anything that
matters. Both are documented in full, with the numbers behind them, in
`docs/limitations.md`:

- **No model in this project was trained on a ransomware label.** The training
  data carries a generic malicious/benign label, so a confidence score answers
  "does this resemble known-malicious software?" rather than "is this
  ransomware?".
- **The shipped TabNet model contributes nothing on realistic inputs.** It
  returns 0.0 for every real file, which caps the ensemble below its own decision
  threshold for all but the most extreme scores. In practice the tool flags very
  little.

---

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| *Windows protected your PC* | Unsigned executable. **More info** → **Run anyway**. Expected. |
| Antivirus quarantines it | See above. Add a folder exclusion. |
| `SelfTestFailure` on launch | `models\` does not match the code. Re-extract the release, or re-export the bundle from source. |
| `ModelBundleError` | `models\` is missing or incomplete. The message names the file. |
| *An Application Control policy has blocked this file* | **Smart App Control** or WDAC is enforcing on this machine and refuses unsigned binaries, including Python extension modules. It is a Windows security setting, not a VOXA fault. Run on a machine where it is off, or get the build signed. Note that Smart App Control **cannot be re-enabled once turned off** without reinstalling Windows, so treat switching it off as a decision, not a workaround. |
| A console window behind the GUI | Known cosmetic issue, see above. |
| First scan takes ~30–60 s | Model loading. Subsequent scans are fast. |
| A large file takes over 5 s | Extraction costs about 256 ms/MB, so files above roughly 19 MB exceed the stated budget. Recorded in `docs/limitations.md`. |
