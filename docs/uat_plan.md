# User acceptance testing plan

Roadmap Chunk 8.4, task 1: "Write UAT scripts, one per documented functional
requirement, each with steps and pass criteria."

**Status: plan written, sessions not yet run.** Tasks 2–5 of Chunk 8.4 (recruit
5–8 testers, run sessions on a clean machine with the packaged build, collect
feedback, triage and re-test) cannot be completed from inside the repository.
They need real people and a packaged build, and the chunk itself records the
dependency: *"BLOCKING on 9.1 (packaged build)"*, which is Phase 9 work and has
not started. Results go in `docs/uat_results.md`, which does not exist yet
because inventing its contents would be fabricating evidence of testing that
never happened.

## Prerequisites before any session

1. **A packaged build from Chunk 9.1.** Testers must run the artifact that would
   ship, on a machine with no Python installed. Running it from a developer
   terminal would test a configuration no user will ever have.
2. **A clean Windows machine or VM**, with the build copied across — not the
   development machine, whose `%LOCALAPPDATA%\VOXA` already holds scan history and
   whose `models/` directory is already populated.
3. **A sample set of benign files only.** Live malware must not be handed to
   testers (`docs/safe_handling.md`); the committed fixtures plus ordinary
   Windows binaries and installers exercise every path a tester needs. The
   consequence is stated in §Known limitation of this plan below.
4. **An observer script**: the facilitator reads the task aloud, then stays
   silent. Chunk 8.4 task 3 says "observing without coaching", and the single
   most common way UAT produces useless results is a facilitator who helps.

## Testers

Chunk 8.4 task 2 asks for 5–8 testers matching the target users. Target profile,
in rough priority order:

| # | Profile | Why this profile |
| --- | --- | --- |
| 1–2 | Cybersecurity classmates | Closest to the intended user: can judge whether the explanation is actually informative. |
| 3 | Lab instructor | Judges whether the tool is usable in a teaching context. |
| 4 | Project supervisor | Signs off the DoD. |
| 5–6 | Software students outside security | Catch jargon the security-literate read past. |
| 7–8 | Optional: anyone with AV/IT support experience | Compares against tools they already use. |

Record for each tester only: profile category, prior experience with malware
analysis tooling (none / some / professional), and session date. No names in the
repository.

## How to read a case

Each case states the FR, what the tester is asked to do (**not** how to do it),
and a pass criterion that is observable by the facilitator without asking the
tester whether they liked it. Where a case has a criterion about *understanding*,
it is phrased as something the tester says unprompted, because "did you
understand?" is answered yes almost unconditionally.

Severity for any failure:
- **Must-fix** — the tester could not complete the task, or drew a materially
  wrong conclusion about a file (for example read a benign verdict as a
  guarantee of safety).
- **Nice-to-have** — the tester completed the task but was slowed, irritated, or
  surprised.

---

## UAT-1 — FR-1: file scanner, user selects an `.exe` or `.dll`

**Task given to tester:** "Scan this file." (Hand them a path to a benign `.exe`
on the desktop.)

**Steps**
1. Launch VOXA from the packaged build.
2. Choose the file by whatever means they find first.
3. Start the scan.

**Pass criteria**
- Tester reaches a completed scan without being told where the file picker is.
- Both routes work when tried: drag-and-drop onto the drop area, and the
  Choose file… / File ▸ Open path.
- Dropping a `.txt` produces a message the tester can act on, not a silent
  no-op.

**Record:** time from launch to first completed scan; which route they tried
first.

---

## UAT-2 — FR-2: pre-execution detection, the file is never run

**Task given to tester:** "Before scanning, tell me what you expect this tool to
do with the file." Then, after the scan: "Did it run the program?"

**Steps**
1. Ask the question before the scan.
2. Scan a benign GUI application (for example `notepad.exe` copied to the
   desktop).
3. Observe whether the application's window appears.

**Pass criteria**
- The scanned application never starts: no window, no process.
- The tester states unprompted that the file was analysed rather than executed,
  or finds that claim in the interface when asked where it says so.

**Note:** this is also verified mechanically and independently of UAT by
`scripts/check_execution_guard.py` in CI, which fails the build if an execution
primitive appears anywhere under `voxa/core`, `voxa/services` or `voxa/ui`. The
UAT case tests whether the *user* can tell, which the guard cannot.

---

## UAT-3 — FR-3: label plus confidence

**Task given to tester:** "What did it decide, and how sure is it?"

**Pass criteria**
- Tester reads the verdict correctly from the badge without hunting for it.
- Tester reads the confidence figure correctly.
- Tester does **not** describe a benign verdict as "this file is safe" or "it's
  clean". If they do, this is a **must-fix** on the wording, not a tester error:
  the interface is responsible for not implying a guarantee.

**Probe question (after):** "If this said benign, would you run the file?" A
tester answering an unqualified yes indicates the caution line is not landing.

---

## UAT-4 — FR-4: hybrid detection, both models visible

**Task given to tester:** "Does this use one detector or more than one? How can
you tell?"

**Pass criteria**
- Tester locates both the XGBoost and TabNet figures.
- Tester can say that the headline confidence is a combination rather than one
  of them.
- When shown a result where the two disagree, the tester notices the
  disagreement is being flagged.

**Note:** the measured behaviour of the shipped models makes this case more
important than it looks, and the facilitator should read
`docs/limitations.md` §TabNet before running it. On realistic inputs the shipped
TabNet currently returns 0.0 for every file, so a tester may reasonably ask why
one model is always zero. That question is a correct observation, not a
misunderstanding, and must be recorded as such rather than explained away.

---

## UAT-5 — FR-5: automatic extraction of the 23 features

**Task given to tester:** "Did you have to tell it anything about the file
besides which file it is?"

**Pass criteria**
- No configuration, no feature selection, no options required to get a result.
- The 23 extracted values are findable by a tester who wants to see them
  (collapsed section), and they are not in the way of a tester who does not.

---

## UAT-6 — FR-6: explainability

**Task given to tester:** "Why did it decide that?"

**Pass criteria**
- Tester finds the explanation without prompting.
- Tester can restate **at least one** reason in their own words. This is the
  core criterion of the whole plan: an explanation the user cannot restate has
  not explained anything.
- Tester correctly reads the direction of at least one contribution (that it
  pushed the score up or down), from the chart or the sentence.
- Tester is not misled by bar length into comparing across two different scans.

**Record:** which feature they picked, and the words they used. Verbatim phrasing
here is the most useful output of the entire UAT for improving
`voxa/core/explanations/templates.py`.

---

## UAT-7 — FR-7: fully offline

**Task given to tester:** "Scan this file." — with the machine's network
disabled before the session starts.

**Pass criteria**
- The scan completes normally with no network available.
- No error, warning, or timeout mentioning a network, a server or an update.
- Tester does not notice anything different from the connected case.

**Setup note:** disable networking at the VM or adapter level, not by trusting
the application. The point is to prove the pipeline has no dependency, and a
disabled adapter is evidence where a passing scan on a connected machine is not.

---

## UAT-8 — FR-8: the scan report

**Task given to tester:** "Imagine you need to send this result to a colleague.
What would you send, and does it contain everything they need?"

**Pass criteria**
- Tester finds the export, produces a PDF and/or JSON file, and it opens.
- Exported PDF contains, and the tester can point to: file name, hash, verdict,
  confidence, both model scores, the explanation and the timestamp.
- Tester does not have to scroll past the fold to read the primary result
  (verdict, confidence, both model scores) at the default window size.

---

## UAT-9 — FR-9: scan history

**Task given to tester:** "You scanned a file ten minutes ago and forgot the
result. Find it again."

**Steps**
1. Scan three or four different files.
2. Ask the tester to find the first one again.
3. Ask them to find a file by its hash (give them the hash from the earlier
   report).

**Pass criteria**
- Tester finds the earlier scan in the History tab unaided.
- Reopening it shows the full result including the explanation, with no
  re-scanning (observable: it is instant and the file need not be present).
- Hash search finds the right row.
- Deleting a row asks for confirmation first, and the tester understands that it
  cannot be undone.

---

## Cross-cutting observations to record every session

These are not FRs, but they are what will actually decide whether anybody uses
the tool.

| Observation | Why it matters |
| --- | --- |
| Any moment the tester thought the application had hung | The first scan loads models and takes materially longer than later ones; the progress stage text exists for this and either works or does not. |
| Any moment the tester read a verdict as a guarantee | Directly contradicts the proposal's stated scope. **Must-fix.** |
| Vocabulary the tester did not know | Candidates for rewording in the sentence templates. |
| Anything the tester tried that does not exist | Cheapest possible feature research. |
| Whether the tester noticed the research-tool caution unprompted | If nobody notices it, its placement is wrong even though it is present. |

## Triage and re-test (task 5)

1. Classify every finding must-fix or nice-to-have, with the tester count that
   hit it.
2. Fix must-fix items only; nice-to-haves go to a backlog section of
   `docs/uat_results.md`.
3. Re-test each fixed must-fix item against the UAT case that caught it, on a
   rebuilt package, with at least one tester who originally hit it.
4. Record pass/fail per FR in a final table. Chunk 8.4's DoD is a report signed
   off by the supervisor, so the sign-off line belongs in `docs/uat_results.md`,
   not here.

## Known limitation of this plan

Every UAT case uses benign files, because handing live ransomware to five to
eight student testers is not defensible and `docs/safe_handling.md` forbids it.
The consequence, stated plainly rather than discovered during a session: **no UAT
case exercises a true-positive result.** No tester will see a `RANSOMWARE`
verdict, so UAT cannot validate how a positive detection reads — the one screen
where clarity matters most.

Two partial mitigations, neither a substitute:

- **Synthetic positive for presentation only.** Show one result rendered from a
  fabricated `ScanResult` (`voxa/testing/fakes.py::fake_ransomware_result`) in a
  clearly-labelled walkthrough, purely to ask "is this clear?" — never presented
  as a real detection, and recorded in the results as a mock.
- **Supervisor-witnessed session in the isolated analysis VM** if, and only if,
  the supervisor approves handling a live sample under `docs/safe_handling.md`,
  with no student testers present.

This limitation belongs in the final report's evaluation chapter, and is also
recorded in `docs/limitations.md`.
