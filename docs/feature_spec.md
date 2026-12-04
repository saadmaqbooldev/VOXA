# Feature Specification v1.0

Per roadmap Chunk 1.2 (A-1). This is the frozen, ordered, 23-feature contract shared by
`training/` and `voxa/core/features/` (Phase 2). The single source of truth in code is
`voxa/core/features/spec.py::FEATURE_NAMES` — this document is the human-readable
companion; if the two ever disagree, the code constant wins and this file is stale and
must be fixed.

**Status:** frozen 2026-09-23. Changing this list after Phase 3 training begins
invalidates every trained model, per the roadmap's own warning.

## How the 23 were chosen

The roadmap's A-1 recommended assumption proposed a candidate list of 28 fields (6 COFF
header + 14 optional-header + 8 derived). Trimmed to exactly 23 by dropping five
low-signal fields that are near-constant across real-world PE files compiled by standard
toolchains and therefore carry little discriminative information:

- `PointerToSymbolTable` — legacy COFF debug-symbol pointer, almost always `0` in
  modern, non-driver PE files.
- `BaseOfCode` — redundant with `AddressOfEntryPoint` and `SizeOfCode`; rarely varies
  independently in a way that adds signal beyond those two.
- `FileAlignment` and `SectionAlignment` — fixed by the linker to one of a small set of
  standard values (`0x200`, `0x1000`) for the overwhelming majority of PE files; low
  variance across both classes.
- `CheckSum` — frequently left as `0` by non-driver linkers; unreliable as a feature
  when a large fraction of both classes share the same value.

## Semantic grounding

Field names, formulas and units are cross-checked against EMBER's public, open-source
featurizer (`ember/features.py`, https://github.com/elastic/ember/blob/master/ember/features.py
— linked from the BODMAS project page, since BODMAS reuses EMBER's featurizer). This is
how A-6's "identical semantics and units" requirement is satisfied for header and
section-entropy fields: EMBER's `HeaderFileInfo`, `GeneralFileInfo` and `SectionInfo`
classes read the same raw PE fields VOXA reads, and EMBER's section entropy is
per-section Shannon entropy in bits (base-2 log), which is the formula VOXA also uses
(see `docs/adr` cross-reference in Chunk 2.1 once written).

**Important limitation, documented rather than glossed over:** BODMAS and EMBER ship
*pre-vectorized* feature arrays (EMBER's 2381-dim hashed vector), not the intermediate
named-field JSON. Import/export names and section names are hashed into fixed-width
buckets (`FeatureHasher`), so a literal value-for-value diff against a BODMAS/EMBER row
is not possible for any field VOXA counts or aggregates from those (imported-function
count, suspicious-API count, resource count). Literal numeric parity is checked in
Chunk 2.1's fixture-based unit tests, once real, self-controlled Windows binaries are
run through the real `voxa/core/features/` extractor and hand-checked against a PE
viewer, per Chunk 2.1's own validation step. What is verified *here*, in Chunk 1.2, is
semantic parity: that each field's name, source struct, and formula matches EMBER's
published definition — not independently reinvented — so the trained model's inputs
mean what the literature assumes they mean.

## The 23 features, in frozen order

| # | Name | `pefile` source | dtype | Unit | Valid range | Missing-value policy | Why plausibly discriminative for ransomware |
| - | --- | --- | --- | --- | --- | --- | --- |
| 0 | `machine` | `pe.FILE_HEADER.Machine` | uint16 | enum code | `{0x14c, 0x8664, 0x1c0, ...}` | Validator rejects the file before extraction (no PE without a Machine field parses at all) | Architecture; ransomware families cluster on x86/x64 by campaign era. |
| 1 | `number_of_sections` | `pe.FILE_HEADER.NumberOfSections` | uint16 | count | 1–96 (PE spec cap) | n/a — always present | Packers/crypters often add or collapse sections; ransomware is frequently packed. |
| 2 | `timedatestamp` | `pe.FILE_HEADER.TimeDateStamp` | uint32 | Unix epoch seconds | 0–2^32−1 | n/a — always present | Kept as a feature per EDA decision in Chunk 1.3 on leakage risk; may be forged/zeroed by malware toolchains, itself a signal. |
| 3 | `size_of_optional_header` | `pe.FILE_HEADER.SizeOfOptionalHeader` | uint16 | bytes | 0, 224 (PE32), 240 (PE32+) | n/a — always present | Deviation from the two standard values suggests a hand-crafted or malformed header, common in malware builders. |
| 4 | `characteristics` | `pe.FILE_HEADER.Characteristics` | uint16 | bitmask | 0–0xFFFF | n/a — always present | Flags like `IMAGE_FILE_DLL`, `IMAGE_FILE_EXECUTABLE_IMAGE` distinguish loader behaviour. |
| 5 | `major_linker_version` | `pe.OPTIONAL_HEADER.MajorLinkerVersion` | uint8 | version | 0–255 | n/a — always present | Identifies the compiler toolchain; malware builders often use distinctive or outdated linkers. |
| 6 | `size_of_code` | `pe.OPTIONAL_HEADER.SizeOfCode` | uint32 | bytes | ≥ 0 | n/a — always present | Ransomware payloads are frequently small relative to legitimate software. |
| 7 | `size_of_initialized_data` | `pe.OPTIONAL_HEADER.SizeOfInitializedData` | uint32 | bytes | ≥ 0 | n/a — always present | Large initialized-data sections can indicate embedded payloads or resources (e.g. a bundled encryptor). |
| 8 | `size_of_uninitialized_data` | `pe.OPTIONAL_HEADER.SizeOfUninitializedData` | uint32 | bytes | ≥ 0 | n/a — always present | Anomalously large/zero values are a packing indicator. |
| 9 | `address_of_entry_point` | `pe.OPTIONAL_HEADER.AddressOfEntryPoint` | uint32 | RVA | ≥ 0 | n/a — always present | Entry point outside the first section (a classic packer signature) is a strong structural anomaly. |
| 10 | `image_base` | `pe.OPTIONAL_HEADER.ImageBase` | uint32/uint64 | address | standard set: `0x400000`, `0x10000000`, `0x140000000`, ... | n/a — always present | Non-default image bases are more common in hand-built or obfuscated binaries. |
| 11 | `size_of_image` | `pe.OPTIONAL_HEADER.SizeOfImage` | uint32 | bytes | ≥ 0 | n/a — always present | Overall footprint; used alongside `size_of_code` to detect data/code ratio anomalies. |
| 12 | `size_of_headers` | `pe.OPTIONAL_HEADER.SizeOfHeaders` | uint32 | bytes | ≥ 0 | n/a — always present | Malformed or truncated headers (Chunk 2.2's hostile fixtures) show up here. |
| 13 | `subsystem` | `pe.OPTIONAL_HEADER.Subsystem` | uint16 | enum code | `{1, 2, 3, 5, 9, ...}` | n/a — always present | GUI vs console vs native/driver subsystem; ransomware skews toward GUI or none-visible console. |
| 14 | `dll_characteristics` | `pe.OPTIONAL_HEADER.DllCharacteristics` | uint16 | bitmask | 0–0xFFFF | n/a — always present | ASLR/DEP/CFG flags; legitimate modern software nearly always sets `IMAGE_DLLCHARACTERISTICS_NX_COMPAT` and `...DYNAMIC_BASE` — their absence is a mitigation-evasion signal. |
| 15 | `mean_section_entropy` | derived: mean of `section.get_entropy()` over `pe.sections` | float32 | bits (0.0–8.0), Shannon entropy base-2 | 0.0–8.0 | Sentinel `-1.0` if the PE has zero sections | High mean entropy across sections is the single strongest structural packing/encryption signal, and ransomware is almost universally packed. |
| 16 | `max_section_entropy` | derived: max of `section.get_entropy()` over `pe.sections` | float32 | bits (0.0–8.0) | 0.0–8.0 | Sentinel `-1.0` if the PE has zero sections | A single near-8.0-bit section (even with a low mean) flags an encrypted/compressed payload segment. |
| 17 | `imported_dll_count` | derived: `len(pe.DIRECTORY_ENTRY_IMPORT)` | uint32 | count | ≥ 0 | `0` if no import directory (a real, meaningful zero — not missing) | Very low import counts (near-zero) are typical of packed/self-contained ransomware stubs. |
| 18 | `imported_function_count` | derived: sum of `len(entry.imports)` over `pe.DIRECTORY_ENTRY_IMPORT` | uint32 | count | ≥ 0 | `0` if no import directory | Same rationale as above; matches EMBER's `general.imports` count field. |
| 19 | `exported_function_count` | derived: `len(pe.DIRECTORY_ENTRY_EXPORT.symbols)` | uint32 | count | ≥ 0 | `0` if no export directory | Matches EMBER's `general.exports`; ransomware executables (not DLLs) typically export nothing. |
| 20 | `suspicious_api_import_count` | derived: count of imported function names matching the curated crypto/filesystem keyword list in `voxa/core/features/api_groups.py` (Phase 2) | uint32 | count | ≥ 0 | `0` if no import directory | Direct FR-6 hook: imports like `CryptEncrypt`, `FindFirstFile`, `DeleteFile` are named in the scan report as suspicious characteristics. |
| 21 | `resource_count` | derived: total entries under `pe.DIRECTORY_ENTRY_RESOURCE` (recursive leaf count) | uint32 | count | ≥ 0 | `0` if no resource directory | Ransomware often carries a ransom-note resource (icon/bitmap/string table) or, conversely, strips resources entirely when packed — both extremes are informative. |
| 22 | `signature_present` | derived: `1` if `pe.OPTIONAL_HEADER.DATA_DIRECTORY[SECURITY].Size > 0` else `0` | uint8 (bool) | flag | `{0, 1}` | n/a — always computable | Matches EMBER's `general.has_signature`. **Reads as "has an *embedded* Authenticode signature", not "is signed"** — see the caveat below. |

### Caveat on `signature_present` (measured, not assumed)

This field reads the PE's own SECURITY data directory, so it cannot see a
**catalog signature** — the `.cat`-file mechanism Windows uses for most of its
own binaries. Measured against real Microsoft-shipped files during the Phase 6
verification pass: only **3 of the first 12 `C:\Windows\System32\*.exe`** report
`signature_present = 1`, including `notepad.exe` reading as `0`. All twelve are
genuinely signed by Microsoft.

Consequences, stated plainly rather than discovered later:
- The field is a usable *statistical* feature (it matches what EMBER's label was
  built against, so training and inference agree), but it is **not** a trust
  signal, and nothing downstream should present it as one.
- `voxa/core/rules.py`'s `no_digital_signature` heuristic therefore fires on the
  majority of legitimate Windows binaries. Its analyst-facing wording says
  "No **embedded** digital signature" and explains the catalog case, instead of
  implying the file is unsigned.
- Verifying real trust would need `WinVerifyTrust` against the catalog store,
  which is out of scope here: it is an OS trust query, not a static PE feature,
  and the frozen 23-feature contract (A-1) cannot change after Phase 3.

## Missing-value policy, in general

Per roadmap Chunk 2.1, task 6: a field absent from a given PE yields the sentinel
documented in the table above (`-1.0` for entropy when there are no sections, `0` for
count-type fields that are legitimately absent), never a silent zero that would collide
with a real zero for a header/optional-header field. All header and optional-header
fields (indices 0–14) are always present in any file that passes `voxa/core/validator.py`
(Chunk 2.2), since a PE without a valid COFF/optional header fails validation before
reaching the extractor.

## Parity audit result

`python -m training.data.parity_audit` (Chunk 1.2, task 3) ran the prototype extractor
above against 20 real benign Windows binaries from `C:\Windows\System32` on 2026-09-23.
Result: **PASS** — all 23 features extracted cleanly on all 20 files, zero parse
failures, zero out-of-range values. Full per-file output in
`docs/parity_audit_report.md`. All 23 candidate features survived; the fallback
escalation path (drop/replace a feature that fails parity) was not needed.

## Ordering and freezing

The frozen order above is the array order `voxa/core/features/spec.py::FEATURE_NAMES`
must produce and `voxa/core/preprocess.py` and every trained model artifact must assume.
`tests/unit/test_feature_spec.py` asserts the tuple has length exactly 23 and this order
never silently changes.
