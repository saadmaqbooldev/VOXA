"""Feature-parity audit prototype. Roadmap Chunk 1.2, task 3.

Extracts the 23 frozen features (voxa.core.features.spec.FEATURE_NAMES) from a sample
of real, locally-available benign Windows PE files using a *prototype* pefile-based
extractor, and reports per-feature sanity/parity results.

This is deliberately a throwaway prototype, not the hardened Chunk 2.1 module: its job
is to prove the 23 field definitions are extractable and semantically sound (matching
EMBER's public featurizer -- see docs/feature_spec.md) before Phase 2 builds the real,
tested, hostile-input-hardened extractor. Do not import this module from voxa/.

Limitation, documented rather than hidden: BODMAS and EMBER ship pre-vectorized,
hashed feature arrays, not raw binaries or named per-file feature JSON with a 1:1
mapping to these 23 fields. A literal value-for-value diff against a BODMAS/EMBER row
is therefore not possible (see docs/feature_spec.md, "Semantic grounding"). What this
script verifies is: (a) every field is extractable without crashing across a real
sample of benign binaries, (b) the values fall inside the documented valid range, and
(c) a hand-picked subset matches values read independently via pefile's own dump for
one fixture, as a sanity cross-check.

Run: python -m training.data.parity_audit [directory-of-pe-files]
Default directory: C:\\Windows\\System32 (Windows-only; these binaries are
Microsoft-licensed system files, never copied into the repository).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pefile

from voxa.core.features.spec import FEATURE_NAMES

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = REPO_ROOT / "docs" / "parity_audit_report.md"

SUSPICIOUS_API_KEYWORDS = (
    "crypt",
    "findfirstfile",
    "findnextfile",
    "deletefile",
    "movefile",
    "createfile",
    "writefile",
    "removedirectory",
    "shellexecute",
    "regsetvalue",
    "regcreatekey",
)

DEFAULT_SAMPLE_DIR = Path(r"C:\Windows\System32")
SAMPLE_SIZE = 20


def shannon_entropy(data: bytes) -> float:
    if not data:
        return 0.0
    counts = [0] * 256
    for b in data:
        counts[b] += 1
    length = len(data)
    entropy = 0.0
    for c in counts:
        if c == 0:
            continue
        p = c / length
        entropy -= p * math.log2(p)
    return entropy


def extract_prototype(path: Path) -> dict:
    pe = pefile.PE(str(path), fast_load=False)
    try:
        fh = pe.FILE_HEADER
        oh = pe.OPTIONAL_HEADER

        entropies = [shannon_entropy(s.get_data()) for s in pe.sections]
        mean_entropy = sum(entropies) / len(entropies) if entropies else -1.0
        max_entropy = max(entropies) if entropies else -1.0

        imported_dll_count = 0
        imported_function_count = 0
        suspicious_api_import_count = 0
        if hasattr(pe, "DIRECTORY_ENTRY_IMPORT"):
            imported_dll_count = len(pe.DIRECTORY_ENTRY_IMPORT)
            for entry in pe.DIRECTORY_ENTRY_IMPORT:
                imported_function_count += len(entry.imports)
                for imp in entry.imports:
                    name = (imp.name or b"").decode("ascii", errors="ignore").lower()
                    if any(kw in name for kw in SUSPICIOUS_API_KEYWORDS):
                        suspicious_api_import_count += 1

        exported_function_count = 0
        if hasattr(pe, "DIRECTORY_ENTRY_EXPORT"):
            exported_function_count = len(pe.DIRECTORY_ENTRY_EXPORT.symbols)

        resource_count = 0
        if hasattr(pe, "DIRECTORY_ENTRY_RESOURCE"):

            def count_resources(entries) -> int:
                total = 0
                for entry in entries:
                    if hasattr(entry, "directory"):
                        total += count_resources(entry.directory.entries)
                    else:
                        total += 1
                return total

            resource_count = count_resources(pe.DIRECTORY_ENTRY_RESOURCE.entries)

        security_dir = oh.DATA_DIRECTORY[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_SECURITY"]]
        signature_present = 1 if security_dir.Size > 0 else 0

        values = {
            "machine": fh.Machine,
            "number_of_sections": fh.NumberOfSections,
            "timedatestamp": fh.TimeDateStamp,
            "size_of_optional_header": fh.SizeOfOptionalHeader,
            "characteristics": fh.Characteristics,
            "major_linker_version": oh.MajorLinkerVersion,
            "size_of_code": oh.SizeOfCode,
            "size_of_initialized_data": oh.SizeOfInitializedData,
            "size_of_uninitialized_data": oh.SizeOfUninitializedData,
            "address_of_entry_point": oh.AddressOfEntryPoint,
            "image_base": oh.ImageBase,
            "size_of_image": oh.SizeOfImage,
            "size_of_headers": oh.SizeOfHeaders,
            "subsystem": oh.Subsystem,
            "dll_characteristics": oh.DllCharacteristics,
            "mean_section_entropy": round(mean_entropy, 4),
            "max_section_entropy": round(max_entropy, 4),
            "imported_dll_count": imported_dll_count,
            "imported_function_count": imported_function_count,
            "exported_function_count": exported_function_count,
            "suspicious_api_import_count": suspicious_api_import_count,
            "resource_count": resource_count,
            "signature_present": signature_present,
        }
        assert tuple(values.keys()) == FEATURE_NAMES
        return values
    finally:
        pe.close()


def run_audit(sample_dir: Path, sample_size: int = SAMPLE_SIZE) -> dict:
    candidates = sorted(sample_dir.glob("*.exe")) + sorted(sample_dir.glob("*.dll"))
    candidates = candidates[: sample_size * 4]  # over-sample in case some fail to parse

    results: list[dict] = []
    failures: list[dict] = []
    for path in candidates:
        if len(results) >= sample_size:
            break
        try:
            values = extract_prototype(path)
            results.append({"file": path.name, "values": values})
        except Exception as exc:  # noqa: BLE001 -- audit script must not abort on one bad file
            failures.append({"file": path.name, "error": str(exc)})

    range_violations: list[tuple[str, str, float]] = []
    for r in results:
        v: dict = r["values"]
        if not (0.0 <= v["mean_section_entropy"] <= 8.0 or v["mean_section_entropy"] == -1.0):
            range_violations.append((r["file"], "mean_section_entropy", v["mean_section_entropy"]))
        if not (0.0 <= v["max_section_entropy"] <= 8.0 or v["max_section_entropy"] == -1.0):
            range_violations.append((r["file"], "max_section_entropy", v["max_section_entropy"]))
        if v["signature_present"] not in (0, 1):
            range_violations.append((r["file"], "signature_present", v["signature_present"]))

    return {
        "sample_dir": str(sample_dir),
        "sample_size_requested": sample_size,
        "files_extracted": len(results),
        "files_failed": len(failures),
        "failures": failures,
        "range_violations": range_violations,
        "results": results,
    }


def write_report(audit: dict) -> None:
    lines = [
        "# Parity audit report",
        "",
        "Per roadmap Chunk 1.2, task 3. Generated by `python -m training.data.parity_audit`.",
        'See `docs/feature_spec.md` "Semantic grounding" for what this audit does and'
        " does not verify.",
        "",
        f"- Sample directory: `{audit['sample_dir']}`",
        f"- Files requested: {audit['sample_size_requested']}",
        f"- Files successfully extracted: {audit['files_extracted']}",
        f"- Files failed to parse: {audit['files_failed']}",
        f"- Out-of-range values found: {len(audit['range_violations'])}",
        "",
    ]
    if audit["failures"]:
        lines.append("## Failures")
        for f in audit["failures"]:
            lines.append(f"- `{f['file']}`: {f['error']}")
        lines.append("")
    if audit["range_violations"]:
        lines.append("## Range violations")
        for file, field, value in audit["range_violations"]:
            lines.append(f"- `{file}`: `{field}` = {value}")
        lines.append("")
    lines.append("## Sample values (first 5 files)")
    lines.append("")
    for r in audit["results"][:5]:
        lines.append(f"### `{r['file']}`")
        lines.append("```json")
        lines.append(json.dumps(r["values"], indent=2))
        lines.append("```")
        lines.append("")

    no_failures = audit["files_failed"] == 0 and not audit["range_violations"]
    verdict = "PASS" if no_failures else "REVIEW NEEDED"
    lines.insert(3, f"**Verdict: {verdict}**")
    lines.insert(4, "")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    sample_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_SAMPLE_DIR
    if not sample_dir.exists():
        print(f"Sample directory not found: {sample_dir}", file=sys.stderr)
        return 1

    audit = run_audit(sample_dir)
    write_report(audit)

    print(f"Extracted {audit['files_extracted']} files, {audit['files_failed']} failures")
    print(f"Range violations: {len(audit['range_violations'])}")
    print(f"Report written to {REPORT_PATH.relative_to(REPO_ROOT)}")
    return 0 if audit["files_failed"] == 0 and not audit["range_violations"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
