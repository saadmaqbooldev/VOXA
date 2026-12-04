"""CI guard: fail if an execution primitive appears in the scanning path.

Per roadmap Chunk 8.1 / docs/safe_handling.md / docs/adr/0003-sample-handling.md.
VOXA's entire premise is pre-execution, static-only analysis (FR-2, FR-7): no code
under the guarded directories may invoke, load, or map a scanned file as
executable code. This is a coarse static grep, not a sandboxed guarantee -- it catches
accidental use of an execution primitive, not a deliberately obfuscated one.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

# voxa/ui joined the list with Chunk 7.1: an interface is exactly where
# "just let the user open the file" or "shell out to a viewer" is a tempting
# one-line convenience, and it handles the same untrusted paths the core does.
# `tests/integration/test_cli.py` legitimately uses subprocess-free fakes, and
# the test tree is not guarded anyway -- tests/integration/test_repository.py
# drives Alembic through a real subprocess on purpose.
GUARDED_DIRS = ("voxa/core", "voxa/services", "voxa/ui")

FORBIDDEN_PATTERNS = {
    r"\bsubprocess\b": "subprocess",
    r"\bos\.system\s*\(": "os.system(",
    r"\bos\.startfile\s*\(": "os.startfile(",
    r"\bos\.exec[lv]": "os.exec*",
    r"\bos\.popen\s*\(": "os.popen(",
    r"(?<![.\w])exec\s*\(": "exec(",
    r"(?<![.\w])eval\s*\(": "eval(",
    r"\bctypes\.WinDLL\b": "ctypes.WinDLL",
    r"\bctypes\.CDLL\b": "ctypes.CDLL",
}

ALLOW_COMMENT = "# execution-guard: allow"


def scan_file(path: Path) -> list[tuple[int, str, str]]:
    violations: list[tuple[int, str, str]] = []
    text = path.read_text(encoding="utf-8", errors="replace")
    for lineno, line in enumerate(text.splitlines(), start=1):
        if ALLOW_COMMENT in line:
            continue
        for pattern, label in FORBIDDEN_PATTERNS.items():
            if re.search(pattern, line):
                violations.append((lineno, label, line.strip()))
    return violations


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    found_any = False

    for guarded in GUARDED_DIRS:
        base = repo_root / guarded
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.py")):
            violations = scan_file(path)
            for lineno, label, line in violations:
                found_any = True
                rel = path.relative_to(repo_root)
                msg = f"forbidden execution primitive '{label}': {line}"
                print(f"::error file={rel},line={lineno}::{msg}")

    if found_any:
        print(
            "\nExecution-guard check FAILED: an execution primitive was found under "
            f"{', '.join(GUARDED_DIRS)}. VOXA must never invoke, load, or map a scanned "
            "file as executable code (FR-2, FR-7; docs/adr/0003-sample-handling.md). "
            f"If this is a genuine false positive, add '{ALLOW_COMMENT}' on that line "
            "with a one-line justification in the PR description.",
            file=sys.stderr,
        )
        return 1

    print("Execution-guard check passed: no forbidden execution primitives found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
