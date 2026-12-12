"""Thin, read-only wrapper around pefile. Roadmap Chunk 2.1, task 1.

Opens the file read-only in binary mode and parses headers, sections, imports,
exports and resources. No function in this module -- or anywhere in voxa/core/ --
invokes, loads, or maps the analyzed file as executable code; this is a hard
invariant enforced by scripts/check_execution_guard.py in CI.
"""

from __future__ import annotations

from pathlib import Path
from types import TracebackType

import pefile

from voxa.core.exceptions import CorruptPEFile


class PEParser:
    """Context-managed handle around a parsed, read-only `pefile.PE` object.

    `fast_load=False` (the default pefile behaviour) is used deliberately: it fully
    parses the directory tables VOXA needs (imports, exports, resources, security)
    up front, trading a little extraction latency for extraction code that never
    has to remember to call `parse_data_directories()` itself.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._pe: pefile.PE | None = None

    def __enter__(self) -> pefile.PE:
        try:
            self._pe = pefile.PE(str(self.path), fast_load=False)
        except pefile.PEFormatError as exc:
            raise CorruptPEFile(str(exc)) from exc
        return self._pe

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if self._pe is not None:
            self._pe.close()
