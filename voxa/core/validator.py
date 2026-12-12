"""Safe PE intake. Roadmap Chunk 2.2, task 1-3.

Confirms a file is a readable, size-bounded, structurally-plausible PE before any
feature extraction touches it. The file is opened read-only, in binary mode, and is
never executed, loaded as a library, or mapped for execution by any function here or
downstream in voxa/core/features/ -- enforced by scripts/check_execution_guard.py in
CI and documented in docs/adr/0003-sample-handling.md.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import logging
import struct
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from voxa.core.exceptions import (
    ExtractionTimeout,
    NotAPEFile,
    UnsupportedPEFile,
)

logger = logging.getLogger(__name__)

MAX_FILE_SIZE_BYTES = 100 * 1024 * 1024  # 100 MB, per roadmap Chunk 2.2 task 1
DEFAULT_EXTRACTION_TIMEOUT_SECONDS = 15
ACCEPTED_EXTENSIONS = (".exe", ".dll")

_DOS_HEADER_SIZE = 64
_MZ_MAGIC = b"MZ"
_PE_MAGIC = b"PE\x00\x00"

T = TypeVar("T")


def compute_sha256(path: Path) -> str:
    """Stream the file in fixed-size chunks so a 100 MB file never loads fully
    into memory just to hash it."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_pe(path: Path) -> str:
    """Raise a typed VoxaFileError if `path` is not a safe, plausible PE file to
    hand to the extractor. Returns the file's SHA-256 hash on success, since every
    failure path needs to log with the hash and computing it once here (rather than
    again in the extractor) avoids re-reading the file.
    """
    if not path.exists():
        raise NotAPEFile("File does not exist.")
    if not path.is_file():
        raise NotAPEFile("Path is not a regular file.")

    size = path.stat().st_size
    if size == 0:
        raise NotAPEFile("File is empty.")
    if size > MAX_FILE_SIZE_BYTES:
        raise UnsupportedPEFile(
            f"File size {size} bytes exceeds the {MAX_FILE_SIZE_BYTES}-byte cap."
        )
    if path.suffix.lower() not in ACCEPTED_EXTENSIONS:
        raise UnsupportedPEFile(
            f"Only {', '.join(ACCEPTED_EXTENSIONS)} files are accepted, got '{path.suffix}'."
        )

    with open(path, "rb") as f:
        header = f.read(_DOS_HEADER_SIZE)
        if len(header) < _DOS_HEADER_SIZE or header[:2] != _MZ_MAGIC:
            file_hash = compute_sha256(path)
            logger.info("Rejected non-PE file %s (sha256=%s): missing MZ magic", path, file_hash)
            raise NotAPEFile("Missing MZ magic bytes.")

        (e_lfanew,) = struct.unpack("<I", header[60:64])
        f.seek(e_lfanew)
        pe_signature = f.read(4)
        if pe_signature != _PE_MAGIC:
            file_hash = compute_sha256(path)
            logger.info(
                "Rejected non-PE file %s (sha256=%s): missing PE signature at 0x%x",
                path,
                file_hash,
                e_lfanew,
            )
            raise NotAPEFile("Missing PE signature.")

    file_hash = compute_sha256(path)
    logger.debug("Validated PE file %s (sha256=%s, size=%d)", path, file_hash, size)
    return file_hash


def run_with_timeout(
    fn: Callable[..., T],
    *args: object,
    timeout: float = DEFAULT_EXTRACTION_TIMEOUT_SECONDS,
    **kwargs: object,
) -> T:
    """Run `fn(*args, **kwargs)` on a worker thread and raise ExtractionTimeout if
    it doesn't finish within `timeout` seconds. A thread (not a process) because
    pefile parsing is CPU-bound but not GIL-releasing enough to need a process pool,
    and a thread avoids the pickling/startup cost of a fresh process per scan; the
    runaway thread is abandoned (Python has no safe cross-platform thread-kill) but
    the caller gets control back and can report the timeout instead of hanging.
    """
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(fn, *args, **kwargs)
        try:
            return future.result(timeout=timeout)
        except concurrent.futures.TimeoutError as exc:
            raise ExtractionTimeout(f"Extraction exceeded {timeout}s timeout.") from exc
