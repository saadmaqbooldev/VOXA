"""Typed exception hierarchy for safe PE intake. Roadmap Chunk 2.2, task 2.

Every exception carries a short, non-technical `user_message` safe to show directly
in the CLI/GUI (roadmap Chunk 2.2, task 5: never leak a raw stack trace to the user).
"""

from __future__ import annotations


class VoxaFileError(Exception):
    """Base class for every file-intake failure. Never raised directly."""

    user_message: str = "The file could not be analyzed."

    def __init__(self, detail: str = "") -> None:
        self.detail = detail
        super().__init__(detail or self.user_message)


class NotAPEFile(VoxaFileError):
    """The file does not start with a valid MZ/PE signature."""

    user_message = "This file is not a Windows executable (.exe/.dll)."


class CorruptPEFile(VoxaFileError):
    """The file has an MZ/PE signature but pefile could not parse its structure."""

    user_message = "This file's structure is corrupt or truncated and cannot be read."


class UnsupportedPEFile(VoxaFileError):
    """The file parses but falls outside what VOXA supports (e.g. oversized, wrong
    file type when only .exe/.dll are accepted)."""

    user_message = "This file type is not supported."


class ExtractionTimeout(VoxaFileError):
    """Feature extraction exceeded the configured time budget."""

    user_message = "Analysis timed out for this file."
