"""One place where an exception becomes words a user may read.

Roadmap Chunk 2.2 task 5 (never leak a stack trace), Chunk 7.1 task 5 (map
exceptions to clear messages) and Chunk 7.2 task 7 (handle the Chunk 2.2 error
states with specific, non-technical messages) are the same requirement reached
from three directions. Satisfying it separately in the CLI and the GUI would
guarantee the two eventually disagree about what a missing model bundle is
called, so both import this.

The typed exceptions in `voxa/core/exceptions.py` already carry a
`user_message` written for exactly this purpose; this module's job is to reach
for it, and to decide what to say about the failures that have no such field.
Nothing here formats for a terminal or for Qt -- it returns text, and the
caller decides how to show it.
"""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy.exc import SQLAlchemyError

from voxa.config import settings
from voxa.core.exceptions import VoxaFileError


@dataclass(frozen=True)
class Failure:
    """`message` is the one-line summary; `hint` is an optional second line
    saying what to do about it. `unexpected` marks a failure we have no
    specific mapping for -- the caller may want to offer a traceback for those
    and not for the rest."""

    message: str
    hint: str = ""
    unexpected: bool = False


def failure_message(exc: BaseException) -> Failure:
    """Map an exception to user-safe text. Never includes a traceback, a frame,
    or an exception class name."""
    if isinstance(exc, VoxaFileError):
        # The internal `detail` ("offset 0x3c points past EOF") is for the log,
        # not for the person holding the file.
        return Failure(exc.user_message)

    # Imported here rather than at module scope: `voxa.core.inference.engine`
    # pulls in torch and xgboost (~2.9s), and this module is imported by
    # `voxa/ui/cli.py`, so a top-level import would make `voxa version` and
    # `voxa history` pay the model-loading cost they are deliberately written
    # to avoid. By the time one of these is raised the engine is already
    # imported, so the lazy import costs nothing when it matters.
    from voxa.core.inference.engine import ModelBundleError, SelfTestFailure

    if isinstance(exc, ModelBundleError | SelfTestFailure):
        return Failure(
            f"The detection models could not be loaded: {exc}",
            f"The model bundle in {settings.models_dir} is missing, incomplete or does "
            "not match its manifest. Re-export it with "
            "`python -m training.models.export_inference_bundle`.",
        )

    if isinstance(exc, SQLAlchemyError):
        return Failure(
            "The scan-history database could not be opened.",
            "Another copy of VOXA may be using it, or the file may be read-only.",
        )

    if isinstance(exc, OSError):
        # `strerror` is the OS's own phrasing ("Access is denied"), which is
        # both specific and non-technical -- better than anything invented here.
        return Failure(exc.strerror or str(exc) or "The file could not be read.")

    return Failure(str(exc) or "Something went wrong.", unexpected=True)


__all__ = ["Failure", "failure_message"]
