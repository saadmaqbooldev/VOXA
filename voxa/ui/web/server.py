"""FastAPI server for the local web interface.

Three endpoints, deliberately few:

    GET  /                 the single-page interface
    POST /api/scan         upload a file, get a ScanResult back
    GET  /api/history      recent scans
    GET  /api/scan/{id}    one stored scan

The uploaded file is written to a temporary directory, scanned, and deleted in a
`finally` block. It is never executed, never moved into the application
directory, and never kept: a local tool has no reason to accumulate copies of
suspected malware on disk, and `docs/safe_handling.md` is explicit that live
samples do not live loose on a working machine.

**Why uploads at all, when the file is already on this machine?** Because a
browser will not hand a web page a local path -- `<input type=file>` gives the
page the file's *contents*, not its location. A path box would work only when the
browser and the server are the same machine, and would break the moment someone
opened the page from another device on localhost-forwarded port. Taking the
bytes is the honest web idiom, and the temp copy is deleted immediately.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from voxa.config import settings
from voxa.core.models.scan_result import ScanResult
from voxa.db.session import open_repository
from voxa.ui.messages import failure_message

STATIC_DIR = Path(__file__).resolve().parent / "static"

# Mirrors `settings.max_file_size_mb`, enforced here as well so an oversized
# upload is rejected before it is written to disk rather than after.
MAX_UPLOAD_BYTES = settings.max_file_size_mb * 1024 * 1024
ACCEPTED_SUFFIXES = (".exe", ".dll")


def create_app(db_path: Path | None = None, service_factory=None) -> FastAPI:
    """`service_factory` exists for tests, which must not load the real bundle."""
    app = FastAPI(
        title="VOXA",
        description="Local web interface for pre-execution ransomware triage.",
        docs_url="/api/docs",
    )

    def build_service(repository):
        if service_factory is not None:
            return service_factory(repository)
        # Imported lazily so starting the server does not pay the multi-second
        # model load before it can report that it is listening.
        from voxa.services.scan_service import ScanService

        return ScanService(repository=repository)

    @contextmanager
    def repository() -> Iterator[Any]:
        with open_repository(db_path) as repo:
            yield repo

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/version")
    def version() -> dict:
        """Everything the interface needs that is not in a scan payload.

        The web UI is forbidden from hardcoding any metric, threshold, bundle version or
        feature name: the moment a new bundle is exported, a hardcoded interface starts
        lying. So the model card, the abstain band and the reproducibility panel are all
        driven from here, and this endpoint reads the bundle's own manifest rather than
        restating anything.

        The manifest is read as JSON instead of through `ModelRegistry` deliberately:
        this endpoint must stay cheap enough to call on page load, and loading the
        registry would deserialise XGBoost, TabNet, the preprocessor and the SHAP
        explainer to answer a question about metadata.
        """
        from voxa.core.features.spec import FEATURE_COUNT, FEATURE_NAMES, FEATURE_SPEC_VERSION
        from voxa.core.models.scan_result import SCAN_RESULT_SCHEMA_VERSION

        payload: dict[str, Any] = {
            "feature_spec_version": FEATURE_SPEC_VERSION,
            "feature_count": FEATURE_COUNT,
            "feature_names": list(FEATURE_NAMES),
            "scan_result_schema_version": SCAN_RESULT_SCHEMA_VERSION,
            "max_file_size_mb": settings.max_file_size_mb,
            "accepted_suffixes": list(ACCEPTED_SUFFIXES),
            "bundle": None,
        }

        manifest_path = Path(settings.models_dir) / settings.bundle_manifest
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            # A missing or unreadable manifest is reported as `bundle: null` rather
            # than raising: the interface can still scan, and a model card that says
            # "unavailable" is better than a page that will not load at all.
            return payload

        evaluation = manifest.get("evaluation") or {}
        payload["bundle"] = {
            "version": manifest.get("bundle_version"),
            "manifest_name": settings.bundle_manifest,
            "created_at": manifest.get("created_at"),
            "training_data_tag": manifest.get("training_data_tag"),
            "label_definition": manifest.get("label_definition"),
            "supersedes": manifest.get("supersedes"),
            "feature_spec_version": manifest.get("feature_spec_version"),
            "preprocessor_fit_samples": manifest.get("preprocessor_fit_samples"),
            "caveat": manifest.get("caveat"),
            "threshold": evaluation.get("threshold"),
            "evaluation": evaluation,
            # Stated as data, not prose in the page, so it cannot drift from
            # docs/limitations.md without this list being edited.
            "not_trained_on": [
                "ransomware families absent from the training set "
                "(see the unseen-family and family-disjoint figures in "
                "docs/research_results.md)",
                "non-PE files: scripts, documents, archives, Linux or macOS binaries",
                "runtime behaviour of any kind; VOXA never executes the file",
            ],
        }
        return payload

    @app.post("/api/scan")
    # B008 is suppressed rather than worked around: `File(...)` in a default is
    # how FastAPI declares an upload parameter, and moving it into the body
    # would stop the framework recognising the endpoint at all.
    async def scan(file: UploadFile = File(...)) -> JSONResponse:  # noqa: B008
        name = Path(file.filename or "upload.bin").name
        if Path(name).suffix.lower() not in ACCEPTED_SUFFIXES:
            raise HTTPException(
                status_code=400,
                detail=f"{name} is not a .exe or .dll. VOXA analyses Windows executables only.",
            )

        temp_dir = Path(tempfile.mkdtemp(prefix="voxa-web-"))
        target = temp_dir / name
        try:
            size = 0
            with target.open("wb") as handle:
                while chunk := await file.read(1 << 20):
                    size += len(chunk)
                    if size > MAX_UPLOAD_BYTES:
                        raise HTTPException(
                            status_code=413,
                            detail=f"File exceeds the {settings.max_file_size_mb} MB limit.",
                        )
                    handle.write(chunk)

            with repository() as repo:
                result: ScanResult = build_service(repo).scan(target)
            payload = result.model_dump(mode="json")
            # The temp path is an implementation detail and would be confusing in
            # the interface; show the name the user actually uploaded.
            payload["file_path"] = name
            return JSONResponse(payload)
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001 - boundary; nothing raw reaches the browser
            failure = failure_message(exc)
            detail = failure.message + (f" {failure.hint}" if failure.hint else "")
            raise HTTPException(status_code=500, detail=detail) from exc
        finally:
            # Always, including on failure: a suspected sample does not stay on
            # disk because a scan errored.
            shutil.rmtree(temp_dir, ignore_errors=True)

    @app.get("/api/history")
    def history(
        limit: int = Query(50, ge=1, le=500),
        verdict: str | None = Query(None),
        search: str | None = Query(None),
    ) -> list[dict]:
        looks_like_hash = bool(
            search and len(search) == 64 and all(c in "0123456789abcdefABCDEF" for c in search)
        )
        with repository() as repo:
            results = repo.search(
                limit=limit,
                verdict=verdict if verdict in ("ransomware", "benign", "error") else None,
                file_name=None if looks_like_hash or not search else search,
                sha256=search if looks_like_hash else None,
            )
        return [r.model_dump(mode="json") for r in results]

    @app.get("/api/statistics")
    def statistics() -> dict:
        with repository() as repo:
            return repo.statistics()

    @app.get("/api/scan/{scan_id}")
    def stored_scan(scan_id: int) -> dict:
        with repository() as repo:
            result = repo.get_by_id(scan_id)
        if result is None:
            raise HTTPException(status_code=404, detail=f"No scan with id {scan_id}.")
        return result.model_dump(mode="json")

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    return app


def run(host: str = "127.0.0.1", port: int = 8000, db_path: Path | None = None) -> None:
    """Starts the server. `host` is validated rather than trusted: binding a
    malware scanner to a public interface turns a local tool into a service that
    accepts samples from strangers, so the loopback check is a hard refusal, not
    a default that can be overridden with a flag."""
    import uvicorn

    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError(
            f"Refusing to bind to {host!r}. VOXA's web interface is loopback-only: it "
            "analyses suspected malware, and a reachable scanner is a service that "
            "accepts malware uploads. FR-7 also requires the pipeline to stay offline."
        )
    uvicorn.run(create_app(db_path=db_path), host=host, port=port, log_level="warning")


__all__ = ["ACCEPTED_SUFFIXES", "MAX_UPLOAD_BYTES", "create_app", "run"]


if __name__ == "__main__":  # pragma: no cover - exercised by running the module
    # Without this, `python -m voxa.ui.web.server` imports the module, defines `run`,
    # never calls it, and exits silently with status 0 -- which reads exactly like a
    # server that started and detached. It is a trap worth closing even though
    # `voxa serve` is the supported entry point, because the module path is the one
    # someone reaches for when the console script is unavailable (this project's own
    # notes record `voxa.exe` being blocked by Windows Application Control).
    import argparse

    parser = argparse.ArgumentParser(
        description="Run the VOXA web interface. Equivalent to `voxa serve`."
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--db", type=Path, default=None)
    args = parser.parse_args()

    print(f"VOXA web interface on http://127.0.0.1:{args.port}")
    print("Local only - nothing is uploaded anywhere. Ctrl+C to stop.")
    run(port=args.port, db_path=args.db)
