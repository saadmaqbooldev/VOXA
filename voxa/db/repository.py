"""`ScanRepository` -- the only module that touches the ORM. Roadmap Chunk 6.1
task 2, FR-9.

Everything above this layer (Chunk 6.3's `scan()`, Phase 7's interfaces) works
in terms of `ScanResult`, never ORM rows: `save()` takes a `ScanResult` and
every read returns one, so the persistence schema can change behind an Alembic
migration without the service layer noticing.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from voxa.core.features.spec import FEATURE_NAMES
from voxa.core.models.prediction import StageTimings
from voxa.core.models.scan_result import ExplanationEntry, ScanResult, Verdict
from voxa.db.models import Scan, ScanExplanation, ScanFeature


def _to_row(result: ScanResult) -> Scan:
    return Scan(
        file_name=result.file_name,
        file_path=result.file_path,
        sha256=result.sha256,
        file_size=result.file_size,
        scanned_at=result.scanned_at,
        verdict=result.verdict,
        ensemble_confidence=result.ensemble_confidence,
        xgb_probability=result.xgb_probability,
        tabnet_probability=result.tabnet_probability,
        models_agreed=bool(result.models_agreed),
        model_version=result.model_version,
        spec_version=result.spec_version,
        duration_ms=result.duration_ms,
        suspicious_characteristics=list(result.suspicious_characteristics),
        error_message=result.error_message,
        stage_timings=result.timings.model_dump(),
        features=[
            ScanFeature(feature_name=name, value=float(value))
            for name, value in result.features.items()
        ],
        explanations=[
            ScanExplanation(
                feature_name=entry.feature_name,
                attribution_value=entry.attribution_value,
                rank=entry.rank,
                rendered_text=entry.rendered_text,
            )
            for entry in result.explanations
        ],
    )


def _to_result(row: Scan) -> ScanResult:
    # Features are rebuilt in frozen FEATURE_NAMES order regardless of the
    # order rows came back in -- ScanResult validates that order, and relying
    # on database row ordering for it would be a latent bug.
    stored = {feature.feature_name: feature.value for feature in row.features}
    if stored and set(stored) != set(FEATURE_NAMES):
        # save() writes all 23 features or none, in one transaction, so this is
        # a corrupt row rather than a reachable application state -- surfaced
        # explicitly because silently zero-filling would feed wrong values into
        # whatever reads the history.
        missing = sorted(set(FEATURE_NAMES) - set(stored))
        raise ValueError(
            f"Scan {row.id} stores {len(stored)} of {len(FEATURE_NAMES)} features; "
            f"missing {missing}. The row is corrupt."
        )
    features = {name: stored[name] for name in FEATURE_NAMES} if stored else {}

    explanations = tuple(
        ExplanationEntry(
            feature_name=entry.feature_name,
            attribution_value=entry.attribution_value,
            rank=entry.rank,
            rendered_text=entry.rendered_text,
        )
        for entry in sorted(row.explanations, key=lambda e: e.rank)
    )

    return ScanResult(
        file_name=row.file_name,
        file_path=row.file_path,
        sha256=row.sha256,
        file_size=row.file_size,
        scanned_at=row.scanned_at,
        verdict=row.verdict,  # type: ignore[arg-type]
        ensemble_confidence=row.ensemble_confidence,
        xgb_probability=row.xgb_probability,
        tabnet_probability=row.tabnet_probability,
        models_agreed=bool(row.models_agreed),
        model_version=row.model_version,
        spec_version=row.spec_version,
        duration_ms=row.duration_ms,
        features=features,
        explanations=explanations,
        suspicious_characteristics=tuple(row.suspicious_characteristics or ()),
        error_message=row.error_message,
        # Rows written before migration 79f19d71a8da have no stage timings; an
        # all-zero StageTimings is the honest representation of "not recorded"
        # rather than inventing numbers.
        timings=StageTimings(**(row.stage_timings or {})),
    )


class ScanRepository:
    def __init__(self, session: Session):
        self._session = session

    def save(self, result: ScanResult) -> int:
        """Returns the new scan's primary key."""
        row = _to_row(result)
        self._session.add(row)
        self._session.commit()
        return row.id

    def get_by_id(self, scan_id: int) -> ScanResult | None:
        row = self._session.get(Scan, scan_id)
        return _to_result(row) if row is not None else None

    def list_recent(self, limit: int = 50, verdict: Verdict | None = None) -> list[ScanResult]:
        """`verdict` filters in SQL rather than in the caller, so `limit` means
        "the N most recent matching scans" -- filtering a limited page in Python
        would silently return fewer (Chunk 7.1's `history --verdict`)."""
        query = select(Scan).order_by(Scan.scanned_at.desc(), Scan.id.desc())
        if verdict is not None:
            query = query.where(Scan.verdict == verdict)
        rows = self._session.scalars(query.limit(limit)).all()
        return [_to_result(row) for row in rows]

    def search_by_hash(self, sha256: str) -> list[ScanResult]:
        """Every scan of one file, newest first -- the indexed lookup behind
        "have we seen this hash before?" (task 5)."""
        rows = self._session.scalars(
            select(Scan)
            .where(Scan.sha256 == sha256)
            .order_by(Scan.scanned_at.desc(), Scan.id.desc())
        ).all()
        return [_to_result(row) for row in rows]

    def search(
        self,
        limit: int = 500,
        verdict: Verdict | None = None,
        file_name: str | None = None,
        sha256: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> list[ScanResult]:
        """Chunk 7.3's history filters (tasks 1 and 3) as one indexed query.

        Every criterion is applied in SQL for the same reason `list_recent`'s
        verdict filter is: narrowing an already-limited page in Python would
        silently return fewer rows than `limit` asked for. `file_name` is a
        case-insensitive substring match; `sha256` is an exact, case-insensitive
        match on the indexed column, because a partial hash is not a thing
        anybody means to search for.
        """
        query = select(Scan)
        if verdict is not None:
            query = query.where(Scan.verdict == verdict)
        if file_name:
            query = query.where(Scan.file_name.ilike(f"%{file_name}%"))
        if sha256:
            query = query.where(func.lower(Scan.sha256) == sha256.strip().lower())
        if since is not None:
            query = query.where(Scan.scanned_at >= since)
        if until is not None:
            query = query.where(Scan.scanned_at <= until)
        rows = self._session.scalars(
            query.order_by(Scan.scanned_at.desc(), Scan.id.desc()).limit(limit)
        ).all()
        return [_to_result(row) for row in rows]

    def ids_for(self, results: Sequence[ScanResult]) -> list[int]:
        """Primary keys are not part of the `ScanResult` contract, so a view that
        needs to delete or export a row it is displaying has to ask. Matched on
        (sha256, scanned_at), which `save()` writes together in one transaction
        and which is unique in practice down to the microsecond."""
        found: list[int] = []
        for result in results:
            row_id = self._session.scalar(
                select(Scan.id).where(
                    Scan.sha256 == result.sha256, Scan.scanned_at == result.scanned_at
                )
            )
            if row_id is not None:
                found.append(int(row_id))
        return found

    def statistics(self) -> dict[str, float | int]:
        """Chunk 7.3 task 6's aggregates, computed in SQL rather than by loading
        every scan.

        `average_confidence` deliberately excludes error rows: their 0.0 is a
        documented placeholder, and averaging it in would drag the figure down
        in proportion to how many files failed to parse, which is not what
        "average confidence" means to anyone reading it.
        """
        total = self.count()
        detections = int(
            self._session.scalar(
                select(func.count()).select_from(Scan).where(Scan.verdict == "ransomware")
            )
            or 0
        )
        failures = int(
            self._session.scalar(
                select(func.count()).select_from(Scan).where(Scan.verdict == "error")
            )
            or 0
        )
        average = self._session.scalar(
            select(func.avg(Scan.ensemble_confidence)).where(Scan.verdict != "error")
        )
        return {
            "scans": total,
            "detections": detections,
            "failures": failures,
            "average_confidence": float(average) if average is not None else 0.0,
        }

    def delete_all(self) -> int:
        """Task 5's bulk clear. Child rows go explicitly, because a bulk
        `DELETE` bypasses the ORM-level cascade -- the same reason
        `delete_older_than` does it."""
        total = self.count()
        if total == 0:
            return 0
        self._session.execute(delete(ScanFeature))
        self._session.execute(delete(ScanExplanation))
        self._session.execute(delete(Scan))
        self._session.commit()
        return total

    def delete(self, scan_id: int) -> bool:
        """True if a row was deleted. Child feature/explanation rows go with it
        (`cascade="all, delete-orphan"` plus the SQLite foreign-key pragma in
        voxa/db/session.py)."""
        row = self._session.get(Scan, scan_id)
        if row is None:
            return False
        self._session.delete(row)
        self._session.commit()
        return True

    def export(self) -> list[dict]:
        """Every scan as plain, JSON-serializable dicts, newest first -- the
        caller decides the file format (Phase 7's CLI/GUI), so no format
        decision is baked in here."""
        return [result.model_dump(mode="json") for result in self.list_recent(limit=self.count())]

    def count(self) -> int:
        return int(self._session.scalar(select(func.count()).select_from(Scan)) or 0)

    def delete_older_than(self, cutoff: datetime) -> int:
        """Task 6's retention primitive: drop history older than `cutoff` and
        return how many scans went. Child rows are removed explicitly because a
        bulk `DELETE` statement bypasses the ORM-level cascade."""
        doomed: Sequence[int] = self._session.scalars(
            select(Scan.id).where(Scan.scanned_at < cutoff)
        ).all()
        if not doomed:
            return 0
        self._session.execute(delete(ScanFeature).where(ScanFeature.scan_id.in_(doomed)))
        self._session.execute(delete(ScanExplanation).where(ScanExplanation.scan_id.in_(doomed)))
        self._session.execute(delete(Scan).where(Scan.id.in_(doomed)))
        self._session.commit()
        return len(doomed)


def verdict_of(probability: float, threshold: float) -> Verdict:
    """Shared verdict rule so the engine, the service layer and the repository
    cannot disagree about what a probability means."""
    return "ransomware" if probability >= threshold else "benign"
