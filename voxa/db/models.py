"""SQLAlchemy 2.x ORM models for scan history. Roadmap Chunk 6.1 task 1, FR-9.

Three tables as specified: `scans`, `scan_features`, `scan_explanations`.

Two documented additions to the roadmap's column list, both needed by Chunk
6.3 rather than invented here:
  * `scans.error_message` -- Chunk 6.3 task 5 requires a failed scan to be a
    persisted, structured result rather than an exception reaching the UI,
    which needs somewhere to record why it failed.
  * `scans.suspicious_characteristics` -- Chunk 6.3 task 3's rule-based
    findings, stored as a JSON array on the row rather than in a fourth table,
    to stay close to the three-table schema the roadmap enumerates.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class Scan(Base):
    __tablename__ = "scans"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    file_name: Mapped[str] = mapped_column(String(512))
    file_path: Mapped[str] = mapped_column(Text)
    sha256: Mapped[str] = mapped_column(String(64))
    file_size: Mapped[int] = mapped_column(Integer)
    scanned_at: Mapped[datetime] = mapped_column(DateTime)

    verdict: Mapped[str] = mapped_column(String(32))
    ensemble_confidence: Mapped[float] = mapped_column(Float)
    xgb_probability: Mapped[float] = mapped_column(Float)
    tabnet_probability: Mapped[float] = mapped_column(Float)
    models_agreed: Mapped[bool] = mapped_column(Integer)

    model_version: Mapped[str] = mapped_column(String(64))
    spec_version: Mapped[str] = mapped_column(String(32))
    duration_ms: Mapped[float] = mapped_column(Float)

    suspicious_characteristics: Mapped[list[str]] = mapped_column(JSON, default=list)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Per-stage breakdown of duration_ms (Chunk 6.2 task 6), added by migration
    # 79f19d71a8da. Nullable so rows written under the initial revision -- which
    # had no such column -- stay readable instead of needing a backfill that
    # would have to invent timings nobody measured.
    stage_timings: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    features: Mapped[list[ScanFeature]] = relationship(
        back_populates="scan", cascade="all, delete-orphan", lazy="selectin"
    )
    explanations: Mapped[list[ScanExplanation]] = relationship(
        back_populates="scan", cascade="all, delete-orphan", lazy="selectin"
    )

    # Task 5: a repeat scan of a known hash must be findable instantly, and
    # list_recent() orders by scanned_at on every call.
    __table_args__ = (
        Index("ix_scans_sha256", "sha256"),
        Index("ix_scans_scanned_at", "scanned_at"),
    )


class ScanFeature(Base):
    __tablename__ = "scan_features"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    scan_id: Mapped[int] = mapped_column(ForeignKey("scans.id", ondelete="CASCADE"))
    feature_name: Mapped[str] = mapped_column(String(64))
    value: Mapped[float] = mapped_column(Float)

    scan: Mapped[Scan] = relationship(back_populates="features")

    __table_args__ = (Index("ix_scan_features_scan_id", "scan_id"),)


class ScanExplanation(Base):
    __tablename__ = "scan_explanations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    scan_id: Mapped[int] = mapped_column(ForeignKey("scans.id", ondelete="CASCADE"))
    feature_name: Mapped[str] = mapped_column(String(64))
    attribution_value: Mapped[float] = mapped_column(Float)
    rank: Mapped[int] = mapped_column(Integer)
    rendered_text: Mapped[str] = mapped_column(Text)

    scan: Mapped[Scan] = relationship(back_populates="explanations")

    __table_args__ = (Index("ix_scan_explanations_scan_id", "scan_id"),)
