"""Engine and session factory. Roadmap Chunk 6.1 task 4.

The database lives at a per-user application data path resolved by
`voxa.config.resolve_app_data_dir()` and created on first run -- never inside
the installation directory. Tests pass an explicit path instead, so nothing in
the suite touches the real user database.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from voxa.config import settings
from voxa.db.models import Base
from voxa.db.repository import ScanRepository


def _enable_sqlite_foreign_keys(engine: Engine) -> None:
    """SQLite ignores `ON DELETE CASCADE` unless foreign keys are enabled, per
    connection -- without this, deleting a scan would orphan its feature and
    explanation rows instead of removing them."""

    @event.listens_for(engine, "connect")
    def _set_pragma(dbapi_connection, _connection_record):  # pragma: no cover - driver hook
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


def create_db_engine(db_path: Path | None = None, echo: bool = False) -> Engine:
    """`db_path=None` uses the configured per-user path, creating its parent
    directory on first run."""
    path = Path(db_path) if db_path is not None else settings.db_path
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{path.as_posix()}", echo=echo)
    _enable_sqlite_foreign_keys(engine)
    return engine


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False)


def create_all(engine: Engine) -> None:
    """Direct schema creation, for tests and first-run bootstrap. Production
    schema changes go through Alembic (`alembic upgrade head`, Chunk 6.1 task
    3) -- this is deliberately not a substitute for a migration."""
    Base.metadata.create_all(engine)


@contextmanager
def open_repository(db_path: Path | None = None) -> Iterator[ScanRepository]:
    """Engine, schema, session and repository for one unit of work, disposed on
    exit. Both interfaces use this (Chunk 7.1's CLI commands and Chunk 7.2's
    scan worker), and it lives here rather than in either of them because a
    worker thread must open its own connection -- a SQLAlchemy session is not
    safe to share across threads, and importing the CLI from the GUI to get a
    database handle would be the wrong dependency entirely.

    `create_all` here is the documented first-run bootstrap: it creates the
    schema for a user who has never run VOXA, so a first scan does not fail on
    a missing table. Schema *changes* still go through `alembic upgrade head`.
    """
    engine = create_db_engine(db_path)
    try:
        create_all(engine)
        factory = create_session_factory(engine)
        with factory() as session:
            yield ScanRepository(session)
    finally:
        engine.dispose()
