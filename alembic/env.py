"""Alembic environment. Roadmap Chunk 6.1 task 3.

The database URL is resolved from `voxa.config.settings.db_path` (the per-user
application data path) rather than hardcoded in alembic.ini, so a migration
run always targets the same database the application opens. Tests and
one-off runs override it with `alembic -x db_url=sqlite:///...`.
"""

from logging.config import fileConfig

from sqlalchemy import pool
from sqlalchemy.engine import Connection, create_engine

from alembic import context
from voxa.config import settings
from voxa.db.models import Base

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _database_url() -> str:
    override = context.get_x_argument(as_dictionary=True).get("db_url")
    if override:
        return override
    settings.db_path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{settings.db_path.as_posix()}"


def run_migrations_offline() -> None:
    context.configure(
        url=_database_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def _run(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        # SQLite cannot ALTER most column properties in place; batch mode
        # rewrites the table instead, which is what makes a future column
        # change actually applicable to an existing user database.
        render_as_batch=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = create_engine(_database_url(), poolclass=pool.NullPool)
    with connectable.connect() as connection:
        _run(connection)


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
