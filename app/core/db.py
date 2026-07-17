"""Database engine and session management.

Single place that constructs the SQLModel engine from Settings.DB_PATH.
Everything that needs a Session (services, API dependencies, tests)
goes through `get_session`/`init_db` here rather than creating its own
engine.
"""

from collections.abc import Iterator

from loguru import logger
from sqlalchemy import inspect, text
from sqlmodel import Session, SQLModel, create_engine

from app.core.config import settings

engine = create_engine(
    f"sqlite:///{settings.DB_PATH}",
    connect_args={"check_same_thread": False},
)


def init_db() -> None:
    SQLModel.metadata.create_all(engine)
    _add_missing_columns()


def _add_missing_columns() -> None:
    """Additive schema migration for a database created by an OLDER build.

    `create_all()` only creates tables that do not exist -- it never ALTERs an
    existing one. So when a model gains a column (Job.batch_id, added with bulk
    upload), a pre-existing docflow.db still has the old table and every INSERT
    500s with "table job has no column named batch_id". Rather than asking the
    user to delete their database (and their job history with it), diff each
    model's columns against the live table and ADD the missing ones.

    SQLite's ALTER TABLE ADD COLUMN handles exactly this case: nullable columns
    (or ones with a server default) appended in place, existing rows filled
    with NULL/default. A missing NON-nullable, default-less column cannot be
    added this way -- that would need a real migration tool -- so it is logged
    loudly instead of guessed at. New V2 columns are all nullable by design.
    """
    inspector = inspect(engine)
    with engine.connect() as conn:
        for table in SQLModel.metadata.tables.values():
            if not inspector.has_table(table.name):
                continue  # create_all just made it, or it is not ours
            existing = {col["name"] for col in inspector.get_columns(table.name)}
            for column in table.columns:
                if column.name in existing:
                    continue
                if not column.nullable and column.server_default is None:
                    logger.error(
                        f"table {table.name!r} lacks NON-NULLABLE column {column.name!r}; "
                        "cannot add it in place -- migrate or recreate the database"
                    )
                    continue
                ddl = (
                    f'ALTER TABLE "{table.name}" ADD COLUMN '
                    f'"{column.name}" {column.type.compile(engine.dialect)}'
                )
                conn.execute(text(ddl))
                logger.info(f"migrated: added column {table.name}.{column.name}")
        conn.commit()


def get_session() -> Iterator[Session]:
    with Session(engine) as session:
        yield session
