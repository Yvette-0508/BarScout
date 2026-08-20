"""Engine + session helpers. SQLite by default; point DB_URL at Postgres when
you outgrow a single machine."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy.engine import Engine
from sqlmodel import Session, SQLModel, create_engine

from .config import settings

_engine: Engine | None = None


def get_engine(url: str | None = None, echo: bool = False) -> Engine:
    global _engine
    if url is not None:
        return create_engine(url, echo=echo, connect_args=_connect_args(url))
    if _engine is None:
        _engine = create_engine(
            settings.db_url, echo=echo, connect_args=_connect_args(settings.db_url)
        )
    return _engine


def _connect_args(url: str) -> dict:
    return {"check_same_thread": False} if url.startswith("sqlite") else {}


def init_db(url: str | None = None) -> Engine:
    # Import for side effect: registers every table on SQLModel.metadata.
    from . import models  # noqa: F401

    engine = get_engine(url)
    SQLModel.metadata.create_all(engine)
    return engine


@contextmanager
def session_scope(url: str | None = None) -> Iterator[Session]:
    engine = get_engine(url)
    with Session(engine) as session:
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
