"""FastAPI dependency injection helpers — auth-free build."""

from __future__ import annotations

from sqlalchemy.orm import Session

from backend.db import User, get_session


def db_session():
    session = get_session()
    try:
        yield session
    finally:
        session.close()


def _stub_user(session: Session) -> User:
    """Get or create the single local user (no auth required)."""
    user = session.get(User, 1)
    if not user:
        user = User(id=1, email="local@pipeline-optima", hashed_password="", name="Local User")
        session.add(user)
        try:
            session.commit()
            session.refresh(user)
        except Exception:
            session.rollback()
            user = session.get(User, 1)
    return user  # type: ignore[return-value]


def current_user(session: Session = None) -> User:  # type: ignore[assignment]
    """Auth-free: always returns local stub user."""
    s = get_session()
    try:
        return _stub_user(s)
    finally:
        s.close()


def optional_user() -> User | None:
    """Auth-free: always returns local stub user."""
    s = get_session()
    try:
        return _stub_user(s)
    finally:
        s.close()
