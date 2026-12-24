"""SQLite-backed session repository with per-session owner token hashing."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import sqlite3
import threading
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

from advay.conversation.session import SessionRecord


def _hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


class SessionRepository:
    """Parameterized SQLite repository enforcing strict session-owner isolation."""

    def __init__(self, db_path: str | Path = Path("data/advay_sessions.db")) -> None:
        self._lock = threading.Lock()
        self._is_memory = str(db_path) == ":memory:"
        if self._is_memory:
            self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        else:
            path = Path(db_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    owner_token_hash TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback (
                    feedback_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    response_id TEXT,
                    rating TEXT NOT NULL,
                    comment TEXT,
                    created_at_utc TEXT NOT NULL
                )
                """
            )
            self._conn.commit()

    def create_session(self, title: str = "New conversation") -> tuple[SessionRecord, str]:
        """Create a new isolated session and return (session, plaintext_owner_token)."""
        session_id = str(uuid.uuid4())
        owner_token = secrets.token_urlsafe(32)
        token_hash = _hash_token(owner_token)
        record = SessionRecord(session_id=session_id, title=title[:80])
        now_iso = record.created_at_utc.isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO sessions (
                    session_id, owner_token_hash, payload_json, created_at_utc, updated_at_utc
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, token_hash, record.model_dump_json(), now_iso, now_iso),
            )
            self._conn.commit()
        return record, owner_token

    def get_session_if_authorized(
        self, session_id: str, owner_token: str | None
    ) -> SessionRecord | None:
        """Return session only when the caller presents the matching owner token."""
        if not owner_token:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT owner_token_hash, payload_json FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        expected_hash = str(row["owner_token_hash"])
        provided_hash = _hash_token(owner_token)
        if not hmac.compare_digest(provided_hash, expected_hash):
            return None
        return SessionRecord.model_validate_json(str(row["payload_json"]))

    def exists(self, session_id: str) -> bool:
        """Check whether a session ID exists without exposing its contents."""
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        return row is not None

    def save_session(self, record: SessionRecord) -> None:
        """Persist updated session state with updated UTC timestamp."""
        record.updated_at_utc = datetime.now(UTC)
        with self._lock:
            self._conn.execute(
                """
                UPDATE sessions
                SET payload_json = ?, updated_at_utc = ?
                WHERE session_id = ?
                """,
                (record.model_dump_json(), record.updated_at_utc.isoformat(), record.session_id),
            )
            self._conn.commit()

    def delete_session_if_authorized(self, session_id: str, owner_token: str | None) -> bool:
        """Delete a session and its feedback only when owned by caller."""
        if self.get_session_if_authorized(session_id, owner_token) is None:
            return False
        with self._lock:
            self._conn.execute("DELETE FROM feedback WHERE session_id = ?", (session_id,))
            self._conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            self._conn.commit()
        return True

    def save_feedback(
        self,
        *,
        session_id: str,
        rating: str,
        response_id: str | None = None,
        comment: str | None = None,
    ) -> str:
        """Store user feedback linked to an authorized session."""
        feedback_id = str(uuid.uuid4())
        now_iso = datetime.now(UTC).isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO feedback (
                    feedback_id, session_id, response_id, rating, comment, created_at_utc
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (feedback_id, session_id, response_id, rating, comment, now_iso),
            )
            self._conn.commit()
        return feedback_id

    def cleanup_expired_sessions(self, retention_days: int = 7) -> int:
        """Delete sessions older than `retention_days`."""
        cutoff = (datetime.now(UTC) - timedelta(days=retention_days)).isoformat()
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM sessions WHERE updated_at_utc < ?",
                (cutoff,),
            )
            self._conn.commit()
            return int(cur.rowcount or 0)

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()
