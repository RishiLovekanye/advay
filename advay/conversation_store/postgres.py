"""PostgreSQL repository: same interface and SQL as SQLite, for production."""

from __future__ import annotations

import threading

import psycopg
from psycopg.rows import dict_row

from advay.conversation_store.repository import SessionRepository


class _Connection:
    """Adapts psycopg to the sqlite3 calls the repository makes; reconnects once if dropped."""

    def __init__(self, url: str) -> None:
        self._url = url
        self._conn = self._connect()

    def _connect(self):
        return psycopg.connect(self._url, autocommit=True, row_factory=dict_row,
                               client_encoding="utf8")

    def execute(self, sql: str, params: tuple = ()):
        query = sql.replace("?", "%s")
        try:
            return self._conn.execute(query, params)
        except psycopg.OperationalError:
            self._conn = self._connect()
            return self._conn.execute(query, params)

    def commit(self) -> None:
        """Statements autocommit."""

    def close(self) -> None:
        self._conn.close()


class PostgresSessionRepository(SessionRepository):
    def __init__(self, url: str) -> None:
        self._lock = threading.Lock()
        self._is_memory = False
        self._conn = _Connection(url)
        self._init_schema()
