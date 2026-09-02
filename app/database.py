"""
database.py
-----------
Lightweight SQLite persistence layer for logging prediction requests.
Kept separate from model.py and main.py to demonstrate separation of concerns.
"""

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Iterator

DB_PATH = "predictions.db"


class PredictionLogger:
    """Handles writing and reading prediction history in SQLite."""

    def __init__(self, db_path: str = DB_PATH) -> None:
        self.db_path = db_path
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    predicted_class TEXT NOT NULL,
                    confidence REAL NOT NULL
                )
                """
            )

    def log(self, predicted_class: str, confidence: float) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO predictions (timestamp, predicted_class, confidence) VALUES (?, ?, ?)",
                (datetime.now(timezone.utc).isoformat(), predicted_class, confidence),
            )

    def recent(self, limit: int = 10) -> list[dict]:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(row) for row in rows]
