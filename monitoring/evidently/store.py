"""
store.py
--------
Lightweight SQLite-backed prediction logger for Evidently AI drift monitoring.

Stores the 16 engineered features along with predicted country, confidence score,
endpoint type, and UTC timestamp for every inference request.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Optional, Sequence

import pandas as pd

from app.core.config import settings


class PredictionStore:
    """Thread-safe SQLite store for production inference logs."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self._db_path = Path(db_path) if db_path else settings.DRIFT_DB_PATH
        self._lock = threading.Lock()
        self._initialized = False

    @property
    def db_path(self) -> Path:
        return self._db_path

    def configure(self, db_path: Path) -> None:
        """Reconfigure database path (primarily for isolated testing)."""
        with self._lock:
            self._db_path = Path(db_path)
            self._initialized = False

    def _ensure_table(self) -> None:
        if self._initialized:
            return
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self._db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS prediction_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    predicted_country TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    features_json TEXT NOT NULL
                )
                """
            )
            conn.commit()
        self._initialized = True

    def log_predictions(self, predictions: Sequence[Any], endpoint: str) -> int:
        """
        Persist a sequence of ``PredictionResponse`` objects into SQLite.
        Returns the number of rows inserted.
        """
        if not predictions:
            return 0

        now_iso = datetime.now(timezone.utc).isoformat()
        rows = [
            (
                now_iso,
                endpoint,
                str(pred.predicted_country),
                float(pred.confidence),
                json.dumps(pred.features_used),
            )
            for pred in predictions
        ]

        with self._lock:
            self._ensure_table()
            with sqlite3.connect(self._db_path) as conn:
                conn.executemany(
                    """
                    INSERT INTO prediction_logs
                        (created_at, endpoint, predicted_country, confidence, features_json)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    rows,
                )
                conn.commit()
        return len(rows)

    def count(self) -> int:
        """Return total number of logged prediction records."""
        with self._lock:
            self._ensure_table()
            with sqlite3.connect(self._db_path) as conn:
                row = conn.execute("SELECT COUNT(*) FROM prediction_logs").fetchone()
                return int(row[0]) if row else 0

    def load_recent_dataframe(self, limit: int = 500) -> pd.DataFrame:
        """
        Load the most recent ``limit`` prediction logs as a DataFrame with
        all 16 feature columns plus ``predicted_country``.
        """
        with self._lock:
            self._ensure_table()
            with sqlite3.connect(self._db_path) as conn:
                cursor = conn.execute(
                    """
                    SELECT predicted_country, features_json
                    FROM prediction_logs
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (int(limit),),
                )
                rows = cursor.fetchall()

        if not rows:
            return pd.DataFrame()

        records = []
        for country, features_json in reversed(rows):
            record = json.loads(features_json)
            record["predicted_country"] = country
            records.append(record)

        return pd.DataFrame(records)


prediction_store = PredictionStore()
