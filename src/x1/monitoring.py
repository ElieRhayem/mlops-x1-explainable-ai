
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DB_PATH = Path(
    os.getenv(
        "MONITORING_DB_PATH",
        str(PROJECT_ROOT / "monitoring.db"),
    )
)


def initialize_monitoring_db():

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DB_PATH) as connection:

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                model_variant TEXT NOT NULL,
                prediction INTEGER NOT NULL,
                probability REAL NOT NULL,
                computation_time_ms REAL NOT NULL
            )
            """
        )

        connection.commit()


def log_prediction(
    model_variant: str,
    prediction: int,
    probability: float,
    computation_time_ms: float,
):

    timestamp = datetime.now(
        timezone.utc
    ).isoformat()

    with sqlite3.connect(DB_PATH) as connection:

        connection.execute(
            """
            INSERT INTO predictions (
                timestamp,
                model_variant,
                prediction,
                probability,
                computation_time_ms
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                timestamp,
                model_variant,
                prediction,
                probability,
                computation_time_ms,
            ),
        )

        connection.commit()


def get_monitoring_summary():

    with sqlite3.connect(DB_PATH) as connection:

        connection.row_factory = sqlite3.Row

        total = connection.execute(
            "SELECT COUNT(*) AS total FROM predictions"
        ).fetchone()["total"]

        by_model = connection.execute(
            """
            SELECT
                model_variant,
                COUNT(*) AS total_predictions,
                AVG(probability) AS average_probability,
                AVG(computation_time_ms) AS average_latency_ms,
                SUM(CASE WHEN prediction = 1 THEN 1 ELSE 0 END)
                    AS predicted_yes,
                SUM(CASE WHEN prediction = 0 THEN 1 ELSE 0 END)
                    AS predicted_no
            FROM predictions
            GROUP BY model_variant
            """
        ).fetchall()

        recent = connection.execute(
            """
            SELECT
                timestamp,
                model_variant,
                prediction,
                probability,
                computation_time_ms
            FROM predictions
            ORDER BY id DESC
            LIMIT 10
            """
        ).fetchall()

    return {
        "total_predictions": total,
        "models": [dict(row) for row in by_model],
        "recent_predictions": [dict(row) for row in recent],
    }
