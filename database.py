"""SQLite persistence for saved prediction reports."""
import sqlite3
from pathlib import Path
from datetime import datetime, timezone

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "healthtrack.db"

def get_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection

def initialize_database():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symptoms TEXT NOT NULL,
                predictions TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

def save_prediction(symptoms, predictions):
    """Save symptoms and a JSON representation of the prediction list."""
    import json
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with get_connection() as connection:
        cursor = connection.execute(
            """INSERT INTO prediction_history (symptoms, predictions, created_at)
               VALUES (?, ?, ?)""",
            (symptoms, json.dumps(predictions), created_at),
        )
        return cursor.lastrowid

def get_recent_predictions(limit=10):
    import json
    with get_connection() as connection:
        rows = connection.execute(
            """SELECT id, symptoms, predictions, created_at
               FROM prediction_history ORDER BY id DESC LIMIT ?""",
            (limit,),
        ).fetchall()
    return [
        {
            "id": row["id"],
            "symptoms": row["symptoms"],
            "predictions": json.loads(row["predictions"]),
            "created_at": row["created_at"],
        }
        for row in rows
    ]
