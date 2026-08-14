import sqlite3
import uuid
from datetime import datetime, timezone

DB_PATH = "data/analyses.db"


def _connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create the analyses table if it does not exist."""
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analyses (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                filename TEXT NOT NULL,
                classification TEXT NOT NULL,
                risk_level TEXT NOT NULL,
                prediction TEXT NOT NULL,
                report_path TEXT NOT NULL,
                plot_path TEXT NOT NULL
            )
            """
        )


def insert_analysis(filename, classification, risk_level, prediction, report_path, plot_path):
    """Insert a completed analysis record and return its id."""
    analysis_id = str(uuid.uuid4())
    created_at = datetime.now(timezone.utc).isoformat()
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO analyses
                (id, created_at, filename, classification, risk_level, prediction, report_path, plot_path)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (analysis_id, created_at, filename, classification, risk_level, prediction, report_path, plot_path),
        )
    return analysis_id


def get_analyses():
    """Return all analysis records, newest first."""
    with _connect() as conn:
        rows = conn.execute("SELECT * FROM analyses ORDER BY created_at DESC").fetchall()
        return [dict(row) for row in rows]


def get_analysis(analysis_id):
    """Return a single analysis record by id, or None if not found."""
    with _connect() as conn:
        row = conn.execute("SELECT * FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
        return dict(row) if row else None
