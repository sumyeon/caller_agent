from __future__ import annotations

import sqlite3
import time
from pathlib import Path

from .config import MEMO_MAX_LEN, SQLITE_PATH


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or SQLITE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS map_memos (
            fn TEXT PRIMARY KEY,
            body TEXT NOT NULL,
            updated_at REAL NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def get_memo(fn: str, db_path: Path | None = None) -> str:
    conn = _connect(db_path)
    row = conn.execute("SELECT body FROM map_memos WHERE fn = ?", (fn,)).fetchone()
    conn.close()
    return row[0] if row else ""


def set_memo(fn: str, body: str, db_path: Path | None = None) -> None:
    if len(body) > MEMO_MAX_LEN:
        raise ValueError(f"memo exceeds {MEMO_MAX_LEN} characters")
    conn = _connect(db_path)
    now = time.time()
    conn.execute(
        """
        INSERT INTO map_memos (fn, body, updated_at)
        VALUES (?, ?, ?)
        ON CONFLICT(fn) DO UPDATE SET body = excluded.body, updated_at = excluded.updated_at
        """,
        (fn, body, now),
    )
    conn.commit()
    conn.close()


def fns_with_memos(db_path: Path | None = None) -> set[str]:
    conn = _connect(db_path)
    rows = conn.execute(
        "SELECT fn FROM map_memos WHERE LENGTH(TRIM(body)) > 0"
    ).fetchall()
    conn.close()
    return {r[0] for r in rows}


def clear_all_memos(db_path: Path | None = None) -> int:
    """Remove every memo row. Returns deleted row count via SQLite changes()."""
    conn = _connect(db_path)
    conn.execute("DELETE FROM map_memos")
    row = conn.execute("SELECT changes()").fetchone()
    n = int(row[0]) if row else 0
    conn.commit()
    conn.close()
    return n

