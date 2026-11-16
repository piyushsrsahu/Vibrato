import os
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

DEFAULT_DB = Path(__file__).resolve().parent.parent / "data" / "history.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created     TEXT NOT NULL,
    mode        TEXT NOT NULL,
    exercise    TEXT NOT NULL,
    transpose   INTEGER DEFAULT 0,
    note_acc    REAL,
    time_acc    REAL,
    mean_cents  REAL,
    quality     TEXT,
    duration    REAL
)
"""
COLUMNS = (
    "mode",
    "exercise",
    "transpose",
    "note_acc",
    "time_acc",
    "mean_cents",
    "quality",
    "duration",
)


def db_path():
    # tests and demos point this at a throwaway file
    return Path(os.environ.get("VIBRATO_DB", DEFAULT_DB))


def connect(path=None):
    path = Path(path or db_path())
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute(SCHEMA)
    return conn


def add(conn, created=None, **row):
    bad = set(row) - set(COLUMNS)
    if bad:
        raise ValueError(f"unknown column(s): {', '.join(sorted(bad))}")
    row["created"] = (created or datetime.now()).isoformat(timespec="seconds")
    # column names come from the whitelist above, values are bound parameters
    sql = f"INSERT INTO sessions ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})"
    with conn:
        return conn.execute(sql, list(row.values())).lastrowid


def fetch(conn, exercise=None):
    sql, args = "SELECT * FROM sessions", ()
    if exercise:
        sql, args = sql + " WHERE exercise = ?", (exercise,)
    df = pd.read_sql_query(sql + " ORDER BY created, id", conn, params=args)
    df["created"] = pd.to_datetime(df["created"])
    return df


def clear(conn):
    with conn:
        conn.execute("DELETE FROM sessions")
