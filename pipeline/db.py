"""SQLite user store: unique usernames + password hashes."""
import os
import sqlite3
from datetime import datetime, timezone

from dotenv import load_dotenv
from werkzeug.security import check_password_hash, generate_password_hash

load_dotenv()

DB_PATH = os.getenv("DATABASE_PATH", "users.db")


def _conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with _conn() as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS users (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   username TEXT UNIQUE NOT NULL,
                   password_hash TEXT NOT NULL,
                   created_at TEXT NOT NULL
               )"""
        )


def add_user(username, password):
    with _conn() as conn:
        conn.execute(
            "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
            (username, generate_password_hash(password), datetime.now(timezone.utc).isoformat()),
        )


def set_password(username, password):
    with _conn() as conn:
        cur = conn.execute(
            "UPDATE users SET password_hash = ? WHERE username = ?",
            (generate_password_hash(password), username),
        )
        return cur.rowcount > 0


def delete_user(username):
    with _conn() as conn:
        return conn.execute("DELETE FROM users WHERE username = ?", (username,)).rowcount > 0


def list_users():
    with _conn() as conn:
        return [dict(r) for r in conn.execute("SELECT username, created_at FROM users ORDER BY id")]


def verify_user(username, password):
    with _conn() as conn:
        row = conn.execute(
            "SELECT password_hash FROM users WHERE username = ?", (username,)
        ).fetchone()
    return row is not None and check_password_hash(row["password_hash"], password)
