"""Small SQLite account store. Only credentials and account metadata are durable."""
import os
import secrets
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from werkzeug.security import check_password_hash, generate_password_hash

DB_PATH = Path(os.environ.get("MLBENCH_AUTH_DB", Path(__file__).resolve().parent / "instance" / "accounts.sqlite3"))
_LOCK = threading.RLock()
SCHEMA_VERSION = 2
DEFAULT_QUOTAS = {"datasets": 10, "dataset_bytes": 32 * 1024 * 1024,
                  "models": 2, "artifact_bytes": 16 * 1024 * 1024,
                  "concurrent_benchmarks": 1, "prediction_requests_per_minute": 10,
                  "auth_attempts_per_5_minutes": 10}
GUEST_QUOTAS = {key: value for key, value in DEFAULT_QUOTAS.items()
                if key != "auth_attempts_per_5_minutes"}
_DUMMY_HASH = generate_password_hash("unmatched-password", method="scrypt")


@contextmanager
def _connect():
    parent_existed = DB_PATH.parent.exists()
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not parent_existed and os.name != "nt":
        DB_PATH.parent.chmod(0o700)
    existed = DB_PATH.exists()
    connection = sqlite3.connect(DB_PATH, timeout=5)
    if not existed and os.name != "nt":
        DB_PATH.chmod(0o600)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("PRAGMA busy_timeout=5000")
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize():
    with _LOCK, _connect() as db:
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version > SCHEMA_VERSION:
            raise RuntimeError("Account database schema is newer than this MLBench version.")
        if version == 0:
            db.execute("""CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY, username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL, role TEXT NOT NULL CHECK(role IN ('user','admin')),
                active INTEGER NOT NULL DEFAULT 1, session_version INTEGER NOT NULL DEFAULT 1,
                created_at INTEGER NOT NULL, datasets INTEGER NOT NULL,
                dataset_bytes INTEGER NOT NULL, models INTEGER NOT NULL,
                artifact_bytes INTEGER NOT NULL, concurrent_benchmarks INTEGER NOT NULL,
                prediction_requests_per_minute INTEGER NOT NULL)""")
            db.execute("PRAGMA user_version=1")
            version = 1
        if version == 1:
            db.execute("ALTER TABLE users ADD COLUMN auth_attempts_per_5_minutes INTEGER NOT NULL DEFAULT 10")
            db.execute("PRAGMA user_version=2")


def public(row):
    if row is None:
        return None
    return {key: row[key] for key in ("id", "username", "role", "active", "session_version", "created_at")}


def quotas(row):
    # Existing account rows can contain older or administrator-raised values;
    # public account status never grants more resources than guest defaults.
    return {key: min(int(row[key]), value) for key, value in DEFAULT_QUOTAS.items()}


def get(user_id):
    with _connect() as db:
        return db.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()


def by_username(username):
    if not isinstance(username, str) or len(username) > 64:
        return None
    with _connect() as db:
        return db.execute("SELECT * FROM users WHERE username=? COLLATE NOCASE", (username,)).fetchone()


def create(username, password, *, admin=False):
    username = str(username).strip()
    if not 3 <= len(username) <= 64 or not all(c.isalnum() or c in "._-" for c in username):
        raise ValueError("Username must contain 3–64 letters, digits, dots, underscores, or hyphens.")
    if not isinstance(password, str) or len(password) < 12 or len(password) > 1024:
        raise ValueError("Password must contain 12–1024 characters.")
    user_id = secrets.token_hex(16)
    values = DEFAULT_QUOTAS
    with _LOCK, _connect() as db:
        try:
            db.execute("""INSERT INTO users (id, username, password_hash, role, created_at,
                datasets, dataset_bytes, models, artifact_bytes, concurrent_benchmarks,
                prediction_requests_per_minute, auth_attempts_per_5_minutes) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (user_id, username, generate_password_hash(password, method="scrypt"),
                 "admin" if admin else "user", int(time.time()), *values.values()))
        except sqlite3.IntegrityError as exc:
            raise ValueError("Account cannot be created with these details.") from exc
    return get(user_id)


def authenticate(username, password):
    row = by_username(str(username)) if isinstance(username, str) else None
    # Do comparable work for unknown accounts; never reveal which field failed.
    if row is None:
        check_password_hash(_DUMMY_HASH, str(password))
        return None
    return row if row["active"] and check_password_hash(row["password_hash"], str(password)) else None


def change_password(user_id, current, replacement):
    row = get(user_id)
    if row is None or not check_password_hash(row["password_hash"], current):
        return False
    if not isinstance(replacement, str) or not 12 <= len(replacement) <= 1024:
        raise ValueError("New password must contain 12–1024 characters.")
    with _LOCK, _connect() as db:
        db.execute("UPDATE users SET password_hash=?, session_version=session_version+1 WHERE id=?",
                   (generate_password_hash(replacement, method="scrypt"), user_id))
    return True


def invalidate_sessions(user_id):
    with _LOCK, _connect() as db:
        db.execute("UPDATE users SET session_version=session_version+1 WHERE id=?", (user_id,))


def list_users():
    with _connect() as db:
        return db.execute("SELECT * FROM users ORDER BY created_at, id LIMIT 1000").fetchall()


def update(user_id, *, role=None, active=None, quota_changes=None):
    quota_changes = quota_changes or {}
    if role is not None and role not in {"user", "admin"}:
        raise ValueError("Invalid role.")
    if active is not None and type(active) is not bool:
        raise ValueError("Active must be a boolean.")
    if any(key not in DEFAULT_QUOTAS or type(value) is not int or value < 1 or value > DEFAULT_QUOTAS[key]
           for key, value in quota_changes.items()):
        raise ValueError("Invalid quota value.")
    with _LOCK, _connect() as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
        if row is None:
            return None
        if row["role"] == "admin" and row["active"] and (role == "user" or active is False):
            count = db.execute("SELECT COUNT(*) FROM users WHERE role='admin' AND active=1").fetchone()[0]
            if count <= 1:
                raise ValueError("The last active administrator cannot be removed or deactivated.")
        fields = {}
        if role is not None: fields["role"] = role
        if active is not None: fields["active"] = int(active)
        fields.update(quota_changes)
        if role is not None or active is not None:
            fields["session_version"] = row["session_version"] + 1
        if fields:
            assignments = ", ".join(f"{key}=?" for key in fields)
            db.execute(f"UPDATE users SET {assignments} WHERE id=?", (*fields.values(), user_id))
    return get(user_id)
