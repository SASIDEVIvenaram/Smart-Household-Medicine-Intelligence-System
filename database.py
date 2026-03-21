import sqlite3
import hashlib
import os
from datetime import datetime

DB_PATH = "shmis.db"


def get_connection():
    """Get a SQLite database connection with foreign keys enabled."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """
    Create all tables if they don't exist.
    Call this once at app startup.
    """
    conn = get_connection()
    cursor = conn.cursor()

    cursor.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            username      TEXT    NOT NULL UNIQUE,
            email         TEXT    NOT NULL UNIQUE,
            password_hash TEXT    NOT NULL,
            created_at    TEXT    NOT NULL
        );

        CREATE TABLE IF NOT EXISTS user_profile (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id    INTEGER NOT NULL UNIQUE,
            name       TEXT    NOT NULL,
            age        INTEGER NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS user_conditions (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id   INTEGER NOT NULL,
            condition TEXT    NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS user_medicines (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id       INTEGER NOT NULL,
            medicine_name TEXT    NOT NULL,
            dosage        TEXT,
            frequency     TEXT,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS user_allergies (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id   INTEGER NOT NULL,
            allergen  TEXT    NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS scans (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id       INTEGER NOT NULL,
            image_path    TEXT,
            ocr_text      TEXT,
            safety_status TEXT,
            ai_report     TEXT,
            scanned_at    TEXT    NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS chat_history (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            scan_id   INTEGER NOT NULL,
            user_id   INTEGER NOT NULL,
            role      TEXT    NOT NULL,
            message   TEXT    NOT NULL,
            sent_at   TEXT    NOT NULL,
            FOREIGN KEY (scan_id)  REFERENCES scans(id) ON DELETE CASCADE,
            FOREIGN KEY (user_id)  REFERENCES users(id) ON DELETE CASCADE
        );
    """)

    conn.commit()
    conn.close()
    print("[DB] Database initialised at:", DB_PATH)


# ─────────────────────────────────────────────
#  Password helpers
# ─────────────────────────────────────────────

def hash_password(password: str) -> str:
    """Return a SHA-256 hex digest of the password."""
    return hashlib.sha256(password.encode()).hexdigest()


def verify_password(password: str, stored_hash: str) -> bool:
    return hash_password(password) == stored_hash


# ─────────────────────────────────────────────
#  User: register / login / fetch
# ─────────────────────────────────────────────

def register_user(username: str, email: str, password: str):
    """
    Create a new user account.
    Returns (True, user_id) on success.
    Returns (False, error_message) if username/email already exists.
    """
    conn = get_connection()
    try:
        conn.execute(
            "INSERT INTO users (username, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
            (username.strip(), email.strip().lower(), hash_password(password),
             datetime.now().isoformat())
        )
        conn.commit()
        user_id = conn.execute(
            "SELECT id FROM users WHERE username = ?", (username.strip(),)
        ).fetchone()["id"]
        return True, user_id
    except sqlite3.IntegrityError as e:
        if "username" in str(e):
            return False, "Username already taken. Please choose another."
        elif "email" in str(e):
            return False, "An account with this email already exists."
        return False, str(e)
    finally:
        conn.close()


def login_user(username: str, password: str):
    """
    Validate credentials.
    Returns (True, user_row) on success.
    Returns (False, error_message) on failure.
    """
    conn = get_connection()
    try:
        user = conn.execute(
            "SELECT * FROM users WHERE username = ?", (username.strip(),)
        ).fetchone()
        if user is None:
            return False, "Username not found."
        if not verify_password(password, user["password_hash"]):
            return False, "Incorrect password."
        return True, dict(user)
    finally:
        conn.close()


def get_user_by_id(user_id: int):
    """Return a user row dict by ID, or None."""
    conn = get_connection()
    try:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


# ─────────────────────────────────────────────
#  Health profile: save / fetch / update
# ─────────────────────────────────────────────

def save_profile(user_id: int, name: str, age: int,
                 conditions: list, medicines: list, allergies: list):
    """
    Upsert user health profile.
    conditions  : list of str  e.g. ["diabetes", "hypertension"]
    medicines   : list of dict e.g. [{"name": "Metformin", "dosage": "500mg", "frequency": "twice daily"}]
    allergies   : list of str  e.g. ["penicillin", "ibuprofen"]
    """
    conn = get_connection()
    try:
        # Upsert basic profile
        existing = conn.execute(
            "SELECT id FROM user_profile WHERE user_id = ?", (user_id,)
        ).fetchone()
        if existing:
            conn.execute(
                "UPDATE user_profile SET name = ?, age = ? WHERE user_id = ?",
                (name, age, user_id)
            )
        else:
            conn.execute(
                "INSERT INTO user_profile (user_id, name, age) VALUES (?, ?, ?)",
                (user_id, name, age)
            )

        # Replace conditions, medicines, allergies (full overwrite)
        conn.execute("DELETE FROM user_conditions WHERE user_id = ?", (user_id,))
        for cond in conditions:
            if cond.strip():
                conn.execute(
                    "INSERT INTO user_conditions (user_id, condition) VALUES (?, ?)",
                    (user_id, cond.strip())
                )

        conn.execute("DELETE FROM user_medicines WHERE user_id = ?", (user_id,))
        for med in medicines:
            if med.get("name", "").strip():
                conn.execute(
                    "INSERT INTO user_medicines (user_id, medicine_name, dosage, frequency) VALUES (?, ?, ?, ?)",
                    (user_id, med["name"].strip(),
                     med.get("dosage", "").strip(),
                     med.get("frequency", "").strip())
                )

        conn.execute("DELETE FROM user_allergies WHERE user_id = ?", (user_id,))
        for allergen in allergies:
            if allergen.strip():
                conn.execute(
                    "INSERT INTO user_allergies (user_id, allergen) VALUES (?, ?)",
                    (user_id, allergen.strip())
                )

        conn.commit()
        return True, "Profile saved."
    except Exception as e:
        return False, str(e)
    finally:
        conn.close()


def get_profile(user_id: int) -> dict:
    """
    Return full health profile for a user as a dict:
    {
      "name": ..., "age": ...,
      "conditions": [...],
      "medicines": [{"name":..., "dosage":..., "frequency":...}, ...],
      "allergies": [...]
    }
    Returns None if no profile exists yet.
    """
    conn = get_connection()
    try:
        profile = conn.execute(
            "SELECT * FROM user_profile WHERE user_id = ?", (user_id,)
        ).fetchone()
        if not profile:
            return None

        conditions = [
            row["condition"] for row in
            conn.execute("SELECT condition FROM user_conditions WHERE user_id = ?", (user_id,)).fetchall()
        ]
        medicines = [
            {"name": row["medicine_name"], "dosage": row["dosage"], "frequency": row["frequency"]}
            for row in
            conn.execute("SELECT medicine_name, dosage, frequency FROM user_medicines WHERE user_id = ?", (user_id,)).fetchall()
        ]
        allergies = [
            row["allergen"] for row in
            conn.execute("SELECT allergen FROM user_allergies WHERE user_id = ?", (user_id,)).fetchall()
        ]

        return {
            "name": profile["name"],
            "age": profile["age"],
            "conditions": conditions,
            "medicines": medicines,
            "allergies": allergies,
        }
    finally:
        conn.close()


def profile_exists(user_id: int) -> bool:
    """Check if a user has completed their health profile."""
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT id FROM user_profile WHERE user_id = ?", (user_id,)
        ).fetchone()
        return row is not None
    finally:
        conn.close()


# ─────────────────────────────────────────────
#  Scans: save / fetch
# ─────────────────────────────────────────────

def save_scan(user_id: int, image_path: str, ocr_text: str,
              safety_status: str, ai_report: str) -> int:
    """
    Save a scan result for a user.
    Returns the new scan_id.
    """
    conn = get_connection()
    try:
        cursor = conn.execute(
            """INSERT INTO scans (user_id, image_path, ocr_text, safety_status, ai_report, scanned_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (user_id, image_path, ocr_text, safety_status, ai_report,
             datetime.now().isoformat())
        )
        conn.commit()
        return cursor.lastrowid
    finally:
        conn.close()


def get_user_scans(user_id: int) -> list:
    """
    Return all scans for a user, newest first.
    Each item is a dict with keys: id, image_path, ocr_text,
    safety_status, ai_report, scanned_at.
    """
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT * FROM scans WHERE user_id = ? ORDER BY scanned_at DESC",
            (user_id,)
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def get_scan_by_id(scan_id: int, user_id: int):
    """Return a single scan dict, only if it belongs to the given user."""
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT * FROM scans WHERE id = ? AND user_id = ?", (scan_id, user_id)
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


# ─────────────────────────────────────────────
#  Chat history: save / fetch
# ─────────────────────────────────────────────

def save_chat_message(scan_id: int, user_id: int, role: str, message: str):
    """
    Persist a single chat message tied to a scan.
    role: "user" or "assistant"
    """
    conn = get_connection()
    try:
        conn.execute(
            """INSERT INTO chat_history (scan_id, user_id, role, message, sent_at)
               VALUES (?, ?, ?, ?, ?)""",
            (scan_id, user_id, role, message, datetime.now().isoformat())
        )
        conn.commit()
    finally:
        conn.close()


def get_chat_history(scan_id: int, user_id: int) -> list:
    """
    Return all chat messages for a scan belonging to the user.
    Each item: {"role": ..., "message": ..., "sent_at": ...}
    """
    conn = get_connection()
    try:
        rows = conn.execute(
            """SELECT role, message, sent_at FROM chat_history
               WHERE scan_id = ? AND user_id = ?
               ORDER BY sent_at ASC""",
            (scan_id, user_id)
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


# ─────────────────────────────────────────────
#  LLM context builder
# ─────────────────────────────────────────────

def build_user_context_for_llm(user_id: int) -> str:
    """
    Build a plain-text context block describing the user's health
    profile and their past scans. This is injected into LLM prompts
    so the AI can give personalised, user-specific answers.
    """
    profile = get_profile(user_id)
    scans = get_user_scans(user_id)

    lines = []

    if profile:
        lines.append(f"Patient: {profile['name']}, Age: {profile['age']}")

        if profile["conditions"]:
            lines.append("Known health conditions: " + ", ".join(profile["conditions"]))
        else:
            lines.append("Known health conditions: none reported")

        if profile["medicines"]:
            med_strs = [
                f"{m['name']} ({m['dosage']}, {m['frequency']})"
                if m['dosage'] else m['name']
                for m in profile["medicines"]
            ]
            lines.append("Current medications: " + "; ".join(med_strs))
        else:
            lines.append("Current medications: none reported")

        if profile["allergies"]:
            lines.append("Known allergies: " + ", ".join(profile["allergies"]))
        else:
            lines.append("Known allergies: none reported")
    else:
        lines.append("Patient health profile: not yet set up.")

    lines.append("")

    if scans:
        lines.append(f"This patient has {len(scans)} past medicine scan(s):")
        for i, scan in enumerate(scans[:10], 1):  # cap at 10 most recent
            lines.append(
                f"  Scan {i} ({scan['scanned_at'][:10]}): "
                f"Status={scan['safety_status']} | "
                f"Text={scan['ocr_text'][:120] if scan['ocr_text'] else 'N/A'}"
            )
    else:
        lines.append("No previous scans on record for this patient.")

    return "\n".join(lines)


# ─────────────────────────────────────────────
#  Run directly to initialise DB
# ─────────────────────────────────────────────
if __name__ == "__main__":
    init_db()
    print("[DB] All tables created successfully.")
    print("[DB] File location:", os.path.abspath(DB_PATH))