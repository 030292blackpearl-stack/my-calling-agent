import json
import sqlite3
import uuid
from pathlib import Path
from typing import Any

from app.config import settings
from app.models import CallRecord, ConversationTurn, PhoneSettingsIn, TriageResult, UpdateEventIn, utc_now_iso


class AgentStore:
    """SQLite-backed storage for user settings, update events, and call records."""

    def __init__(self, db_path: str | None = None) -> None:
        self.db_path = Path(db_path or settings.database_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS settings (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    user_phone_number TEXT NOT NULL,
                    ntfy_topic TEXT NOT NULL DEFAULT '',
                    avatar_url TEXT NOT NULL DEFAULT '',
                    language TEXT NOT NULL DEFAULT 'en-US',
                    urgency_threshold INTEGER NOT NULL,
                    min_notifications_to_call INTEGER NOT NULL DEFAULT 1,
                    call_window_start TEXT NOT NULL DEFAULT '00:00',
                    call_window_end TEXT NOT NULL DEFAULT '23:59',
                    call_mode TEXT NOT NULL,
                    attention_rules TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS pending_notifications (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL,
                    source TEXT NOT NULL,
                    title TEXT NOT NULL,
                    details TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    title TEXT NOT NULL,
                    details TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    triage_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS calls (
                    call_id TEXT PRIMARY KEY,
                    event_id TEXT NOT NULL,
                    phone_number TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    status TEXT NOT NULL,
                    spoken_briefing TEXT NOT NULL,
                    suggested_actions_json TEXT NOT NULL,
                    transcript_json TEXT NOT NULL,
                    user_decision TEXT,
                    executed_actions_json TEXT NOT NULL DEFAULT '[]',
                    twilio_call_sid TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(settings)").fetchall()}
            if "ntfy_topic" not in cols:
                conn.execute("ALTER TABLE settings ADD COLUMN ntfy_topic TEXT NOT NULL DEFAULT ''")
            if "avatar_url" not in cols:
                conn.execute("ALTER TABLE settings ADD COLUMN avatar_url TEXT NOT NULL DEFAULT ''")
            if "language" not in cols:
                conn.execute("ALTER TABLE settings ADD COLUMN language TEXT NOT NULL DEFAULT 'en-US'")
            if "min_notifications_to_call" not in cols:
                conn.execute("ALTER TABLE settings ADD COLUMN min_notifications_to_call INTEGER NOT NULL DEFAULT 1")
            if "call_window_start" not in cols:
                conn.execute("ALTER TABLE settings ADD COLUMN call_window_start TEXT NOT NULL DEFAULT '00:00'")
            if "call_window_end" not in cols:
                conn.execute("ALTER TABLE settings ADD COLUMN call_window_end TEXT NOT NULL DEFAULT '23:59'")

            call_cols = {r["name"] for r in conn.execute("PRAGMA table_info(calls)").fetchall()}
            if "executed_actions_json" not in call_cols:
                conn.execute("ALTER TABLE calls ADD COLUMN executed_actions_json TEXT NOT NULL DEFAULT '[]'")

            existing = conn.execute("SELECT id FROM settings WHERE id = 1").fetchone()
            if not existing:
                default_rules = (
                    "Call me for production outages, security alerts, urgent VIP/client messages, "
                    "and imminent deadlines. Ignore newsletters, promotional emails, and routine notifications."
                )
                default_topic = settings.ntfy_topic or f"ai-caller-{uuid.uuid4().hex[:10]}"
                conn.execute(
                    """
                    INSERT INTO settings (id, user_phone_number, ntfy_topic, language, urgency_threshold, call_mode, attention_rules, updated_at)
                    VALUES (1, ?, ?, 'en-US', ?, ?, ?, ?)
                    """,
                    (
                        settings.user_phone_number,
                        default_topic,
                        settings.urgency_threshold,
                        settings.call_mode,
                        default_rules,
                        utc_now_iso(),
                    ),
                )

    def get_settings(self) -> PhoneSettingsIn:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM settings WHERE id = 1").fetchone()
            return PhoneSettingsIn(
                user_phone_number=row["user_phone_number"],
                ntfy_topic=row["ntfy_topic"] or "",
                avatar_url=row["avatar_url"] or "",
                language=row["language"] or "en-US",
                urgency_threshold=row["urgency_threshold"],
                min_notifications_to_call=row["min_notifications_to_call"] or 1,
                call_window_start=row["call_window_start"] or "00:00",
                call_window_end=row["call_window_end"] or "23:59",
                call_mode=row["call_mode"],
                attention_rules=row["attention_rules"],
            )

    def update_settings(self, data: PhoneSettingsIn) -> PhoneSettingsIn:
        topic = data.ntfy_topic.strip() or f"ai-caller-{uuid.uuid4().hex[:10]}"
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE settings
                SET user_phone_number = ?, ntfy_topic = ?, avatar_url = ?, language = ?,
                    urgency_threshold = ?, min_notifications_to_call = ?,
                    call_window_start = ?, call_window_end = ?,
                    call_mode = ?, attention_rules = ?, updated_at = ?
                WHERE id = 1
                """,
                (
                    data.user_phone_number.strip(),
                    topic,
                    data.avatar_url.strip(),
                    data.language,
                    data.urgency_threshold,
                    data.min_notifications_to_call,
                    data.call_window_start.strip(),
                    data.call_window_end.strip(),
                    data.call_mode,
                    data.attention_rules.strip(),
                    utc_now_iso(),
                ),
            )
        return self.get_settings()

    def add_pending_notification(self, event_id: str, source: str, title: str, details: str) -> int:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO pending_notifications (event_id, source, title, details, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (event_id, source, title, details, utc_now_iso()),
            )
            row = conn.execute("SELECT COUNT(*) AS cnt FROM pending_notifications").fetchone()
            return int(row["cnt"])

    def pop_all_pending_notifications(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM pending_notifications ORDER BY id ASC").fetchall()
            conn.execute("DELETE FROM pending_notifications")
            return [dict(r) for r in rows]

    def count_pending_notifications(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM pending_notifications").fetchone()
            return int(row["cnt"])

    def save_event(self, event: UpdateEventIn, triage: TriageResult) -> str:
        event_id = str(uuid.uuid4())
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO events (event_id, source, title, details, metadata_json, triage_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    event.source,
                    event.title,
                    event.details,
                    json.dumps(event.metadata),
                    triage.model_dump_json(),
                    utc_now_iso(),
                ),
            )
        return event_id

    def list_events(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM events ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [
                {
                    "event_id": r["event_id"],
                    "source": r["source"],
                    "title": r["title"],
                    "details": r["details"],
                    "metadata": json.loads(r["metadata_json"]),
                    "triage": json.loads(r["triage_json"]),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    def create_call(self, call: CallRecord) -> CallRecord:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO calls (
                    call_id, event_id, phone_number, mode, status, spoken_briefing,
                    suggested_actions_json, transcript_json, user_decision, executed_actions_json,
                    twilio_call_sid, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    call.call_id,
                    call.event_id,
                    call.phone_number,
                    call.mode,
                    call.status,
                    call.spoken_briefing,
                    json.dumps(call.suggested_actions),
                    json.dumps([t.model_dump() for t in call.transcript]),
                    call.user_decision,
                    json.dumps(call.executed_actions),
                    call.twilio_call_sid,
                    call.created_at,
                    call.updated_at,
                ),
            )
        return call

    def get_call(self, call_id: str) -> CallRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM calls WHERE call_id = ?", (call_id,)).fetchone()
            if not row:
                return None
            return self._row_to_call(row)

    def update_call(self, call: CallRecord) -> CallRecord:
        call.updated_at = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE calls
                SET status = ?, transcript_json = ?, user_decision = ?, executed_actions_json = ?, twilio_call_sid = ?, updated_at = ?
                WHERE call_id = ?
                """,
                (
                    call.status,
                    json.dumps([t.model_dump() for t in call.transcript]),
                    call.user_decision,
                    json.dumps(call.executed_actions),
                    call.twilio_call_sid,
                    call.updated_at,
                    call.call_id,
                ),
            )
        return call

    def list_calls(self, limit: int = 30) -> list[CallRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM calls ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [self._row_to_call(r) for r in rows]

    @staticmethod
    def _row_to_call(row: sqlite3.Row) -> CallRecord:
        transcript = [ConversationTurn(**item) for item in json.loads(row["transcript_json"])]
        return CallRecord(
            call_id=row["call_id"],
            event_id=row["event_id"],
            phone_number=row["phone_number"],
            mode=row["mode"],
            status=row["status"],
            spoken_briefing=row["spoken_briefing"],
            suggested_actions=json.loads(row["suggested_actions_json"]),
            transcript=transcript,
            user_decision=row["user_decision"],
            executed_actions=json.loads(row["executed_actions_json"] or "[]"),
            twilio_call_sid=row["twilio_call_sid"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
