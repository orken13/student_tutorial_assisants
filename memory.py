"""
memory.py
─────────
İki katmanlı memory sistemi:

1. ShortTermMemory  → Anlık konuşma (o anki session)
2. LongTermMemory   → Öğrenci profili (zayıf konular, geçmiş sorular, ilerleme)

Production'da Long-term → Redis / SQLite / Postgres
Şimdilik SQLite ile (portable, sıfır bağımlılık)
"""

import json
import sqlite3
import time
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict
from pathlib import Path


# ══════════════════════════════════════════════════════════════
# Veri modelleri
# ══════════════════════════════════════════════════════════════

@dataclass
class Message:
    role: str          # "teacher", "student", "system"
    content: str
    timestamp: float = field(default_factory=time.time)
    metadata: dict = field(default_factory=dict)


@dataclass
class WeakTopic:
    topic: str
    sub_topic: str
    error_count: int = 1
    last_seen: float = field(default_factory=time.time)
    notes: str = ""


@dataclass
class StudentProfile:
    student_id: str
    name: str = "Öğrenci"
    weak_topics: List[WeakTopic] = field(default_factory=list)
    completed_topics: List[str] = field(default_factory=list)
    total_questions: int = 0
    total_sessions: int = 0
    created_at: float = field(default_factory=time.time)


# ══════════════════════════════════════════════════════════════
# Short-term Memory (anlık session)
# ══════════════════════════════════════════════════════════════

class ShortTermMemory:
    """
    Anlık konuşmayı tutar.
    LLM'e geçmiş context vermek için kullanılır.

    Neden önemli?
    → Öğrenci "bunu biraz önce anlattın" diyebilir
    → Sistem interrupt öncesi ne konuşulduğunu bilmeli
    """

    def __init__(self, max_messages: int = 20):
        self.max_messages = max_messages
        self._messages: List[Message] = []
        self.session_id: str = f"session_{int(time.time())}"

    def add(self, role: str, content: str, metadata: dict = None):
        msg = Message(role=role, content=content, metadata=metadata or {})
        self._messages.append(msg)
        # Sliding window: çok uzarsa eskiyi sil
        if len(self._messages) > self.max_messages:
            # İlk 2 mesajı koru (başlangıç bağlamı), sonrasını kırp
            self._messages = self._messages[:2] + self._messages[-(self.max_messages - 2):]

    def get_recent(self, n: int = 6) -> List[Message]:
        """Son n mesajı döndür."""
        return self._messages[-n:]

    def to_llm_format(self, n: int = 6) -> List[dict]:
        """
        LLM API'ye gönderilecek format.
        teacher → assistant, student → user dönüşümü.
        """
        mapping = {"teacher": "assistant", "student": "user", "system": "system"}
        messages = []
        for msg in self.get_recent(n):
            role = mapping.get(msg.role, "user")
            messages.append({"role": role, "content": msg.content})
        return messages

    def get_conversation_summary(self) -> str:
        """Öğrencinin ne sorduğunu özetler (LLM'e context vermek için)."""
        recent = self.get_recent(10)
        student_questions = [m.content for m in recent if m.role == "student"]
        if not student_questions:
            return "Öğrenci henüz soru sormadı."
        q_list = "\n".join(f"- {q}" for q in student_questions[-3:])
        return f"Öğrencinin son soruları:\n{q_list}"

    def clear(self):
        self._messages = []


# ══════════════════════════════════════════════════════════════
# Long-term Memory (SQLite)
# ══════════════════════════════════════════════════════════════

class LongTermMemory:
    """
    Öğrenci geçmişini kalıcı olarak saklar.

    Tablolar:
        students       → profil bilgisi
        weak_topics    → hangi konularda zorlandı
        question_log   → tüm sorular + cevaplar
        session_log    → session istatistikleri
    """

    def __init__(self, db_path: str = "tutor_memory.db"):
        self.db_path = db_path
        self._init_db()

    def _conn(self):
        return sqlite3.connect(self.db_path)

    def _init_db(self):
        with self._conn() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS students (
                    student_id   TEXT PRIMARY KEY,
                    name         TEXT,
                    profile_json TEXT,
                    created_at   REAL,
                    updated_at   REAL
                );

                CREATE TABLE IF NOT EXISTS weak_topics (
                    id           INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id   TEXT,
                    topic        TEXT,
                    sub_topic    TEXT,
                    error_count  INTEGER DEFAULT 1,
                    last_seen    REAL,
                    notes        TEXT,
                    UNIQUE(student_id, topic, sub_topic)
                );

                CREATE TABLE IF NOT EXISTS question_log (
                    id           INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id   TEXT,
                    session_id   TEXT,
                    topic        TEXT,
                    question     TEXT,
                    answer       TEXT,
                    asked_at     REAL,
                    state_at     TEXT
                );

                CREATE TABLE IF NOT EXISTS session_log (
                    id           INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id   TEXT,
                    session_id   TEXT,
                    topic        TEXT,
                    started_at   REAL,
                    ended_at     REAL,
                    interrupts   INTEGER DEFAULT 0,
                    completed    INTEGER DEFAULT 0
                );
            """)

    # ──────────────────────────────────────────────────────────
    # Öğrenci profili
    # ──────────────────────────────────────────────────────────

    def get_or_create_student(self, student_id: str, name: str = "Öğrenci") -> StudentProfile:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT profile_json FROM students WHERE student_id = ?", (student_id,)
            ).fetchone()

            if row:
                data = json.loads(row[0])
                profile = StudentProfile(**{
                    k: v for k, v in data.items()
                    if k in StudentProfile.__dataclass_fields__
                })
                return profile
            else:
                profile = StudentProfile(student_id=student_id, name=name)
                self._save_student(profile, conn)
                return profile

    def _save_student(self, profile: StudentProfile, conn=None):
        data = asdict(profile)
        close = conn is None
        if conn is None:
            conn = self._conn()
        conn.execute(
            """INSERT OR REPLACE INTO students (student_id, name, profile_json, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?)""",
            (profile.student_id, profile.name, json.dumps(data),
             profile.created_at, time.time())
        )
        if close:
            conn.commit()
            conn.close()

    # ──────────────────────────────────────────────────────────
    # Zayıf konular
    # ──────────────────────────────────────────────────────────

    def record_weak_topic(self, student_id: str, topic: str, sub_topic: str, notes: str = ""):
        """Öğrenci bir konuda takıldı → zayıf konu listesine ekle/güncelle."""
        with self._conn() as conn:
            existing = conn.execute(
                "SELECT id, error_count FROM weak_topics WHERE student_id=? AND topic=? AND sub_topic=?",
                (student_id, topic, sub_topic)
            ).fetchone()

            if existing:
                conn.execute(
                    "UPDATE weak_topics SET error_count=error_count+1, last_seen=?, notes=? WHERE id=?",
                    (time.time(), notes, existing[0])
                )
            else:
                conn.execute(
                    "INSERT INTO weak_topics (student_id, topic, sub_topic, error_count, last_seen, notes) VALUES (?,?,?,1,?,?)",
                    (student_id, topic, sub_topic, time.time(), notes)
                )

    def get_weak_topics(self, student_id: str, limit: int = 5) -> List[dict]:
        """En çok hata yapılan konular (sıralı)."""
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT topic, sub_topic, error_count, notes
                   FROM weak_topics WHERE student_id=?
                   ORDER BY error_count DESC LIMIT ?""",
                (student_id, limit)
            ).fetchall()
        return [{"topic": r[0], "sub_topic": r[1], "count": r[2], "notes": r[3]} for r in rows]

    def get_weak_topics_summary(self, student_id: str) -> str:
        """LLM'e verilecek özet metin."""
        topics = self.get_weak_topics(student_id)
        if not topics:
            return "Bu öğrencinin önceden bilinen zayıf konusu yok."
        lines = [f"- {t['topic']} / {t['sub_topic']} ({t['count']} kez)" for t in topics]
        return "Öğrencinin zayıf olduğu konular:\n" + "\n".join(lines)

    # ──────────────────────────────────────────────────────────
    # Soru log'u
    # ──────────────────────────────────────────────────────────

    def log_question(self, student_id: str, session_id: str, topic: str,
                     question: str, answer: str, state_at: str = "qa"):
        with self._conn() as conn:
            conn.execute(
                """INSERT INTO question_log (student_id, session_id, topic, question, answer, asked_at, state_at)
                   VALUES (?,?,?,?,?,?,?)""",
                (student_id, session_id, topic, question, answer, time.time(), state_at)
            )

    def get_similar_questions(self, student_id: str, topic: str, limit: int = 3) -> List[dict]:
        """Aynı konuda daha önce ne sorulmuştu? (cache gibi)"""
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT question, answer FROM question_log
                   WHERE student_id=? AND topic=?
                   ORDER BY asked_at DESC LIMIT ?""",
                (student_id, topic, limit)
            ).fetchall()
        return [{"question": r[0], "answer": r[1]} for r in rows]

    # ──────────────────────────────────────────────────────────
    # Session log
    # ──────────────────────────────────────────────────────────

    def start_session(self, student_id: str, session_id: str, topic: str):
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO session_log (student_id, session_id, topic, started_at) VALUES (?,?,?,?)",
                (student_id, session_id, topic, time.time())
            )

    def end_session(self, session_id: str, interrupts: int, completed: bool):
        with self._conn() as conn:
            conn.execute(
                "UPDATE session_log SET ended_at=?, interrupts=?, completed=? WHERE session_id=?",
                (time.time(), interrupts, int(completed), session_id)
            )
