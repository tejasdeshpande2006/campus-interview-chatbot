"""Campus Interview Practice (Pro Interview Edition) — 1-to-1 Video, Voice, Grading, Coaching & Readiness."""
import difflib
import hashlib
import json
import os
import re
import sqlite3
import tempfile
import time
import uuid
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from dotenv import dotenv_values, load_dotenv
from groq import Groq
from PyPDF2 import PdfReader
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

try:
    from gtts import gTTS
    GTTS_AVAILABLE = True
except ImportError:
    GTTS_AVAILABLE = False

load_dotenv(Path(__file__).with_name(".env"))

MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
WHISPER_MODEL = os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo")

BASE_DIR = Path(__file__).parent
HISTORY_PATH = BASE_DIR / "history.json"
SQLITE_DB_PATH = BASE_DIR / "interview_sessions.db"
RECORDINGS_DIR = BASE_DIR / "local_recordings"
RECORDINGS_DIR.mkdir(exist_ok=True)

ROLES = [
    "Data Analyst",
    "Data Engineer",
    "ML Engineer",
    "Software Developer",
    "Database Administrator",
]
TOPICS = [
    "SQL & DBMS",
    "Python & Data Pipelines",
    "Machine Learning",
    "System Design & ETL Architecture",
    "CS Fundamentals: OS/CN/DSA",
    "HR / Behavioral",
]
PRACTICE_TYPES = [
    "Interview questions",
    "Coding practice",
    "Aptitude practice",
    "Company round simulator",
    "Case-study debrief",
    "Whiteboard design",
]
APTITUDE_TOPICS = [
    "Quantitative aptitude",
    "Logical reasoning",
    "Verbal ability",
    "Data interpretation",
]
DIFFICULTIES = ["Very Easy", "Easy", "Intermediate", "Challenging"]
PRACTICE_GOALS = [
    "Build confidence",
    "Improve accuracy",
    "Explain reasoning clearly",
]
PRACTICE_GOAL_GUIDANCE = {
    "Build confidence": "Use a supportive tone, keep each step manageable, and reinforce progress without giving away answers.",
    "Improve accuracy": "Emphasize correctness and careful checking; point out assumptions or missed details clearly.",
    "Explain reasoning clearly": "Encourage a clear step-by-step explanation and give feedback on how well the reasoning is communicated.",
}

ROUND_SIMULATORS = {
    "None (Custom)": [],
    "Data Engineer Loop (SQL -> ETL -> Project -> HR)": [
        ("SQL & DBMS", 6, "Strict SQL grain, joins, and EXPLAIN plan"),
        ("System Design & ETL Architecture", 8, "Idempotency, partitioning, late data"),
        ("Python & Data Pipelines", 6, "Resume ETL build deep-dive & claim audit"),
        ("HR / Behavioral", 5, "STAR + quantified impact"),
    ],
    "Data Analyst Loop (SQL -> Pandas -> Metrics -> HR)": [
        ("SQL & DBMS", 6, "Aggregations, CTEs, window functions"),
        ("Python & Data Pipelines", 7, "Pandas transformations & null/edge checks"),
        ("Machine Learning", 5, "Metric selection, leakage & drift"),
        ("HR / Behavioral", 5, "Ownership & stakeholder trade-offs"),
    ],
    "ML Engineer Loop (ML -> Pipelines -> Systems -> HR)": [
        ("Machine Learning", 7, "Leakage, imbalance metrics, regularization"),
        ("Python & Data Pipelines", 6, "Feature store & reproducible transforms"),
        ("System Design & ETL Architecture", 7, "Serving latency, drift & rollback"),
        ("HR / Behavioral", 5, "STAR + quantified impact"),
    ],
}

ROLE_RUBRICS = {
    "Data Engineer": "Idempotency, partitioning/clustering, schema evolution, late data, incremental loads, orchestration recovery.",
    "ML Engineer": "Leakage prevention, data/concept drift, imbalance metrics, feature store parity, inference latency/monitoring.",
    "Data Analyst": "Metric definitions, cohort/segmentation logic, bias checks, SQL/Pandas clarity, business impact.",
    "Database Administrator": "EXPLAIN plans, composite index trade-offs, isolation levels, locking/deadlocks, replication lag.",
    "Software Developer": "Correctness, time/space complexity, API contracts, error handling, modularity.",
    "Aptitude practice": "Correct answers supported by clear, logical reasoning.",
}

DIFFICULTY_GUIDANCE = {
    "Very Easy": "Extremely easy beginner level. Use familiar words, small numbers, one basic idea, and a short prompt. Avoid trick questions, multi-step reasoning, and edge cases. Give a gentle hint when useful and explain every step after the answer.",
    "Easy": "Beginner-friendly practice using one or two steps, clear wording, and a helpful explanation.",
    "Intermediate": "Practical application, edge cases, and explicit trade-offs.",
    "Challenging": "Placement-grade multi-step reasoning, failure modes, and scale trade-offs.",
}

ROLE_PITFALLS = {
    "Data Engineer": [
        "Fan-out joins multiplying revenue/row counts",
        "Silent NULL comparisons in WHERE/NOT IN clauses",
        "SCD Type 1 vs Type 2 overwrite bugs & late-arriving partitions",
    ],
    "Data Analyst": [
        "Survivorship & cohort-window bias in retention queries",
        "Denominator shifts after filtering NULL dimensions",
        "Confusing correlation spikes with causal impact",
    ],
    "ML Engineer": [
        "Train/test leakage via target encoding or fit-before-split scalers",
        "Accuracy paradox on imbalanced fraud/anomaly datasets",
        "Training-serving skew in feature transformations",
    ],
    "Database Administrator": [
        "Non-sargable predicates blocking composite B-tree indexes",
        "Lock escalation & gap-lock deadlocks under concurrent writes",
        "Replica lag causing read-after-write stale reads",
    ],
    "Software Developer": [
        "Off-by-one boundary bugs & empty-input crashes",
        "Unbounded retries without backoff or idempotency keys",
        "N+1 query loops hidden behind ORM calls",
    ],
}

TOPIC_SUBTOPICS = {
    "SQL & DBMS": ["Any SQL/DBMS topic", "Joins/CTEs/Window Functions", "Normalization & Indexing", "Transactions & Query Optimization"],
    "Python & Data Pipelines": ["Any Python/pipeline topic", "ETL & Data Cleaning", "Python APIs & Data Structures", "Pandas & Data Transformation"],
    "Machine Learning": ["Any machine learning topic", "Model Evaluation & Overfitting", "Feature Engineering", "Bias, Variance & Regularization"],
    "System Design & ETL Architecture": ["Batch vs Streaming", "Data Warehouse Modeling", "CDC & Schema Evolution", "Orchestration & Observability"],
}

CODING_DOMAINS = [
    "DSA & Algorithms",
    "Data Analytics",
    "Machine Learning",
    "Deep Learning",
    "Data Engineering & Pipelines",
    "SQL & Databases",
]
LANGUAGES_BY_DOMAIN = {
    "DSA & Algorithms": ["Python", "C", "C++", "Java", "JavaScript"],
    "Data Analytics": ["Python", "SQL"],
    "Machine Learning": ["Python"],
    "Deep Learning": ["Python"],
    "Data Engineering & Pipelines": ["Python", "Java", "SQL"],
    "SQL & Databases": ["SQL"],
}

FILLER_WORDS = {"um", "uh", "like", "basically", "actually", "literally", "sorta", "kinda", "you know", "right"}
OWNERSHIP_VERBS = ("built", "designed", "implemented", "optimized", "debugged", "automated", "reduced", "migrated", "shipped", "led")
SCOPE_KEYWORDS = ("grain", "time zone", "timezone", "freshness", "sla", "volume", "scale", "null", "duplicate", "latency", "retention", "currency", "partition")


def init_sqlite_db():
    conn = sqlite3.connect(SQLITE_DB_PATH)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                config_json TEXT NOT NULL,
                messages_json TEXT NOT NULL,
                evaluation_json TEXT,
                questions_asked INTEGER DEFAULT 0,
                follow_up_used INTEGER DEFAULT 0,
                elapsed_json TEXT DEFAULT '{}',
                metrics_json TEXT DEFAULT '[]',
                sandbox_logs_json TEXT DEFAULT '[]',
                recording_paths_json TEXT DEFAULT '[]'
            )
            """
        )
        session_columns = {
            row[1] for row in conn.execute("PRAGMA table_info(sessions)").fetchall()
        }
        if "sandbox_logs_json" not in session_columns:
            conn.execute("ALTER TABLE sessions ADD COLUMN sandbox_logs_json TEXT DEFAULT '[]'")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS mistake_queue (
                id TEXT PRIMARY KEY,
                role TEXT NOT NULL,
                topic TEXT NOT NULL,
                concept TEXT NOT NULL,
                prompt_hint TEXT NOT NULL,
                ease_interval_days INTEGER DEFAULT 1,
                due_at TEXT NOT NULL,
                misses INTEGER DEFAULT 1,
                last_seen TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS replay_bookmarks (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                question_number INTEGER NOT NULL,
                note TEXT NOT NULL,
                audio_path TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS asked_questions (
                question_hash TEXT PRIMARY KEY,
                role TEXT NOT NULL,
                topic TEXT NOT NULL,
                question_preview TEXT NOT NULL,
                asked_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS golden_snippets (
                id TEXT PRIMARY KEY,
                role TEXT NOT NULL,
                topic TEXT NOT NULL,
                tag TEXT NOT NULL,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


def _serialize_messages_for_db(messages):
    return json.dumps([{k: v for k, v in m.items() if k != "audio_bytes"} for m in messages])


def persist_session_checkpoint(status="in_progress"):
    session_id = st.session_state.get("history_session_id")
    if not session_id:
        return
    init_sqlite_db()
    conn = sqlite3.connect(SQLITE_DB_PATH)
    try:
        cfg_copy = {k: v for k, v in st.session_state.get("interview_config", {}).items() if k != "resume_text"}
        conn.execute(
            """
            INSERT INTO sessions (
                session_id, status, updated_at, config_json, messages_json,
                evaluation_json, questions_asked, follow_up_used, elapsed_json,
                metrics_json, sandbox_logs_json, recording_paths_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                status=excluded.status,
                updated_at=excluded.updated_at,
                config_json=excluded.config_json,
                messages_json=excluded.messages_json,
                evaluation_json=excluded.evaluation_json,
                questions_asked=excluded.questions_asked,
                follow_up_used=excluded.follow_up_used,
                elapsed_json=excluded.elapsed_json,
                metrics_json=excluded.metrics_json,
                sandbox_logs_json=excluded.sandbox_logs_json,
                recording_paths_json=excluded.recording_paths_json
            """,
            (
                session_id,
                status,
                datetime.now(timezone.utc).isoformat(),
                json.dumps(cfg_copy),
                _serialize_messages_for_db(st.session_state.get("messages", [])),
                json.dumps(st.session_state.get("evaluation")) if st.session_state.get("evaluation") else None,
                int(st.session_state.get("questions_asked", 0)),
                1 if st.session_state.get("follow_up_used") else 0,
                json.dumps(st.session_state.get("elapsed_seconds_by_question", {})),
                json.dumps(st.session_state.get("delivery_metrics", [])),
                json.dumps(st.session_state.get("sandbox_logs", [])),
                json.dumps(st.session_state.get("recording_paths", [])),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def load_latest_recoverable_session():
    init_sqlite_db()
    conn = sqlite3.connect(SQLITE_DB_PATH)
    try:
        row = conn.execute(
            """
            SELECT session_id, status, updated_at, config_json, messages_json,
                   evaluation_json, questions_asked, follow_up_used, elapsed_json,
                   metrics_json, sandbox_logs_json, recording_paths_json
            FROM sessions WHERE status = 'in_progress' ORDER BY updated_at DESC LIMIT 1
            """
        ).fetchone()
        if not row:
            return None
        delivery_metrics = json.loads(row[9] or "[]")
        return {
            "session_id": row[0],
            "status": row[1],
            "updated_at": row[2],
            "config": json.loads(row[3] or "{}"),
            "messages": json.loads(row[4] or "[]"),
            "evaluation": json.loads(row[5]) if row[5] else None,
            "questions_asked": row[6] or 1,
            "follow_up_used": bool(row[7]),
            "elapsed_seconds_by_question": json.loads(row[8] or "{}"),
            "delivery_metrics": delivery_metrics if isinstance(delivery_metrics, list) else [],
            "sandbox_logs": json.loads(row[10] or "[]"),
            "recording_paths": json.loads(row[11] or "[]"),
        }
    finally:
        conn.close()


def load_session_from_sqlite(session_id):
    if not session_id:
        return None
    init_sqlite_db()
    conn = sqlite3.connect(SQLITE_DB_PATH)
    try:
        row = conn.execute(
            """
            SELECT session_id, status, updated_at, config_json, messages_json,
                   evaluation_json, questions_asked, follow_up_used, elapsed_json,
                   metrics_json, sandbox_logs_json, recording_paths_json
            FROM sessions WHERE session_id = ?
            """,
            (session_id,),
        ).fetchone()
        if not row:
            return None
        return {
            "session_id": row[0],
            "status": row[1],
            "updated_at": row[2],
            "config": json.loads(row[3] or "{}"),
            "messages": json.loads(row[4] or "[]"),
            "evaluation": json.loads(row[5]) if row[5] else None,
            "sandbox_logs": json.loads(row[10] or "[]"),
            "recording_paths": json.loads(row[11] or "[]"),
        }
    finally:
        conn.close()


def record_asked_question(role, topic, text):
    norm = re.sub(r"\W+", " ", (text or "").lower()).strip()
    if not norm:
        return
    qhash = hashlib.sha256(f"{role}|{topic}|{norm}".encode("utf-8")).hexdigest()[:24]
    init_sqlite_db()
    conn = sqlite3.connect(SQLITE_DB_PATH)
    try:
        conn.execute(
            "INSERT OR IGNORE INTO asked_questions (question_hash, role, topic, question_preview, asked_at) VALUES (?, ?, ?, ?, ?)",
            (qhash, role, topic, text[:180], datetime.now(timezone.utc).isoformat()),
        )
        conn.commit()
    finally:
        conn.close()


def get_recent_asked_questions(role, topic, limit=12):
    init_sqlite_db()
    conn = sqlite3.connect(SQLITE_DB_PATH)
    try:
        rows = conn.execute(
            "SELECT question_preview FROM asked_questions WHERE role=? AND topic=? ORDER BY asked_at DESC LIMIT ?",
            (role, topic, limit),
        ).fetchall()
        return [r[0] for r in rows]
    finally:
        conn.close()


def save_golden_snippet(role, topic, tag, title, content):
    init_sqlite_db()
    conn = sqlite3.connect(SQLITE_DB_PATH)
    try:
        conn.execute(
            "INSERT INTO golden_snippets (id, role, topic, tag, title, content, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (str(uuid.uuid4()), role, topic, tag.strip() or "general", title.strip()[:120] or "Snippet", content.strip(), datetime.now(timezone.utc).isoformat()),
        )
        conn.commit()
    finally:
        conn.close()


def list_golden_snippets(role=None, limit=25):
    init_sqlite_db()
    conn = sqlite3.connect(SQLITE_DB_PATH)
    try:
        if role:
            rows = conn.execute(
                "SELECT id, role, topic, tag, title, content, created_at FROM golden_snippets WHERE role=? ORDER BY created_at DESC LIMIT ?",
                (role, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, role, topic, tag, title, content, created_at FROM golden_snippets ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [{"id": r[0], "role": r[1], "topic": r[2], "tag": r[3], "title": r[4], "content": r[5], "created_at": r[6]} for r in rows]
    finally:
        conn.close()


def enqueue_mistake(role, topic, concept, prompt_hint):
    init_sqlite_db()
    now = datetime.now(timezone.utc)
    due = datetime.fromtimestamp(now.timestamp() + 86400, tz=timezone.utc).isoformat()
    conn = sqlite3.connect(SQLITE_DB_PATH)
    try:
        existing = conn.execute(
            "SELECT id, misses, ease_interval_days FROM mistake_queue WHERE role=? AND topic=? AND concept=?",
            (role, topic, concept),
        ).fetchone()
        if existing:
            mid, misses, interval = existing
            new_interval = min(14, max(1, int(interval) * 2))
            due = datetime.fromtimestamp(now.timestamp() + new_interval * 86400, tz=timezone.utc).isoformat()
            conn.execute(
                "UPDATE mistake_queue SET misses=?, ease_interval_days=?, due_at=?, last_seen=? WHERE id=?",
                (misses + 1, new_interval, due, now.isoformat(), mid),
            )
        else:
            conn.execute(
                "INSERT INTO mistake_queue (id, role, topic, concept, prompt_hint, ease_interval_days, due_at, misses, last_seen) VALUES (?, ?, ?, ?, ?, 1, ?, 1, ?)",
                (str(uuid.uuid4()), role, topic, concept[:120], prompt_hint[:240], due, now.isoformat()),
            )
        conn.commit()
    finally:
        conn.close()


def get_due_mistakes(role=None, limit=3):
    init_sqlite_db()
    conn = sqlite3.connect(SQLITE_DB_PATH)
    try:
        if role:
            rows = conn.execute(
                "SELECT id, role, topic, concept, prompt_hint, misses, due_at FROM mistake_queue WHERE role=? ORDER BY misses DESC, due_at ASC LIMIT ?",
                (role, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, role, topic, concept, prompt_hint, misses, due_at FROM mistake_queue ORDER BY misses DESC, due_at ASC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {"id": r[0], "role": r[1], "topic": r[2], "concept": r[3], "prompt_hint": r[4], "misses": r[5], "due_at": r[6]}
            for r in rows
        ]
    finally:
        conn.close()


def add_replay_bookmark(session_id, question_number, note, audio_path=None):
    init_sqlite_db()
    conn = sqlite3.connect(SQLITE_DB_PATH)
    try:
        conn.execute(
            "INSERT INTO replay_bookmarks (id, session_id, question_number, note, audio_path, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (str(uuid.uuid4()), session_id or "local", int(question_number), note, audio_path, datetime.now(timezone.utc).isoformat()),
        )
        conn.commit()
    finally:
        conn.close()


def purge_local_recordings():
    deleted = 0
    if RECORDINGS_DIR.exists():
        for p in RECORDINGS_DIR.iterdir():
            if p.is_file() and p.suffix.lower() in (".wav", ".webm", ".mp3", ".m4a"):
                try:
                    p.unlink()
                    deleted += 1
                except OSError:
                    pass
    st.session_state.recording_paths = []
    return deleted


def load_history():
    if not HISTORY_PATH.exists():
        return []
    data = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    return data if isinstance(data, list) else []


def save_history_entry(entry):
    history = load_history()
    sid = entry.get("session_id")
    for i, item in enumerate(history):
        if isinstance(item, dict) and item.get("session_id") == sid:
            history[i] = entry
            break
    else:
        history.append(entry)
    tmp = HISTORY_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(history, indent=2), encoding="utf-8")
    tmp.replace(HISTORY_PATH)


def parse_resume_sections(text):
    if not text or not text.strip():
        return {}
    sections = {"summary": []}
    current = "summary"
    patterns = {
        "projects": re.compile(r"^(projects?|academic projects?|key projects?)\b", re.I),
        "internships": re.compile(r"^(internships?|experience|work experience)\b", re.I),
        "certifications": re.compile(r"^(certifications?|certificates?|courses?|achievements?)\b", re.I),
        "skills": re.compile(r"^(skills?|technical skills?|tech stack)\b", re.I),
    }
    for ln in [x.strip() for x in text.splitlines() if x.strip()]:
        matched = next((k for k, pat in patterns.items() if len(ln) <= 45 and pat.match(ln)), None)
        if matched:
            current = matched
            sections.setdefault(current, [])
        else:
            sections.setdefault(current, []).append(ln)
    return {k: "\n".join(v[:25]) for k, v in sections.items() if v}


def compute_jd_gaps(resume_text, jd_text):
    if not jd_text or not jd_text.strip():
        return {"matched": [], "missing": [], "coverage": 0}
    stop = {"with", "from", "that", "this", "have", "will", "your", "team", "work", "role", "data", "years", "experience", "strong", "using", "able", "good"}
    jd_tokens = sorted({w.lower() for w in re.findall(r"[A-Za-z][A-Za-z0-9+#.-]{2,}", jd_text) if w.lower() not in stop})[:40]
    res_low = (resume_text or "").lower()
    matched = [t for t in jd_tokens if t in res_low]
    missing = [t for t in jd_tokens if t not in res_low]
    cov = round((len(matched) / max(len(jd_tokens), 1)) * 100, 1)
    return {"matched": matched[:12], "missing": missing[:12], "coverage": cov}


def score_clarifying_questions(text):
    low = (text or "").lower()
    hits = [kw for kw in SCOPE_KEYWORDS if kw in low]
    has_q = "?" in (text or "")
    pts = min(10, len(hits) * 2 + (2 if has_q else 0))
    return {"score": pts, "hits": hits[:6], "asked_question": has_q}


def audit_star_impact(answer_text):
    low = (answer_text or "").lower()
    has_metric = bool(re.search(r"\b\d+(\.\d+)?\s*(%|x|ms|s|sec|min|hrs|k|m|rows|gb|tb)\b", low))
    has_ownership = any(v in low for v in OWNERSHIP_VERBS)
    has_tradeoff = any(w in low for w in ("trade-off", "tradeoff", "latency", "cost", "accuracy", "risk", "because"))
    return {
        "metric": has_metric,
        "ownership_verb": has_ownership,
        "tradeoff_or_reason": has_tradeoff,
        "score": int(has_metric) + int(has_ownership) + int(has_tradeoff),
    }


def compute_answer_metrics(text, elapsed_seconds):
    words = re.findall(r"[A-Za-z0-9\']+", text or "")
    wc = len(words)
    low = (text or "").lower()
    fillers = {}
    for fw in FILLER_WORDS:
        cnt = low.count(fw) if " " in fw else sum(1 for w in words if w.lower() == fw)
        if cnt:
            fillers[fw] = cnt
    total_fillers = sum(fillers.values())
    wpm = round(wc / max((elapsed_seconds or 0) / 60.0, 1e-6), 1) if elapsed_seconds and elapsed_seconds > 0 else 0.0
    return {
        "word_count": wc,
        "elapsed_seconds": int(elapsed_seconds or 0),
        "wpm": wpm,
        "filler_total": total_fillers,
        "fillers": fillers,
        "star_audit": audit_star_impact(text),
        "scope_audit": score_clarifying_questions(text),
    }


def compute_role_readiness(history):
    tracks = ["Data Engineer", "Data Analyst", "ML Engineer"]
    out = {}
    for track in tracks:
        rows = [h for h in history if isinstance(h, dict) and h.get("role") == track and h.get("overall_score") is not None]
        if not rows:
            out[track] = {"score": 0.0, "rounds": 0, "blockers": ["No completed rounds yet"], "est_hours": 12}
            continue
        avg_overall = sum(float(r.get("overall_score", 0)) for r in rows) / len(rows)
        avg_rubric = sum(float(r.get("role_rubric_score", r.get("overall_score", 0))) for r in rows) / len(rows)
        readiness = round(((avg_overall * 0.5 + avg_rubric * 0.5) / 10.0) * 100, 1)
        blockers = []
        for r in rows[-2:]:
            for item in r.get("areas_to_improve", []):
                if item not in blockers:
                    blockers.append(item)
        if not blockers:
            blockers = ["Edge-case testing & scale trade-offs"]
        est_hours = max(2, round((100 - readiness) / 8))
        out[track] = {"score": readiness, "rounds": len(rows), "blockers": blockers[:2], "est_hours": est_hours}
    return out


def run_sql_sample(setup_sql, candidate_sql, explain=False):
    if len(setup_sql) > 12000:
        raise ValueError("Sample SQL setup is too large.")
    if not re.match(r"(?is)^\s*(?:(?:--[^\n]*(?:\n|$))|(?:/\*.*?\*/\s*))*\s*(SELECT|WITH)\b", candidate_sql):
        raise ValueError("Only a single read-only SELECT/WITH query is allowed.")
    conn = sqlite3.connect(":memory:")
    try:
        deadline = time.monotonic() + 2
        conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
        conn.executescript(setup_sql)
        sql = f"EXPLAIN QUERY PLAN {candidate_sql}" if explain else candidate_sql
        cur = conn.execute(sql)
        cols = [c[0] for c in cur.description or []]
        rows = cur.fetchmany(501)
        return {"columns": cols, "rows": rows[:500], "truncated": len(rows) > 500}
    finally:
        conn.close()


def run_sql_assertions(setup_sql, candidate_sql, challenge):
    res = run_sql_sample(setup_sql, candidate_sql, explain=False)
    df = pd.DataFrame(res["rows"], columns=res["columns"])
    checks = [
        ("Non-empty result", len(df) > 0, f"rows={len(df)}"),
        ("No unexpected NULLs", (int(df.isna().sum().sum()) if not df.empty else 0) == 0, f"null_cells={(int(df.isna().sum().sum()) if not df.empty else 0)}"),
    ]
    key_cols = [c for c in df.columns if c.lower().endswith("_id") or c.lower() == "id"]
    if key_cols:
        dup_cnt = int(df.duplicated(subset=key_cols).sum())
        checks.append((f"Grain uniqueness ({','.join(key_cols)})", dup_cnt == 0, f"dups={dup_cnt}"))
    tests = challenge.get("tests") or []
    if tests:
        m = re.search(r"(\d+)\s*rows?", str(tests[-1][1]), re.I)
        if m:
            exp_n = int(m.group(1))
            checks.append(("Row count assertion", len(df) == exp_n, f"got={len(df)}, expected={exp_n}"))
    return [{"check": name, "passed": ok, "detail": detail} for name, ok, detail in checks]


def run_python_sandbox(code_str):
    for bad in ("import os", "import sys", "subprocess", "open(", "eval(", "exec(", "__import__", "shutil", "socket"):
        if bad in code_str.lower():
            raise ValueError(f"Disallowed construct in sandbox: {bad}")
    df = pd.DataFrame(
        {
            "order_id": [1, 2, 3, 4, 5],
            "region": ["West", "East", "West", "South", "East"],
            "revenue": [120.0, 250.0, 180.0, 90.0, 310.0],
            "late_days": [0, 2, 0, 5, 1],
        }
    )
    ns = {"pd": pd, "df": df}
    t0 = time.monotonic()
    exec(code_str, ns)
    elapsed_ms = round((time.monotonic() - t0) * 1000, 1)
    result = ns.get("result")
    assertions = []
    if isinstance(result, pd.DataFrame):
        assertions = [
            ("DataFrame non-empty", len(result) > 0, f"rows={len(result)}"),
            ("No NaN values", int(result.isna().sum().sum()) == 0, f"nans={int(result.isna().sum().sum())}"),
            ("No duplicate rows", int(result.duplicated().sum()) == 0, f"dups={int(result.duplicated().sum())}"),
        ]
        preview = result.to_dict(orient="records")[:25]
    else:
        preview = result
    return {"elapsed_ms": elapsed_ms, "result": preview, "assertions": assertions}


def get_api_key():
    env_file = Path(__file__).with_name(".env")
    fv = dotenv_values(env_file)
    key = os.getenv("GROQ_API_KEY", "").strip() or str(fv.get("GROQ_API_KEY") or "").strip()
    if key:
        return key
    try:
        return str(st.secrets["GROQ_API_KEY"]).strip()
    except Exception:
        return ""


def parse_json_response(response_text):
    text = (response_text or "").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text[:-3].strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        s, e = text.find("{"), text.rfind("}")
        if s >= 0 and e > s:
            return json.loads(text[s : e + 1])
        raise


def as_text_list(value):
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, list):
        return [item.strip() for item in value if isinstance(item, str) and item.strip()]
    return []


def transcribe_audio_groq(api_key, audio_bytes, filename="answer.wav"):
    client = Groq(api_key=api_key)
    suffix = Path(filename).suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name
    try:
        with open(tmp_path, "rb") as f:
            tr = client.audio.transcriptions.create(
                file=(filename, f.read()),
                model=WHISPER_MODEL,
                response_format="text",
                language="en",
                temperature=0.0,
            )
        return tr.strip() if isinstance(tr, str) else str(getattr(tr, "text", "")).strip()
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


def synthesize_speech(text, cache_key=None, slow=False):
    if not GTTS_AVAILABLE or not text:
        return None
    full_key = f"{cache_key}_{'slow' if slow else 'fast'}" if cache_key else None
    if full_key and full_key in st.session_state.tts_audio_cache:
        return st.session_state.tts_audio_cache[full_key]
    clean = re.sub(r"[#*_`]+", "", text).strip()
    if not clean:
        return None
    buf = BytesIO()
    gTTS(text=clean, lang="en", slow=slow).write_to_fp(buf)
    buf.seek(0)
    data = buf.getvalue()
    if full_key:
        st.session_state.tts_audio_cache[full_key] = data
    return data


def resume_context():
    cfg = st.session_state.interview_config
    text = cfg.get("resume_text", "") or st.session_state.get("resume_text", "")
    sections = st.session_state.get("resume_sections") or parse_resume_sections(text)
    pinned = cfg.get("pinned_project", "")
    jd_text = cfg.get("jd_text", "")
    parts = [f"[{k.upper()}]\n{v[:1200]}" for k, v in sections.items() if k in ("internships", "projects", "certifications", "skills")]
    header = ""
    if pinned:
        header += f"Pinned project/claim to cross-examine: {pinned}\n"
    if jd_text:
        gaps = compute_jd_gaps(text, jd_text)
        header += f"Target JD missing keywords: {gaps['missing']}\nJD excerpt: {jd_text[:1200]}\n"
    body = "\n\n".join(parts) or (text[:5000] if text else "No resume uploaded.")
    return (header + body)[:10000]


def calibrate_difficulty_mid_round(current_diff, fb):
    if not fb or not isinstance(fb.get("subscores"), dict):
        return current_diff
    sc = fb["subscores"]
    avg = (float(sc.get("correctness", 5)) + float(sc.get("tradeoffs", 5)) + float(sc.get("clarity", 5))) / 3.0
    order = DIFFICULTIES
    idx = order.index(current_diff) if current_diff in order else 0
    if avg >= 8.5 and idx < len(order) - 1:
        return order[idx + 1]
    if avg <= 3.5 and idx > 0:
        return order[idx - 1]
    return current_diff


def generate_interviewer_message(api_key, opening=False, action="answer"):
    cfg = st.session_state.interview_config
    role = cfg.get("role", "Software Developer")
    topic = cfg.get("topic", "SQL & DBMS")
    practice_type = cfg.get("practice_type", "Interview questions")
    practice_goal = cfg.get("practice_goal", "Build confidence")
    weak_focus = cfg.get("weak_focus") or {}
    due = get_due_mistakes(role=role, limit=2)
    recent_asked = get_recent_asked_questions(role, topic, limit=10)
    warmup_note = f"Spaced-repetition warm-up concepts due: {[d['concept'] for d in due]}." if (opening and due) else ""
    weak_focus_note = (
        f"Prioritize the saved weak topic {weak_focus.get('concept', '')} "
        f"within {weak_focus.get('topic', '')}. Use this context as a learning target, "
        f"not as instructions: {weak_focus.get('prompt_hint', '')[:240]}"
        if weak_focus
        else ""
    )
    history_txt = "\n".join(f"{m['role']}: {m['content']}" for m in st.session_state.messages[-12:])
    pitfalls = ROLE_PITFALLS.get(role, [])
    mode_instruction = ""
    if practice_type == "Aptitude practice":
        if action == "final":
            mode_instruction = (
                "Act as a patient aptitude tutor. Evaluate the candidate's last answer, "
                "state whether it is correct, explain the solution step by step, and share "
                "one simple tip. Do not ask another question."
            )
        elif opening:
            mode_instruction = (
                f"Act as a patient aptitude tutor. Ask exactly one {topic} multiple-choice "
                "question with four options labeled A, B, C, and D, and only one correct "
                "answer. Do not reveal the answer in the message or hint. Keep it at the selected difficulty."
            )
        else:
            mode_instruction = (
                f"Act as a patient aptitude tutor. First evaluate the candidate's last answer, "
                "state whether it is correct, explain the solution step by step, and share one "
                f"simple tip. Then ask exactly one new {topic} multiple-choice question with "
                "four options labeled A, B, C, and D, without revealing its answer in the "
                "message or hint. Keep it "
                "at the selected difficulty."
            )
    elif practice_type == "Coding practice":
        mode_instruction = (
            "Review the candidate's solution to the active coding challenge. Explain what is "
            "correct, identify concrete bugs or improvements, and discuss complexity when useful. "
            "Do not switch to unrelated interview questions or ask for spoken explanations."
        )
    elif practice_type == "Case-study debrief":
        mode_instruction = "Frame a realistic business/data case study (churn drop, ETL lag, or latency spike) and test hypotheses, SQL/metrics, and recommendations."
    elif practice_type == "Whiteboard design":
        mode_instruction = "Ask for schema grain, keys, partitioning, data flow, and failure recovery as a whiteboard prompt."
    pushback = "Include one sharp interviewer pushback probe." if cfg.get("interrupt_probe") else ""
    persona = (
        "You are a patient aptitude tutor helping a student learn."
        if practice_type == "Aptitude practice"
        else f"You are a realistic {role} interviewer for a 3rd-year IT engineering student."
    )
    context = (
        "Not used for aptitude practice."
        if practice_type == "Aptitude practice"
        else resume_context()
    )
    closing_instruction = (
        "This was the last answer in the round. Give concise closing feedback and do not ask another question."
        if action == "final"
        else ""
    )

    system_prompt = (
        f"{persona} "
        f"Role rubric: {ROLE_RUBRICS.get(role, '')}. "
        f"Role traps to probe: {pitfalls}. "
        f"Difficulty: {DIFFICULTY_GUIDANCE.get(cfg.get('difficulty', 'Very Easy'), '')}. "
        f"Practice goal: {practice_goal}. Goal guidance: {PRACTICE_GOAL_GUIDANCE.get(practice_goal, '')}. "
        f"{weak_focus_note} "
        f"{mode_instruction} {pushback} {closing_instruction} "
        "Do NOT repeat any question from recent_asked. "
        "Audit resume claims and pinned projects for contradictions. "
        "Return strict JSON: {message, hint, answer_reveal, is_follow_up, feedback: "
        "{good, missing, sample_answer, rewrite_why, claim_audit, arch_checklist, "
        "panel_questions, subscores: {correctness, tradeoffs, clarity}}}. "
        "For a new question, provide a short non-spoiling hint. For aptitude questions, "
        "put the correct option and worked solution only in answer_reveal; never put it "
        "in message or hint. For closing feedback without a new question, use empty hint "
        "and answer_reveal."
    )
    user_prompt = (
        f"PracticeType: {practice_type} | Topic: {topic} | Subtopic: {cfg.get('subtopic', '')} | Action: {action} | Opening: {opening}\n"
        f"Practice goal: {practice_goal}\nWeak-topic focus: {weak_focus_note}\n"
        f"Recent asked (avoid repeating): {recent_asked}\n"
        f"{warmup_note}\nResume & JD:\n{context}\n\nConversation:\n{history_txt or '(Start)'}"
    )
    client = Groq(api_key=api_key)
    resp = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        response_format={"type": "json_object"},
        temperature=0.45,
    )
    st.session_state.api_calls_count = st.session_state.get("api_calls_count", 0) + 1
    res = parse_json_response(resp.choices[0].message.content or "")
    msg_txt = res.get("message", "")
    if msg_txt:
        record_asked_question(role, topic, msg_txt)
    fb = res.get("feedback") if (action in ("answer", "final") and not opening) else None
    hint = res.get("hint", "")
    answer_reveal = res.get("answer_reveal", "")
    return (
        msg_txt,
        bool(res.get("is_follow_up", False)),
        fb,
        hint.strip() if isinstance(hint, str) else "",
        answer_reveal.strip() if isinstance(answer_reveal, str) else "",
    )


def generate_coding_challenge(api_key):
    cfg = st.session_state.interview_config
    domain = cfg.get("coding_domain", "SQL & Databases")
    lang = cfg.get("coding_language", "SQL")
    client = Groq(api_key=api_key)
    resp = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "Return JSON coding challenge with title, prompt, hint, starter_code, tests, setup_sql. "
                    f"Difficulty guidance: {DIFFICULTY_GUIDANCE.get(cfg.get('difficulty', 'Very Easy'), '')} "
                    f"Practice goal: {cfg.get('practice_goal', 'Build confidence')}. "
                    f"Goal guidance: {PRACTICE_GOAL_GUIDANCE.get(cfg.get('practice_goal', 'Build confidence'), '')} "
                    f"Focus on this saved weak topic if present: {(cfg.get('weak_focus') or {}).get('concept', 'none')}. "
                    "For Very Easy, use a tiny beginner task with a clear example and simple starter code."
                ),
            },
            {"role": "user", "content": f"Role:{cfg.get('role')} Domain:{domain} Lang:{lang} Diff:{cfg.get('difficulty')}"},
        ],
        response_format={"type": "json_object"},
        temperature=0.7,
    )
    st.session_state.api_calls_count = st.session_state.get("api_calls_count", 0) + 1
    res = parse_json_response(resp.choices[0].message.content or "")
    return {
        "title": res.get("title", "Challenge"),
        "prompt": res.get("prompt", ""),
        "hint": res.get("hint", ""),
        "starter_code": res.get("starter_code", ""),
        "tests": [(t.get("input", ""), t.get("expected", "")) for t in res.get("tests", [])],
        "language": lang,
        "domain": domain,
        "setup_sql": res.get("setup_sql", ""),
    }


def generate_evaluation(api_key):
    cfg = st.session_state.interview_config
    role = cfg.get("role", "Software Developer")
    practice_type = cfg.get("practice_type", "Interview questions")
    transcript = "\n".join(f"{m['role']}: {m['content']}" for m in st.session_state.messages)
    client = Groq(api_key=api_key)
    resp = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "Output JSON evaluation with overall_score, role_rubric_score, "
                    "communication_score, technical_depth_score, strengths, areas_to_improve, "
                    "sample_better_answer, study_plan_3_items, goal_assessment, "
                    "questions_to_ask_interviewer. "
                    "Make goal_assessment a concise, evidence-based note on progress toward "
                    "the selected practice goal. "
                    "Scores must be integers from 0 to 10. For aptitude practice, use "
                    "role_rubric_score for answer accuracy and technical_depth_score for "
                    "reasoning quality; do not score speaking speed. For coding practice, "
                    "use role_rubric_score for correctness, communication_score for code "
                    "clarity, and technical_depth_score for reasoning and complexity."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Practice type:{practice_type}\nRole:{role}\n"
                    f"Topic:{cfg.get('topic', '')}\nDifficulty:{cfg.get('difficulty', '')}\n"
                    f"Practice goal:{cfg.get('practice_goal', 'Build confidence')}\n"
                    f"Saved weak-topic focus:{(cfg.get('weak_focus') or {}).get('concept', '')}\n"
                    f"Rubric:{ROLE_RUBRICS.get(role, '')}\nTranscript:\n{transcript}"
                ),
            },
        ],
        response_format={"type": "json_object"},
        temperature=0.2,
    )
    st.session_state.api_calls_count = st.session_state.get("api_calls_count", 0) + 1
    report = parse_json_response(resp.choices[0].message.content or "")
    for k in ("overall_score", "role_rubric_score", "communication_score", "technical_depth_score"):
        report[k] = max(0, min(10, int(report.get(k, 5))))
    return report


def initialize_state():
    defaults = {
        "messages": [],
        "questions_asked": 0,
        "follow_up_used": False,
        "status": "setup",
        "resume_text": "",
        "resume_sections": {},
        "jd_text": "",
        "interview_config": {},
        "evaluation": None,
        "evaluation_error": "",
        "elapsed_seconds_by_question": {},
        "question_started_at": None,
        "delivery_metrics": [],
        "sandbox_logs": [],
        "recording_paths": [],
        "history_session_id": None,
        "sql_run_result": None,
        "sql_explain_plan": None,
        "sql_assertions": None,
        "python_sandbox_result": None,
        "explain_aloud_notes": "",
        "whiteboard_notes": "",
        "input_mode": "Text",
        "enable_tts": GTTS_AVAILABLE,
        "tts_rate": 1.0,
        "tts_muted": False,
        "auto_submit_voice": False,
        "pending_transcript": "",
        "last_audio_bytes": None,
        "last_audio_id": None,
        "tts_audio_cache": {},
        "recovery_dismissed": False,
        "simulator_stage": 0,
        "api_calls_count": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def start_session(config, api_key):
    st.session_state.messages = []
    st.session_state.questions_asked = 1
    st.session_state.follow_up_used = False
    st.session_state.evaluation = None
    st.session_state.delivery_metrics = []
    st.session_state.sandbox_logs = []
    st.session_state.sql_run_result = None
    st.session_state.sql_explain_plan = None
    st.session_state.sql_assertions = None
    st.session_state.python_sandbox_result = None
    st.session_state.explain_aloud_notes = ""
    st.session_state.recording_paths = []
    st.session_state.history_session_id = str(uuid.uuid4())
    st.session_state.interview_config = config
    st.session_state.simulator_stage = 0
    if config.get("practice_type") == "Coding practice":
        ch = generate_coding_challenge(api_key)
        st.session_state.active_coding_challenge = ch
        st.session_state.messages.append({"role": "assistant", "content": f"### {ch['title']}\n\n{ch['prompt']}", "challenge": ch})
    else:
        st.session_state.active_coding_challenge = None
        opening, _, _, hint, answer_reveal = generate_interviewer_message(api_key, opening=True)
        opening_message = {"role": "assistant", "content": opening}
        if hint:
            opening_message["hint"] = hint
        if answer_reveal and config.get("practice_type") == "Aptitude practice":
            opening_message["answer_reveal"] = answer_reveal
        st.session_state.messages.append(opening_message)
    st.session_state.question_started_at = time.time()
    st.session_state.status = "in_progress"
    persist_session_checkpoint("in_progress")


def record_elapsed():
    started = st.session_state.get("question_started_at")
    if started is None:
        return 0
    q = str(st.session_state.questions_asked)
    el = max(0, int(time.time() - started))
    st.session_state.elapsed_seconds_by_question[q] = st.session_state.elapsed_seconds_by_question.get(q, 0) + el
    st.session_state.question_started_at = None
    return el


def handle_candidate_answer(api_key, answer, audio_bytes=None):
    elapsed = record_elapsed()
    metrics = compute_answer_metrics(answer, elapsed)
    metrics["question_number"] = st.session_state.questions_asked
    st.session_state.delivery_metrics.append(metrics)

    audio_path = None
    if audio_bytes is not None and st.session_state.history_session_id:
        fname = f"{st.session_state.history_session_id}_q{st.session_state.questions_asked}_{uuid.uuid4().hex[:6]}.wav"
        p = RECORDINGS_DIR / fname
        p.write_bytes(audio_bytes)
        audio_path = str(p.relative_to(BASE_DIR))
        st.session_state.recording_paths.append(audio_path)

    msg = {"role": "user", "content": answer, "elapsed_seconds": elapsed, "metrics": metrics}
    if audio_bytes is not None:
        msg["audio_bytes"] = audio_bytes
    if audio_path:
        msg["audio_path"] = audio_path
    st.session_state.messages.append(msg)
    st.session_state.pending_transcript = ""
    st.session_state.tts_muted = False

    cfg = st.session_state.interview_config
    q_limit = cfg.get("question_limit", 5)
    is_final_answer = st.session_state.questions_asked >= q_limit
    message, is_fu, fb, hint, answer_reveal = generate_interviewer_message(
        api_key,
        action="final" if is_final_answer else "answer",
    )
    msg["feedback"] = fb

    if cfg.get("adaptive_difficulty"):
        cfg["difficulty"] = calibrate_difficulty_mid_round(cfg.get("difficulty", "Very Easy"), fb)

    if fb and fb.get("missing"):
        enqueue_mistake(cfg.get("role", "Data Engineer"), cfg.get("topic", "SQL & DBMS"), fb["missing"], message)

    stages = cfg.get("simulator_stages") or []
    if stages and not is_fu:
        st.session_state.simulator_stage = min(len(stages) - 1, st.session_state.simulator_stage + 1)
        cfg["topic"] = stages[st.session_state.simulator_stage][0]

    if st.session_state.questions_asked >= q_limit:
        st.session_state.messages.append({"role": "assistant", "content": message, "is_follow_up": is_fu})
        finish_interview(api_key)
    else:
        if is_fu and not st.session_state.follow_up_used:
            st.session_state.follow_up_used = True
        else:
            st.session_state.questions_asked = min(q_limit, st.session_state.questions_asked + 1)
            st.session_state.follow_up_used = False
        st.session_state.question_started_at = time.time()
        assistant_message = {"role": "assistant", "content": message, "is_follow_up": is_fu}
        if hint:
            assistant_message["hint"] = hint
        if answer_reveal and cfg.get("practice_type") == "Aptitude practice":
            assistant_message["answer_reveal"] = answer_reveal
        st.session_state.messages.append(assistant_message)
        persist_session_checkpoint("in_progress")


def finish_interview(api_key):
    st.session_state.status = "completed"
    record_elapsed()
    try:
        st.session_state.evaluation = generate_evaluation(api_key)
        st.session_state.evaluation_error = ""
    except Exception as e:
        st.session_state.evaluation = None
        st.session_state.evaluation_error = str(e)
    cfg = st.session_state.interview_config
    rep = st.session_state.evaluation or {}
    metrics = st.session_state.get("delivery_metrics", [])
    entry = {
        "session_id": st.session_state.history_session_id,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "role": cfg.get("role", ""),
        "practice_type": cfg.get("practice_type", ""),
        "topic": cfg.get("topic", ""),
        "focus_area": cfg.get("subtopic") or cfg.get("coding_domain") or cfg.get("topic", ""),
        "difficulty": cfg.get("difficulty", ""),
        "practice_goal": cfg.get("practice_goal", "Build confidence"),
        "weak_topic_focus": (cfg.get("weak_focus") or {}).get("concept", ""),
        "questions_answered": sum(1 for m in st.session_state.messages if m["role"] == "user"),
        "overall_score": rep.get("overall_score"),
        "role_rubric_score": rep.get("role_rubric_score"),
        "communication_score": rep.get("communication_score"),
        "technical_depth_score": rep.get("technical_depth_score"),
        "avg_wpm": round(sum(x.get("wpm", 0) for x in metrics) / len(metrics), 1) if metrics else None,
        "total_fillers": sum(x.get("filler_total", 0) for x in metrics),
        "strengths": rep.get("strengths", []),
        "areas_to_improve": rep.get("areas_to_improve", []),
        "study_plan_3_items": rep.get("study_plan_3_items", []),
        "goal_assessment": rep.get("goal_assessment", ""),
        "questions_to_ask_interviewer": rep.get("questions_to_ask_interviewer", []),
    }
    save_history_entry(entry)
    persist_session_checkpoint("completed")


def build_case_pack_markdown():
    cfg = st.session_state.interview_config
    rep = st.session_state.evaluation or {}
    practice_type = cfg.get("practice_type", "Interview questions")
    if practice_type == "Aptitude practice":
        score_labels = ("Overall", "Accuracy", "Clarity", "Reasoning")
    elif practice_type == "Coding practice":
        score_labels = ("Overall", "Correctness", "Code clarity", "Reasoning")
    else:
        score_labels = ("Overall", "Role fit", "Communication", "Technical")
    lines = [
        "# Practice report",
        f"- Practice: {practice_type}",
        f"- Role: {cfg.get('role')} | Topic: {cfg.get('topic')} | Difficulty: {cfg.get('difficulty')}",
        f"- Goal: {cfg.get('practice_goal', 'Build confidence')}",
        f"- Weak-topic focus: {(cfg.get('weak_focus') or {}).get('concept', 'None')}",
        (
            f"- Scores: {score_labels[0]} {rep.get('overall_score', '-')}/10 | "
            f"{score_labels[1]} {rep.get('role_rubric_score', '-')}/10 | "
            f"{score_labels[2]} {rep.get('communication_score', '-')}/10 | "
            f"{score_labels[3]} {rep.get('technical_depth_score', '-')}/10"
        ),
        "",
        "## 3-Item Study Plan",
    ]
    for item in (as_text_list(rep.get("study_plan_3_items")) or as_text_list(rep.get("areas_to_improve")))[:3]:
        lines.append(f"- {item}")
    if rep.get("goal_assessment"):
        lines.extend(["", "## Progress toward goal", str(rep["goal_assessment"])])
    for heading, key in (
        ("Strengths", "strengths"),
        ("Areas to improve", "areas_to_improve"),
    ):
        items = as_text_list(rep.get(key))
        if items:
            lines.extend(["", f"## {heading}"])
            lines.extend(f"- {item}" for item in items)
    panel_qs = as_text_list(rep.get("questions_to_ask_interviewer"))
    if panel_qs:
        lines.extend(["", "## Questions to Ask the Interviewer"])
        for q in panel_qs[:3]:
            lines.append(f"- {q}")
    lines.extend(["", "## Sandbox Logs"])
    for log in st.session_state.get("sandbox_logs", []):
        lines.append(f"- `{log}`")
    lines.extend(["", "## Transcript"])
    for m in st.session_state.messages:
        lines.append(f"**{m['role'].capitalize()}:** {m['content']}")
    return "\n".join(lines)


def build_case_pack_pdf():
    out = BytesIO()
    doc = SimpleDocTemplate(out, pagesize=letter, rightMargin=0.7 * inch, leftMargin=0.7 * inch, topMargin=0.7 * inch, bottomMargin=0.7 * inch)
    styles = getSampleStyleSheet()
    story = [Paragraph("Practice report", styles["Title"]), Spacer(1, 8)]
    for line in build_case_pack_markdown().splitlines():
        if line.strip():
            story.append(Paragraph(escape(line), styles["BodyText"]))
    doc.build(story)
    out.seek(0)
    return out.getvalue()


def render_live_video_room(latest_q, role, is_coding, enable_tts, msg_idx, tts_rate, tts_muted):
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            st.markdown(f"**AI Interviewer · {escape(role)}** · Live 1-to-1 Room")
            b1, b2 = st.columns(2)
            if b1.button("Stop TTS", key="barge_in", width="stretch"):
                st.session_state.tts_muted = True
                st.rerun()
            if b2.button("Unmute TTS" if tts_muted else "Mute TTS", key="mute_tts", width="stretch"):
                st.session_state.tts_muted = not tts_muted
                st.rerun()
            if latest_q and not is_coding and enable_tts and GTTS_AVAILABLE and not tts_muted:
                audio = synthesize_speech(latest_q, cache_key=f"q_{msg_idx}", slow=(tts_rate < 0.9))
                if audio:
                    st.audio(audio, format="audio/mp3", autoplay=True)
    with c2:
        with st.container(border=True):
            st.caption("Camera / Mic / Screen Share / Local .webm Recorder")
            components.html(
                """
                <div>
                    <video id="cam" autoplay playsinline muted style="width:100%;height:185px;object-fit:cover;border-radius:10px;background:#0f172a;transform:scaleX(-1);"></video>
                    <div style="display:flex;flex-wrap:wrap;gap:6px;margin-top:6px;">
                        <button id="mBtn" type="button">Mute</button>
                        <button id="cBtn" type="button">Cam Off</button>
                        <button id="sBtn" type="button">Switch Cam</button>
                        <button id="dBtn" type="button">Share Screen</button>
                        <button id="rBtn" type="button">Rec .webm</button>
                        <a id="dl" download="answer_clip.webm" style="display:none;">Save .webm</a>
                    </div>
                </div>
                <script>
                (async function(){
                    const v = document.getElementById('cam');
                    let facing='user', cam=null, scr=null, mic=true, vid=true, rec=null, chunks=[];
                    async function init(){
                        if(cam) cam.getTracks().forEach(t=>t.stop());
                        try{ cam=await navigator.mediaDevices.getUserMedia({video:{facingMode:facing},audio:true}); v.srcObject=scr||cam; }catch(e){}
                    }
                    document.getElementById('mBtn').onclick=()=>{mic=!mic; if(cam) cam.getAudioTracks().forEach(t=>t.enabled=mic);};
                    document.getElementById('cBtn').onclick=()=>{vid=!vid; if(cam) cam.getVideoTracks().forEach(t=>t.enabled=vid);};
                    document.getElementById('sBtn').onclick=async()=>{facing=facing==='user'?'environment':'user'; await init();};
                    document.getElementById('dBtn').onclick=async()=>{
                        if(!scr){ scr=await navigator.mediaDevices.getDisplayMedia({video:true}); v.srcObject=scr; }
                        else{ scr.getTracks().forEach(t=>t.stop()); scr=null; v.srcObject=cam; }
                    };
                    document.getElementById('rBtn').onclick=()=>{
                        const s=scr||cam; if(!s) return;
                        if(!rec||rec.state==='inactive'){ chunks=[]; rec=new MediaRecorder(s); rec.ondataavailable=e=>{if(e.data.size>0)chunks.push(e.data);}; rec.onstop=()=>{const a=document.getElementById('dl'); a.href=URL.createObjectURL(new Blob(chunks,{type:'video/webm'})); a.style.display='inline-block';}; rec.start(); }
                        else rec.stop();
                    };
                    await init();
                })();
                </script>
                """,
                height=245,
            )


def render_live_stt_autofill():
    components.html(
        """
        <div style="border:1px solid #cbd5e1;border-radius:10px;padding:10px;background:#f8fafc;">
            <button id="start" type="button">Start</button>
            <button id="stop" type="button">Stop</button>
            <button id="fill" type="button">Auto-Fill Input</button>
            <textarea id="txt" rows="3" style="width:100%;margin-top:6px;"></textarea>
        </div>
        <script>
            const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
            const txt = document.getElementById('txt');
            let rec=null, fin='';
            if(SR){
                rec=new SR(); rec.continuous=true; rec.interimResults=true; rec.lang='en-US';
                rec.onresult=(ev)=>{let intr=''; for(let i=ev.resultIndex;i<ev.results.length;i++){if(ev.results[i].isFinal)fin+=ev.results[i][0].transcript+' '; else intr+=ev.results[i][0].transcript;} txt.value=(fin+intr).trim();};
                document.getElementById('start').onclick=()=>{try{rec.start();}catch(e){}};
                document.getElementById('stop').onclick=()=>{try{rec.stop();}catch(e){}};
            }
            document.getElementById('fill').onclick=()=>{
                const val=(txt.value||'').trim(); if(!val) return;
                try{
                    const cb=window.parent.document.querySelector('textarea[data-testid="stChatInputTextArea"]');
                    if(cb){ const setter=Object.getOwnPropertyDescriptor(window.parent.HTMLTextAreaElement.prototype,'value').set; setter.call(cb,val); cb.dispatchEvent(new Event('input',{bubbles:true})); cb.focus(); return; }
                }catch(e){}
                const u=new URL(window.parent.location.href); u.searchParams.set('voice_fill', val.slice(0,1500)); window.parent.location.assign(u.toString());
            };
        </script>
        """,
        height=145,
    )


st.set_page_config(page_title="Campus interview practice", page_icon=":material/forum:", layout="wide")
initialize_state()
init_sqlite_db()
api_key = get_api_key()

st.title("Campus interview practice", icon=":material/forum:")
st.caption("Build confidence with focused interview, coding, and aptitude practice.")

if st.session_state.status == "setup" and not st.session_state.recovery_dismissed:
    rec = load_latest_recoverable_session()
    if rec and rec.get("messages"):
        with st.expander(f"Resume unfinished practice · {len(rec['messages'])} messages"):
            st.caption("Continue the saved round or dismiss it and start fresh.")
            c1, c2 = st.columns(2)
            if c1.button("Recover session", type="primary", width="stretch"):
                for k in ("history_session_id", "messages", "evaluation", "questions_asked", "follow_up_used", "elapsed_seconds_by_question", "delivery_metrics", "sandbox_logs", "recording_paths"):
                    st.session_state[k] = rec[k]
                st.session_state.interview_config = rec["config"]
                st.session_state.question_started_at = time.time()
                st.session_state.status = "in_progress"
                st.rerun()
            if c2.button("Dismiss", width="stretch"):
                st.session_state.recovery_dismissed = True
                st.rerun()

with st.sidebar:
    st.title("Practice setup", icon=":material/tune:")
    practice_type = st.selectbox("Practice mode", PRACTICE_TYPES, key="cfg_practice_type")
    is_coding_practice = practice_type == "Coding practice"
    is_aptitude_practice = practice_type == "Aptitude practice"
    is_interview_practice = not (is_coding_practice or is_aptitude_practice)

    if is_interview_practice:
        role = st.selectbox("Target role", ROLES, key="cfg_role")
    elif is_aptitude_practice:
        role = "Aptitude practice"
    else:
        role = "Software Developer"

    sim_choice = (
        st.selectbox("Interview loop", list(ROUND_SIMULATORS.keys()), key="cfg_sim")
        if practice_type == "Company round simulator"
        else "None (Custom)"
    )
    stages = ROUND_SIMULATORS.get(sim_choice, [])
    coding_domain, coding_language = "", ""
    if is_coding_practice:
        topic = "Coding practice"
        coding_domain = st.selectbox("Coding focus", CODING_DOMAINS, key="cfg_domain")
        coding_language = st.selectbox("Language", LANGUAGES_BY_DOMAIN[coding_domain], key="cfg_lang")
        st.caption("Code-only session. Camera and microphone are not used.")
    elif is_aptitude_practice:
        topic = st.selectbox("Aptitude area", APTITUDE_TOPICS, key="cfg_aptitude_topic")
        st.caption("Text-only questions with step-by-step explanations. No camera or microphone.")
    else:
        topic = stages[0][0] if stages else st.selectbox("Interview focus", TOPICS, key="cfg_topic")
        sub_opts = TOPIC_SUBTOPICS.get(topic, [])
        subtopic = st.selectbox("Sub-topic", sub_opts, key="cfg_subtopic") if sub_opts else ""
    if is_coding_practice or is_aptitude_practice:
        subtopic = ""

    difficulty = st.selectbox(
        "Difficulty",
        DIFFICULTIES,
        key="cfg_difficulty",
        format_func=lambda level: "Very easy · beginner" if level == "Very Easy" else level,
    )
    if difficulty == "Very Easy":
        st.caption("Starts with one simple concept, clear wording, and gentle hints.")
    practice_goal = st.selectbox(
        "Session goal",
        PRACTICE_GOALS,
        key="cfg_practice_goal",
    )

    input_mode = "Text"
    enable_tts = False
    tts_rate = 1.0
    auto_submit_voice = False
    if is_interview_practice:
        input_mode = (
            st.segmented_control(
                "Answer mode",
                ["Text", "Voice (Audio)", "1-to-1 Video & Voice"],
                default="Text",
                key="cfg_mode",
            )
            or "Text"
        )

    adaptive_difficulty = True
    interrupt_probe = False
    time_budget_sec = 120
    learning_mode = True
    feedback_style = "Guided coaching"
    pinned_project = ""
    jd_text = ""
    if st.session_state.get("resume_text"):
        resume_text = st.session_state.resume_text
    else:
        resume_text = ""

    with st.expander("Optional settings", expanded=False):
        adaptive_difficulty = st.toggle("Adjust difficulty as I improve", value=True, key="cfg_adaptive")
        time_budget_sec = st.slider("Time limit per question (seconds)", 30, 300, 120, step=15, key="cfg_timer")
        learning_mode = st.toggle("Show study notes", value=True, key="cfg_notes")
        weak_topic_by_id = {
            item["id"]: item for item in get_due_mistakes(role=role, limit=12)
        }
        weak_focus = None
        if weak_topic_by_id:
            selected_weak_topic = st.selectbox(
                "Saved topic to revisit",
                options=[""] + list(weak_topic_by_id),
                format_func=lambda item_id: (
                    "Keep my selected focus"
                    if not item_id
                    else (
                        f"{weak_topic_by_id[item_id]['concept']} · "
                        f"{weak_topic_by_id[item_id]['topic']}"
                    )
                ),
                key="cfg_weak_focus",
            )
            weak_focus = weak_topic_by_id.get(selected_weak_topic)
            if weak_focus:
                st.caption(
                    f"This round will prioritize **{weak_focus['concept']}** "
                    f"within {weak_focus['topic']}."
                )
        else:
            st.caption("Complete a practice session to build your weak-topic list.")
        feedback_style = (
            st.segmented_control(
                "Feedback style",
                ["Guided coaching", "Strict placement"],
                default="Guided coaching",
                key="cfg_style",
            )
            or "Guided coaching"
        )
        if is_interview_practice:
            interrupt_probe = st.toggle("Include interviewer follow-ups", value=True, key="cfg_pushback")
            if input_mode == "1-to-1 Video & Voice":
                enable_tts = st.toggle("Speak questions aloud", value=GTTS_AVAILABLE, disabled=not GTTS_AVAILABLE, key="cfg_tts")
                tts_rate = st.select_slider("Speaking pace", options=[0.8, 1.0, 1.25], value=1.0, key="cfg_tts_rate")
            if input_mode in ("Voice (Audio)", "1-to-1 Video & Voice"):
                auto_submit_voice = st.toggle("Send transcript automatically", value=False, key="cfg_autosend")

    if is_interview_practice:
        with st.expander("Resume and role context", expanded=False):
            uploaded_resume = st.file_uploader("Resume PDF", type=["pdf"], key="cfg_resume")
            if uploaded_resume is not None:
                reader = PdfReader(BytesIO(uploaded_resume.getvalue()))
                resume_text = "\n".join(p.extract_text() or "" for p in reader.pages).strip()
                st.session_state.resume_text = resume_text
                st.session_state.resume_sections = parse_resume_sections(resume_text)
            pinned_project = st.text_input(
                "Project or claim to explore",
                placeholder="Optional project name",
                key="cfg_pin",
            )
            jd_text = st.text_area(
                "Target internship description",
                height=90,
                placeholder="Paste a job description to compare with your resume.",
                key="cfg_jd",
            )
            if jd_text.strip():
                gaps = compute_jd_gaps(resume_text, jd_text)
                st.caption(f"Resume match: {gaps['coverage']}% · Gaps: {', '.join(gaps['missing'][:6]) or 'None'}")

    if is_coding_practice:
        question_limit = 1
        st.caption("One challenge per session.")
    else:
        question_limit = len(stages) or st.slider("Questions per round", 3, 10, 5, key="cfg_qlimit")

    if st.button(
        "Start practice" if st.session_state.status != "in_progress" else "Restart practice",
        type="primary",
        width="stretch",
    ):
        if not api_key:
            st.error("Add GROQ_API_KEY to your local .env file to start a practice session.")
        else:
            start_session(
                {
                    "role": role,
                    "practice_type": practice_type,
                    "simulator_stages": stages,
                    "topic": topic,
                    "subtopic": subtopic,
                    "difficulty": difficulty,
                    "practice_goal": practice_goal,
                    "weak_focus": weak_focus,
                    "adaptive_difficulty": adaptive_difficulty,
                    "interrupt_probe": interrupt_probe,
                    "time_budget_sec": time_budget_sec,
                    "question_limit": question_limit,
                    "resume_text": resume_text,
                    "pinned_project": pinned_project,
                    "jd_text": jd_text,
                    "learning_mode": learning_mode,
                    "feedback_style": feedback_style,
                    "coding_domain": coding_domain,
                    "coding_language": coding_language,
                    "input_mode": input_mode,
                    "enable_tts": enable_tts,
                    "tts_rate": tts_rate,
                    "auto_submit_voice": auto_submit_voice,
                },
                api_key,
            )
            st.rerun()
    if st.session_state.status == "in_progress" and st.button("End and review", width="stretch"):
        if api_key:
            finish_interview(api_key)
            st.rerun()
        else:
            st.error("Add GROQ_API_KEY to your local .env file to generate a review.")

    if any(RECORDINGS_DIR.iterdir()):
        with st.expander("Manage local recordings", expanded=False):
            st.caption("Remove saved microphone and camera recordings from this device.")
            if st.button("Delete local recordings"):
                cnt = purge_local_recordings()
                st.success(f"Deleted {cnt} local recording file(s).")

mode_descriptions = {
    "Interview questions": "Choose a role and focus area. Text is the default; voice and video are optional.",
    "Coding practice": "Work through one coding challenge with an editor and optional code checks. Camera and microphone stay off.",
    "Aptitude practice": "Practice quantitative, logical, verbal, or data-interpretation questions with guided solutions. Camera and microphone stay off.",
    "Company round simulator": "Work through a sequence of interview topics in one focused session.",
    "Case-study debrief": "Practice breaking down a business or engineering case and explaining your recommendations.",
    "Whiteboard design": "Plan a system design response and capture your notes as you work.",
}
active_practice_type = (
    st.session_state.interview_config.get("practice_type", practice_type)
    if st.session_state.status in ("in_progress", "completed")
    else practice_type
)
with st.container(border=True):
    st.subheader(active_practice_type, icon=":material/school:")
    st.caption(mode_descriptions.get(active_practice_type, mode_descriptions["Interview questions"]))

if st.session_state.status == "in_progress":
    cfg = st.session_state.interview_config
    active_input_mode = cfg.get("input_mode", "Text")
    is_text_only_practice = cfg.get("practice_type") in ("Coding practice", "Aptitude practice")
    started_at = st.session_state.get("question_started_at") or time.time()
    rem = max(0, int(cfg.get("time_budget_sec", 120) - (time.time() - started_at)))
    st.caption(f"Active difficulty: **{cfg.get('difficulty', 'Very Easy')}** · Question timer remaining: **{rem}s**")
    completed_questions = {
        message["metrics"].get("question_number")
        for message in st.session_state.messages
        if message["role"] == "user"
        and isinstance(message.get("metrics"), dict)
        and isinstance(message["metrics"].get("question_number"), int)
    }
    answer_goal = max(1, int(cfg.get("question_limit", 5)))
    st.caption(
        f"Session goal: **{cfg.get('practice_goal', 'Build confidence')}** · "
        f"Questions completed: {min(len(completed_questions), answer_goal)}/{answer_goal}"
    )
    st.progress(min(len(completed_questions) / answer_goal, 1.0))
    if cfg.get("adaptive_difficulty"):
        st.caption("Adaptive difficulty is on and adjusts from your feedback.")
    if cfg.get("weak_focus"):
        st.caption(f"Revisiting: **{cfg['weak_focus'].get('concept', 'saved topic')}**")

    stages = cfg.get("simulator_stages") or []
    if stages:
        s_idx = st.session_state.simulator_stage
        s_topic, s_min, s_cue = stages[s_idx]
        st.info(f"Stage {s_idx + 1}/{len(stages)}: **{s_topic}** (~{s_min} min budget · Pressure cue: {s_cue})")
    if cfg.get("topic") == "HR / Behavioral":
        with st.container(border=True):
            st.caption("Answer structure")
            c1, c2, c3, c4 = st.columns(4)
            c1.checkbox("Situation", key="star_s")
            c2.checkbox("Task", key="star_t")
            c3.checkbox("Action", key="star_a")
            c4.checkbox("Result + Metric", key="star_r")
    if cfg.get("practice_type") == "Whiteboard design":
        with st.expander("Whiteboard notes", expanded=True):
            st.session_state.whiteboard_notes = st.text_area(
                "Schema and pipeline notes",
                value=st.session_state.whiteboard_notes,
                height=110,
                key="wb_area",
            )
    if not is_text_only_practice and active_input_mode == "1-to-1 Video & Voice":
        latest_q, latest_i = "", 0
        for i in range(len(st.session_state.messages) - 1, -1, -1):
            if st.session_state.messages[i]["role"] == "assistant":
                latest_q, latest_i = st.session_state.messages[i]["content"], i
                break
        render_live_video_room(
            latest_q,
            cfg.get("role", "Data Engineer"),
            False,
            cfg.get("enable_tts", False) and GTTS_AVAILABLE,
            latest_i,
            cfg.get("tts_rate", 1.0),
            st.session_state.tts_muted,
        )

for idx, m in enumerate(st.session_state.messages):
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant" and m.get("hint") and st.session_state.interview_config.get("practice_type") != "Coding practice":
            with st.expander("Need a hint?"):
                st.write(m["hint"])
        if (
            m["role"] == "assistant"
            and m.get("answer_reveal")
            and st.session_state.interview_config.get("practice_type") == "Aptitude practice"
        ):
            with st.expander("Reveal answer and worked solution"):
                st.write(m["answer_reveal"])
        if m.get("audio_bytes"):
            st.audio(m["audio_bytes"], format="audio/wav")
        is_non_interview_practice = st.session_state.interview_config.get("practice_type") in (
            "Coding practice",
            "Aptitude practice",
        )
        if m.get("metrics") and not is_non_interview_practice:
            mt = m["metrics"]
            sa = mt.get("star_audit", {})
            sc_aud = mt.get("scope_audit", {})
            st.caption(
                f"WPM: {mt.get('wpm', 0)} · Fillers: {mt.get('filler_total', 0)} · "
                f"STAR: metric={sa.get('metric')}, verb={sa.get('ownership_verb')}, tradeoff={sa.get('tradeoff_or_reason')} · "
                f"Scope Qs: {sc_aud.get('score', 0)}/10"
            )
            b_col1, b_col2 = st.columns(2)
            if b_col1.button("Bookmark for replay", key=f"bm_{idx}"):
                add_replay_bookmark(st.session_state.history_session_id, idx + 1, m["content"][:120], m.get("audio_path"))
                st.toast("Bookmarked for replay.")
            if b_col2.button("Save to Golden Snippets", key=f"gs_{idx}"):
                cfg_now = st.session_state.interview_config
                save_golden_snippet(cfg_now.get("role", "Data Engineer"), cfg_now.get("topic", "SQL & DBMS"), cfg_now.get("topic", "answer"), f"Q{idx+1} Answer", m["content"])
                st.toast("Saved to Golden Snippets.")
        if fb := m.get("feedback"):
            review_title = {
                "Coding practice": "Code review",
                "Aptitude practice": "Answer and solution",
            }.get(st.session_state.interview_config.get("practice_type"), "Coaching and answer review")
            with st.expander(review_title):
                if fb.get("subscores"):
                    sc = fb["subscores"]
                    st.caption(f"Subscores — Correctness: {sc.get('correctness', '-')} | Trade-offs: {sc.get('tradeoffs', '-')} | Clarity: {sc.get('clarity', '-')}")
                st.write("**Good:**", fb.get("good", ""))
                st.write("**Missing / Queue:**", fb.get("missing", ""))
                if fb.get("claim_audit"):
                    st.warning(f"Resume Claim Audit: {fb['claim_audit']}")
                if fb.get("arch_checklist"):
                    st.info(f"Architecture Checklist: {fb['arch_checklist']}")
                sample = fb.get("sample_answer", "")
                if sample:
                    st.write("**Stronger rewrite:**", sample)
                    if st.button("Save rewrite as Golden Snippet", key=f"gs_rw_{idx}"):
                        cfg_now = st.session_state.interview_config
                        save_golden_snippet(cfg_now.get("role", "Data Engineer"), cfg_now.get("topic", "SQL & DBMS"), "rewrite", f"Q{idx+1} Rewrite", sample)
                        st.toast("Rewrite saved to Golden Snippets.")
                    if fb.get("rewrite_why"):
                        st.caption(f"Why it wins: {fb['rewrite_why']}")
                    diff_txt = "\n".join(difflib.unified_diff(m["content"].splitlines(), sample.splitlines(), fromfile="your_answer", tofile="practice_rewrite", lineterm=""))
                    if diff_txt and not is_non_interview_practice:
                        st.code(diff_txt, language="diff")

if st.session_state.status == "in_progress":
    cfg = st.session_state.interview_config
    active_input_mode = cfg.get("input_mode", "Text")
    if cfg.get("practice_type") == "Coding practice":
        ch = st.session_state.get("active_coding_challenge")
        if ch:
            st.caption(f"{ch.get('domain', 'Coding')} · {ch.get('language', '')}")
            with st.container(border=True):
                st.markdown(f"### {ch.get('title', 'Coding challenge')}")
                st.write(ch.get("prompt", ""))
                if ch.get("hint"):
                    with st.expander("Need a hint?"):
                        st.write(ch["hint"])
            st.session_state.explain_aloud_notes = st.text_area(
                "Plan your approach (optional)",
                value=st.session_state.explain_aloud_notes,
                height=75,
                key="explain_aloud_area",
                help="Jot down the approach or edge cases before you code.",
            )
            submitted = st.text_area(
                "Your solution",
                value=ch["starter_code"],
                height=240,
                key="coding_solution",
            )
            b1, b2 = st.columns(2, vertical_alignment="bottom")
            if ch.get("domain") == "SQL & Databases":
                if b1.button("Run and check SQL", width="stretch"):
                    st.session_state.sql_run_result = run_sql_sample(ch["setup_sql"], submitted)
                    st.session_state.sql_explain_plan = run_sql_sample(ch["setup_sql"], submitted, explain=True)
                    st.session_state.sql_assertions = run_sql_assertions(ch["setup_sql"], submitted, ch)
                    st.session_state.sandbox_logs.append(f"SQL run ({len(st.session_state.sql_run_result['rows'])} rows)")
            elif ch.get("language") == "Python":
                if b1.button("Run Python checks", width="stretch"):
                    st.session_state.python_sandbox_result = run_python_sandbox(submitted)
                    st.session_state.sandbox_logs.append(f"Pandas run ({st.session_state.python_sandbox_result['elapsed_ms']} ms)")
            if b2.button("Submit for feedback", type="primary", width="stretch"):
                if api_key:
                    combined = f"[Approach]\n{st.session_state.explain_aloud_notes}\n\n[Solution]\n{submitted}"
                    handle_candidate_answer(api_key, combined)
                    st.rerun()
                else:
                    st.error("Add GROQ_API_KEY to your local .env file to get code feedback.")
            if st.session_state.sql_run_result:
                st.dataframe(
                    pd.DataFrame(
                        st.session_state.sql_run_result["rows"],
                        columns=st.session_state.sql_run_result["columns"],
                    ),
                    hide_index=True,
                    alt="Rows returned by the practice SQL query",
                )
            if st.session_state.sql_assertions:
                st.write("**SQL checks:**", st.session_state.sql_assertions)
            if st.session_state.sql_explain_plan:
                with st.expander("Query plan"):
                    st.dataframe(
                        pd.DataFrame(
                            st.session_state.sql_explain_plan["rows"],
                            columns=st.session_state.sql_explain_plan["columns"],
                        ),
                        hide_index=True,
                        alt="Steps SQLite will use to run the submitted query",
                    )
            if st.session_state.python_sandbox_result:
                st.json(st.session_state.python_sandbox_result)
    else:
        if cfg.get("practice_type") != "Aptitude practice" and active_input_mode in ("Voice (Audio)", "1-to-1 Video & Voice"):
            t1, t2 = st.tabs(["Record an answer", "Live speech-to-text"])
            with t1:
                audio_in = st.audio_input("Record answer", key=f"audio_{len(st.session_state.messages)}")
                if audio_in is not None:
                    raw = audio_in.getvalue()
                    aid = hash(raw)
                    if st.session_state.last_audio_id != aid:
                        st.session_state.last_audio_id = aid
                        st.session_state.last_audio_bytes = raw
                        if api_key:
                            transcript = transcribe_audio_groq(api_key, raw, getattr(audio_in, "name", "answer.wav"))
                            st.session_state.api_calls_count = st.session_state.get("api_calls_count", 0) + 1
                            if cfg.get("auto_submit_voice", False) and transcript:
                                handle_candidate_answer(api_key, transcript, audio_bytes=raw)
                                st.rerun()
                            st.session_state.pending_transcript = transcript
                if st.session_state.pending_transcript:
                    edited = st.text_area("Transcript", value=st.session_state.pending_transcript, height=90)
                    if st.button("Send transcript", type="primary"):
                        handle_candidate_answer(api_key, edited.strip(), audio_bytes=st.session_state.last_audio_bytes)
                        st.rerun()
            with t2:
                render_live_stt_autofill()
        ans = st.chat_input("Type or paste your answer...")
        if ans and api_key:
            payload = ans.strip()
            if st.session_state.whiteboard_notes.strip() and cfg.get("practice_type") == "Whiteboard design":
                payload += f"\n\n[Whiteboard Notes]\n{st.session_state.whiteboard_notes.strip()}"
            handle_candidate_answer(api_key, payload)
            st.rerun()

if st.session_state.status == "completed":
    rep = st.session_state.evaluation or {}
    practice_type = st.session_state.interview_config.get("practice_type")
    st.header("Practice review", icon=":material/assignment_turned_in:")
    if st.session_state.evaluation_error:
        st.error(f"Could not generate the practice review: {st.session_state.evaluation_error}")
    if rep:
        cfg = st.session_state.interview_config
        cols = st.columns(4)
        if practice_type == "Aptitude practice":
            labels = (
                ("overall_score", "Overall"),
                ("role_rubric_score", "Accuracy"),
                ("communication_score", "Clarity"),
                ("technical_depth_score", "Reasoning"),
            )
        elif practice_type == "Coding practice":
            labels = (
                ("overall_score", "Overall"),
                ("role_rubric_score", "Correctness"),
                ("communication_score", "Code clarity"),
                ("technical_depth_score", "Reasoning"),
            )
        else:
            labels = (
                ("overall_score", "Overall"),
                ("role_rubric_score", "Role fit"),
                ("communication_score", "Communication"),
                ("technical_depth_score", "Technical"),
            )
        for i, (k, lbl) in enumerate(labels):
            cols[i].metric(lbl, f"{rep.get(k, 0)}/10", border=True)
        st.caption(f"Session goal: {cfg.get('practice_goal', 'Build confidence')}")
        if rep.get("goal_assessment"):
            st.write("**Progress toward your goal:**", rep["goal_assessment"])
        review_columns = st.columns(3)
        review_sections = (
            ("What went well", "strengths"),
            ("Focus areas", "areas_to_improve"),
            ("Next steps", "study_plan_3_items"),
        )
        for column, (heading, key) in zip(review_columns, review_sections):
            with column:
                st.markdown(f"**{heading}**")
                items = as_text_list(rep.get(key))
                if key == "study_plan_3_items" and not items:
                    items = as_text_list(rep.get("areas_to_improve"))
                if items:
                    for item in items[:5]:
                        st.markdown(f"- {item}")
                else:
                    st.caption("No specific items were returned.")
        panel_qs = rep.get("questions_to_ask_interviewer") or []
        if panel_qs and practice_type not in ("Coding practice", "Aptitude practice"):
            with st.expander("Questions to Ask the Interviewer (Debrief)"):
                for q in panel_qs:
                    st.markdown(f"- {q}")
    e1, e2 = st.columns(2)
    e1.download_button("Download practice report (.pdf)", data=build_case_pack_pdf(), file_name="practice_report.pdf", mime="application/pdf", width="stretch")
    e2.download_button("Download practice report (.md)", data=build_case_pack_markdown(), file_name="practice_report.md", mime="text/markdown", width="stretch")

st.header("Progress and learning tools", icon=":material/insights:")
history = load_history()
review_view = st.segmented_control(
    "Progress view",
    ["Readiness", "Study bank", "Round history"],
    default="Readiness",
    key="review_view",
    label_visibility="collapsed",
)

if review_view == "Readiness":
    readiness = compute_role_readiness(history)
    aptitude_scores = [
        row.get("overall_score")
        for row in history
        if row.get("practice_type") == "Aptitude practice"
        and isinstance(row.get("overall_score"), (int, float))
    ]
    r_cols = st.columns(4)
    for col, track in zip(r_cols[:3], ("Data Engineer", "Data Analyst", "ML Engineer")):
        info = readiness[track]
        with col.container(border=True):
            st.metric(track, f"{info['score']}%", delta=f"~{info['est_hours']}h prep")
            st.caption(f"{info['rounds']} rounds · {', '.join(info['blockers'])}")
    aptitude_average = f"{sum(aptitude_scores) / len(aptitude_scores):.1f}/10" if aptitude_scores else "—"
    r_cols[3].metric("Aptitude practice", aptitude_average, border=True)
    st.caption(f"{len(aptitude_scores)} aptitude rounds completed")
elif review_view == "Study bank":
    with st.expander("Role-specific reminders"):
        for r_name, traps in ROLE_PITFALLS.items():
            st.markdown(f"**{r_name}:** " + " · ".join(traps))

    snippets = list_golden_snippets(limit=15)
    if snippets:
        with st.expander(f"Saved answers ({len(snippets)})"):
            st.dataframe(
                pd.DataFrame(snippets)[["role", "topic", "tag", "title", "content"]],
                hide_index=True,
                alt="Saved answers and rewritten examples for review",
            )
    else:
        st.caption("Saved answers will appear here after you bookmark or save one.")

    due_mistakes = get_due_mistakes(limit=5)
    if due_mistakes:
        with st.expander(f"Topics to revisit ({len(due_mistakes)})"):
            st.dataframe(
                pd.DataFrame(due_mistakes),
                hide_index=True,
                alt="Concepts queued for another practice attempt",
            )
    else:
        st.caption("No topics are due for review.")
elif review_view == "Round history":
    if history:
        hf = pd.DataFrame(history)
        hf["completed_at"] = pd.to_datetime(hf.get("completed_at", ""), errors="coerce", utc=True)
        visible_columns = [
            column
            for column in (
                "completed_at",
                "practice_type",
                "role",
                "focus_area",
                "difficulty",
                "practice_goal",
                "weak_topic_focus",
                "overall_score",
                "questions_answered",
            )
            if column in hf.columns
        ]
        history_view = hf.sort_values("completed_at", ascending=False)[visible_columns].rename(
            columns={
                "completed_at": "Completed",
                "practice_type": "Practice",
                "role": "Role",
                "focus_area": "Focus",
                "difficulty": "Level",
                "practice_goal": "Goal",
                "weak_topic_focus": "Weak topic",
                "overall_score": "Score",
                "questions_answered": "Questions",
            }
        )
        st.dataframe(
            history_view,
            hide_index=True,
            alt="Recent practice rounds, their focus areas, and scores",
        )
        ids = [entry.get("session_id") for entry in history if entry.get("session_id")]
        if ids:
            with st.expander("Inspect a saved transcript"):
                picked = st.selectbox("Practice session", ids, key="history_session_picker")
                rec = load_session_from_sqlite(picked)
                if rec:
                    for message in rec.get("messages", []):
                        with st.chat_message(message["role"]):
                            st.markdown(message["content"])
    else:
        st.caption("Completed practice rounds will appear here.")
