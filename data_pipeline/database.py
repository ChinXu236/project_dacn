import sqlite3
import json
import os
import hashlib
import secrets
from datetime import datetime
from typing import List, Dict, Optional, Any

DB_PATH = os.path.join(os.path.dirname(__file__), "dacn_multisubject.db")


def get_connection(db_path: str = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: str = DB_PATH) -> None:
    conn = get_connection(db_path)
    cur = conn.cursor()

    # 1. Bảng Môn học (Mới - hỗ trợ kiến trúc đa môn)
    cur.execute("""
    CREATE TABLE IF NOT EXISTS subjects (
        subject_id INTEGER PRIMARY KEY AUTOINCREMENT,
        subject_name TEXT NOT NULL UNIQUE,
        description TEXT,
        bloom_target_json TEXT NOT NULL,   -- VD: {"1": 0.3, "2": 0.4, "3": 0.3}
        quality_report_json TEXT,          -- Lưu kết quả 4 chỉ số kiểm định bộ đề
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    );
    """)

    # 2. Bảng Người dùng (Nâng cấp bảo mật có salt)
    cur.execute("""
    CREATE TABLE IF NOT EXISTS users (
        user_id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT NOT NULL UNIQUE,
        password_hash TEXT NOT NULL,
        role TEXT DEFAULT 'student',       -- 'student' hoặc 'lecturer'
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    );
    """)

    # 3. Bảng Khái niệm (Gắn subject_id, không phụ thuộc ID tĩnh)
    cur.execute("""
    CREATE TABLE IF NOT EXISTS concepts (
        concept_id TEXT NOT NULL,          -- VD: C01, C02... trong phạm vi từng môn
        subject_id INTEGER NOT NULL,
        name TEXT NOT NULL,
        description TEXT,
        bloom_required INTEGER DEFAULT 2,  -- Mức Bloom yêu cầu của chủ đề (1, 2, 3)
        doc_references_json TEXT,          -- [{"file": "bai1.pdf", "pages": [3, 4], "snippet": "..."}]
        PRIMARY KEY (concept_id, subject_id),
        FOREIGN KEY (subject_id) REFERENCES subjects(subject_id) ON DELETE CASCADE
    );
    """)

    # 4. Bảng Quan hệ đồ thị (Tiên quyết & Liên kết câu hỏi)
    cur.execute("""
    CREATE TABLE IF NOT EXISTS edges (
        edge_id INTEGER PRIMARY KEY AUTOINCREMENT,
        subject_id INTEGER NOT NULL,
        source_id TEXT NOT NULL,
        target_id TEXT NOT NULL,
        edge_type TEXT NOT NULL,           -- 'prerequisite' hoặc 'question_concept'
        weight REAL DEFAULT 1.0,
        FOREIGN KEY (subject_id) REFERENCES subjects(subject_id) ON DELETE CASCADE
    );
    """)

    # 5. Bảng Câu hỏi (Có mức Bloom & trích dẫn học liệu gốc chống bịa đặt)
    cur.execute("""
    CREATE TABLE IF NOT EXISTS questions (
        question_id TEXT NOT NULL,
        subject_id INTEGER NOT NULL,
        content TEXT NOT NULL,
        options_json TEXT NOT NULL,        -- {"A": "...", "B": "...", "C": "...", "D": "..."}
        correct_answer TEXT NOT NULL,
        explanation TEXT,
        bloom_level INTEGER NOT NULL,      -- 1: Nhận biết, 2: Thông hiểu, 3: Vận dụng/Phân tích
        source_snippet TEXT,               -- Đoạn văn bản gốc trong slide/giáo trình
        source_page TEXT,
        PRIMARY KEY (question_id, subject_id),
        FOREIGN KEY (subject_id) REFERENCES subjects(subject_id) ON DELETE CASCADE
    );
    """)

    # 6. Bảng Phiên làm bài
    cur.execute("""
    CREATE TABLE IF NOT EXISTS test_sessions (
        session_id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        subject_id INTEGER NOT NULL,
        mode TEXT DEFAULT 'quick',
        score REAL,
        started_at TEXT DEFAULT CURRENT_TIMESTAMP,
        completed_at TEXT,
        FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE SET NULL,
        FOREIGN KEY (subject_id) REFERENCES subjects(subject_id) ON DELETE CASCADE
    );
    """)

    # 7. Bảng Chi tiết câu trả lời
    cur.execute("""
    CREATE TABLE IF NOT EXISTS responses (
        response_id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id INTEGER NOT NULL,
        subject_id INTEGER NOT NULL,
        question_id TEXT NOT NULL,
        selected_answer TEXT,
        is_correct INTEGER NOT NULL,
        FOREIGN KEY (session_id) REFERENCES test_sessions(session_id) ON DELETE CASCADE
    );
    """)

    # 8. Bảng Điểm thành thạo GAT theo từng khái niệm
    cur.execute("""
    CREATE TABLE IF NOT EXISTS gnn_mastery_scores (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id INTEGER NOT NULL,
        subject_id INTEGER NOT NULL,
        concept_id TEXT NOT NULL,
        mastery_prob REAL NOT NULL,
        status TEXT NOT NULL,              -- 'weak' (<0.5), 'moderate' (0.5-0.75), 'mastered' (>0.75)
        FOREIGN KEY (session_id) REFERENCES test_sessions(session_id) ON DELETE CASCADE
    );
    """)

    conn.commit()
    conn.close()


# --- BẢO MẬT TÀI KHOẢN (PBKDF2-HMAC-SHA256 + SALT) ---
def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    pwd_hash = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000).hex()
    return f"{salt}${pwd_hash}"


def verify_password(password: str, stored_value: str) -> bool:
    if "$" not in stored_value:
        return False
    salt, pwd_hash = stored_value.split("$", 1)
    check_hash = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000).hex()
    return secrets.compare_digest(pwd_hash, check_hash)


def register_user(username: str, password: str, role: str = "student", db_path: str = DB_PATH) -> Optional[int]:
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            "INSERT INTO users (username, password_hash, role) VALUES (?, ?, ?)",
            (username.strip(), hash_password(password), role)
        )
        conn.commit()
        return cur.lastrowid
    except sqlite3.IntegrityError:
        return None
    finally:
        conn.close()


def authenticate_user(username: str, password: str, db_path: str = DB_PATH) -> Optional[Dict[str, Any]]:
    conn = get_connection(db_path)
    row = conn.execute("SELECT * FROM users WHERE username = ?", (username.strip(),)).fetchone()
    conn.close()
    if row and verify_password(password, row["password_hash"]):
        return dict(row)
    return None


# --- QUẢN LÝ MÔN HỌC ĐỘNG ---
def create_subject(
    subject_name: str,
    bloom_target: Dict[str, float],
    description: str = "",
    db_path: str = DB_PATH
) -> int:
    conn = get_connection(db_path)
    cur = conn.execute(
        """
        INSERT INTO subjects (subject_name, description, bloom_target_json)
        VALUES (?, ?, ?)
        ON CONFLICT(subject_name) DO UPDATE SET
            description=excluded.description,
            bloom_target_json=excluded.bloom_target_json
        """,
        (subject_name.strip(), description, json.dumps(bloom_target, ensure_ascii=False))
    )
    conn.commit()
    row = conn.execute("SELECT subject_id FROM subjects WHERE subject_name = ?", (subject_name.strip(),)).fetchone()
    conn.close()
    return row["subject_id"]


def save_subject_knowledge_graph(
    subject_id: int,
    concepts: List[Dict[str, Any]],
    edges: List[Dict[str, Any]],
    questions: List[Dict[str, Any]],
    quality_report: Dict[str, Any],
    db_path: str = DB_PATH
) -> None:
    """Lưu toàn bộ đồ thị khái niệm, cạnh, bộ câu hỏi và báo cáo kiểm định của 1 môn."""
    conn = get_connection(db_path)
    cur = conn.cursor()

    # Xóa dữ liệu cũ của môn nếu tái khởi tạo
    cur.execute("DELETE FROM concepts WHERE subject_id = ?", (subject_id,))
    cur.execute("DELETE FROM edges WHERE subject_id = ?", (subject_id,))
    cur.execute("DELETE FROM questions WHERE subject_id = ?", (subject_id,))

    for c in concepts:
        cur.execute(
            """INSERT INTO concepts (concept_id, subject_id, name, description, bloom_required, doc_references_json)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                c["concept_id"], subject_id, c["name"], c.get("description", ""),
                c.get("bloom_required", 2), json.dumps(c.get("doc_references", []), ensure_ascii=False)
            )
        )

    for e in edges:
        cur.execute(
            """INSERT INTO edges (subject_id, source_id, target_id, edge_type, weight)
               VALUES (?, ?, ?, ?, ?)""",
            (subject_id, e["source_id"], e["target_id"], e["edge_type"], e.get("weight", 1.0))
        )

    for q in questions:
        cur.execute(
            """INSERT INTO questions (question_id, subject_id, content, options_json, correct_answer,
                                      explanation, bloom_level, source_snippet, source_page)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                q["question_id"], subject_id, q["content"],
                json.dumps(q["options"], ensure_ascii=False), q["correct_answer"],
                q.get("explanation", ""), q["bloom_level"],
                q.get("source_snippet", ""), str(q.get("source_page", ""))
            )
        )

    cur.execute(
        "UPDATE subjects SET quality_report_json = ? WHERE subject_id = ?",
        (json.dumps(quality_report, ensure_ascii=False), subject_id)
    )
    conn.commit()
    conn.close()