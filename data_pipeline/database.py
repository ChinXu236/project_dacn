import csv
import sqlite3
import json
import os
import hashlib
import math
import mimetypes
import secrets
import uuid
from typing import List, Dict, Optional, Any

DATA_DIR = os.path.dirname(__file__)
DB_PATH = os.environ.get(
    "DACN_DB_PATH", os.path.join(DATA_DIR, "dacn_multisubject.db")
)
UPLOAD_DIR = os.environ.get(
    "DACN_UPLOAD_DIR", os.path.join(DATA_DIR, "uploads")
)
ROOT_DIR = os.path.dirname(DATA_DIR)
SHARE_DATA_DIR = os.path.join(ROOT_DIR, "share_data")
DEFAULT_SUBJECT_NAME = "Quản lý dự án CNTT"
DEFAULT_BLOOM_TARGET = {"1": 0.3, "2": 0.4, "3": 0.3}
ALLOWED_DOCUMENT_EXTENSIONS = {".pdf", ".pptx", ".docx"}
TRAINING_DATA_SCHEMA_VERSION = 1
TRAINING_CONSENT_VERSION = "quiz-training-v1"


def get_connection(db_path: str = DB_PATH) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    return conn


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}


def _ensure_column(
    conn: sqlite3.Connection, table: str, column: str, declaration: str
) -> None:
    if column not in _table_columns(conn, table):
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {declaration}")


def _read_csv(filename: str) -> list[dict[str, str]]:
    path = os.path.join(SHARE_DATA_DIR, filename)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Không tìm thấy dữ liệu mặc định: {path}")
    with open(path, "r", encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def _bloom_from_difficulty(difficulty: str) -> int:
    value = difficulty.casefold()
    if "vận dụng" in value or "phân tích" in value:
        return 3
    if "nhận biết" in value or "ghi nhớ" in value:
        return 1
    return 2


def _seed_default_subject(conn: sqlite3.Connection) -> None:
    subjects = conn.execute("SELECT COUNT(*) AS count FROM subjects").fetchone()["count"]
    if subjects:
        return
    concept_rows = _read_csv("concepts.csv")
    question_rows = _read_csv("questions.csv")
    edge_rows = _read_csv("edges.csv")
    cursor = conn.execute(
        """INSERT INTO subjects (subject_name, description, bloom_target_json)
           VALUES (?, ?, ?)""",
        (
            DEFAULT_SUBJECT_NAME,
            "Môn học mặc định được khởi tạo từ bộ dữ liệu QLDA CNTT hiện có.",
            json.dumps(DEFAULT_BLOOM_TARGET, ensure_ascii=False),
        ),
    )
    if cursor.lastrowid is None:
        raise RuntimeError("Không thể tạo môn học mặc định.")
    subject_id = int(cursor.lastrowid)

    for row in concept_rows:
        references: list[dict[str, str]] = []
        if row.get("slide_file") or row.get("slide_pages"):
            references.append({
                "file": row.get("slide_file", ""),
                "pages": row.get("slide_pages", ""),
                "source_type": "slide",
            })
        if row.get("textbook_file") or row.get("textbook_pages"):
            references.append({
                "file": row.get("textbook_file", ""),
                "pages": row.get("textbook_pages", ""),
                "source_type": "textbook",
            })
        conn.execute(
            """INSERT INTO concepts
               (concept_id, subject_id, name, description, chapter, bloom_required, doc_references_json)
               VALUES (?, ?, ?, ?, ?, 2, ?)""",
            (
                row["concept_id"], subject_id, row.get("concept_name", row["concept_id"]),
                row.get("description", ""), row.get("chapter", ""),
                json.dumps(references, ensure_ascii=False),
            ),
        )

    for row in question_rows:
        options = {
            key.upper(): row.get(f"option_{key}", "")
            for key in ("a", "b", "c", "d")
        }
        difficulty = row.get("difficulty", "Thông hiểu")
        conn.execute(
            """INSERT INTO questions
               (question_id, subject_id, content, options_json, correct_answer, explanation,
                difficulty, bloom_level, source_snippet, source_page)
               VALUES (?, ?, ?, ?, ?, '', ?, ?, '', '')""",
            (
                row["question_id"], subject_id, row.get("question_text", ""),
                json.dumps(options, ensure_ascii=False), row["correct_answer"],
                difficulty, _bloom_from_difficulty(difficulty),
            ),
        )

    for row in edge_rows:
        edge_type = "question_concept" if row["relation"] == "tests" else row["relation"]
        conn.execute(
            """INSERT INTO edges (subject_id, source_id, target_id, edge_type, weight)
               VALUES (?, ?, ?, ?, ?)""",
            (
                subject_id, row["source_id"], row["target_id"], edge_type,
                float(row.get("weight") or 1.0),
            ),
        )


def init_db(db_path: str = DB_PATH) -> None:
    conn = get_connection(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS subjects (
                subject_id INTEGER PRIMARY KEY AUTOINCREMENT,
                subject_name TEXT NOT NULL UNIQUE,
                description TEXT NOT NULL DEFAULT '',
                bloom_target_json TEXT NOT NULL,
                quality_report_json TEXT,
                created_by INTEGER,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS users (
                user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'student',
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS concepts (
                concept_id TEXT NOT NULL,
                subject_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                chapter TEXT NOT NULL DEFAULT '',
                bloom_required INTEGER NOT NULL DEFAULT 2,
                doc_references_json TEXT NOT NULL DEFAULT '[]',
                source_sections_json TEXT NOT NULL DEFAULT '[]',
                source_pages_json TEXT NOT NULL DEFAULT '[]',
                PRIMARY KEY (concept_id, subject_id),
                FOREIGN KEY (subject_id) REFERENCES subjects(subject_id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS edges (
                edge_id INTEGER PRIMARY KEY AUTOINCREMENT,
                subject_id INTEGER NOT NULL,
                source_id TEXT NOT NULL,
                target_id TEXT NOT NULL,
                edge_type TEXT NOT NULL,
                weight REAL NOT NULL DEFAULT 1.0,
                FOREIGN KEY (subject_id) REFERENCES subjects(subject_id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS questions (
                question_id TEXT NOT NULL,
                subject_id INTEGER NOT NULL,
                content TEXT NOT NULL,
                options_json TEXT NOT NULL,
                correct_answer TEXT NOT NULL,
                explanation TEXT NOT NULL DEFAULT '',
                difficulty TEXT NOT NULL DEFAULT 'Thông hiểu',
                bloom_level INTEGER NOT NULL DEFAULT 2,
                source_snippet TEXT NOT NULL DEFAULT '',
                source_page TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (question_id, subject_id),
                FOREIGN KEY (subject_id) REFERENCES subjects(subject_id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS test_sessions (
                session_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                subject_id INTEGER NOT NULL,
                mode TEXT NOT NULL DEFAULT 'quick',
                score REAL,
                question_count INTEGER NOT NULL DEFAULT 0,
                started_at TEXT DEFAULT CURRENT_TIMESTAMP,
                completed_at TEXT,
                FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE SET NULL,
                FOREIGN KEY (subject_id) REFERENCES subjects(subject_id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS responses (
                response_id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                subject_id INTEGER NOT NULL,
                question_id TEXT NOT NULL,
                selected_answer TEXT,
                is_correct INTEGER NOT NULL,
                question_text TEXT NOT NULL DEFAULT '',
                options_json TEXT NOT NULL DEFAULT '{}',
                correct_answer TEXT NOT NULL DEFAULT '',
                bloom_level INTEGER NOT NULL DEFAULT 2,
                source_snippet TEXT NOT NULL DEFAULT '',
                source_page TEXT NOT NULL DEFAULT '',
                FOREIGN KEY (session_id) REFERENCES test_sessions(session_id) ON DELETE CASCADE,
                FOREIGN KEY (subject_id) REFERENCES subjects(subject_id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS gnn_mastery_scores (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                subject_id INTEGER NOT NULL,
                concept_id TEXT NOT NULL,
                mastery_prob REAL NOT NULL,
                status TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES test_sessions(session_id) ON DELETE CASCADE,
                FOREIGN KEY (subject_id) REFERENCES subjects(subject_id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS subject_documents (
                document_id INTEGER PRIMARY KEY AUTOINCREMENT,
                subject_id INTEGER NOT NULL,
                uploaded_by INTEGER,
                filename TEXT NOT NULL,
                storage_key TEXT NOT NULL UNIQUE,
                content_type TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                sha256 TEXT NOT NULL,
                training_consent INTEGER NOT NULL DEFAULT 0,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (subject_id) REFERENCES subjects(subject_id) ON DELETE CASCADE,
                FOREIGN KEY (uploaded_by) REFERENCES users(user_id) ON DELETE SET NULL
            );
            CREATE TABLE IF NOT EXISTS training_submissions (
                submission_id INTEGER PRIMARY KEY AUTOINCREMENT,
                schema_version INTEGER NOT NULL,
                consent_version TEXT NOT NULL,
                subject_fingerprint TEXT NOT NULL,
                concepts_json TEXT NOT NULL,
                edges_json TEXT NOT NULL,
                responses_json TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE INDEX IF NOT EXISTS idx_sessions_user_subject
                ON test_sessions(user_id, subject_id, completed_at);
            CREATE INDEX IF NOT EXISTS idx_responses_session
                ON responses(session_id, subject_id);
            CREATE INDEX IF NOT EXISTS idx_mastery_session
                ON gnn_mastery_scores(session_id, subject_id);
            CREATE INDEX IF NOT EXISTS idx_documents_subject
                ON subject_documents(subject_id, created_at);
            CREATE INDEX IF NOT EXISTS idx_training_submissions_subject
                ON training_submissions(subject_fingerprint, created_at);
            """
        )
        _ensure_column(conn, "concepts", "chapter", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(
            conn, "concepts", "bloom_required", "INTEGER NOT NULL DEFAULT 2"
        )
        _ensure_column(
            conn, "concepts", "doc_references_json", "TEXT NOT NULL DEFAULT '[]'"
        )
        _ensure_column(conn, "concepts", "source_sections_json", "TEXT NOT NULL DEFAULT '[]'")
        _ensure_column(conn, "concepts", "source_pages_json", "TEXT NOT NULL DEFAULT '[]'")
        _ensure_column(
            conn, "questions", "difficulty", "TEXT NOT NULL DEFAULT 'Thông hiểu'"
        )
        _ensure_column(
            conn, "questions", "bloom_level", "INTEGER NOT NULL DEFAULT 2"
        )
        _ensure_column(
            conn, "questions", "source_snippet", "TEXT NOT NULL DEFAULT ''"
        )
        _ensure_column(conn, "questions", "source_page", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(
            conn, "test_sessions", "question_count", "INTEGER NOT NULL DEFAULT 0"
        )
        _ensure_column(conn, "responses", "question_text", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(conn, "responses", "options_json", "TEXT NOT NULL DEFAULT '{}'")
        _ensure_column(conn, "responses", "correct_answer", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(conn, "responses", "bloom_level", "INTEGER NOT NULL DEFAULT 2")
        _ensure_column(conn, "responses", "source_snippet", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(conn, "responses", "source_page", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(conn, "subjects", "created_by", "INTEGER")
        _seed_default_subject(conn)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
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
        return int(cur.lastrowid) if cur.lastrowid is not None else None
    except sqlite3.IntegrityError:
        return None
    finally:
        conn.close()


def authenticate_user(username: str, password: str, db_path: str = DB_PATH) -> Optional[Dict[str, Any]]:
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM users WHERE username = ?", (username.strip(),)
        ).fetchone()
    finally:
        conn.close()
    if row and verify_password(password, row["password_hash"]):
        return dict(row)
    return None


# --- QUẢN LÝ MÔN HỌC ĐỘNG ---
def create_subject(
    subject_name: str,
    bloom_target: Dict[str, float],
    description: str = "",
    db_path: str = DB_PATH,
    created_by: Optional[int] = None,
) -> int:
    conn = get_connection(db_path)
    try:
        cursor = conn.execute(
            """
            INSERT INTO subjects
                (subject_name, description, bloom_target_json, created_by)
            VALUES (?, ?, ?, ?)
            """,
            (
                subject_name.strip(), description,
                json.dumps(bloom_target, ensure_ascii=False), created_by,
            ),
        )
        conn.commit()
        if cursor.lastrowid is None:
            raise RuntimeError("Không thể tạo môn học.")
        return int(cursor.lastrowid)
    finally:
        conn.close()


def delete_subject(subject_id: int, created_by: int, db_path: str = DB_PATH) -> None:
    conn = get_connection(db_path)
    try:
        with conn:
            row = conn.execute(
                "SELECT subject_id FROM subjects WHERE subject_id = ? AND created_by = ?",
                (subject_id, created_by),
            ).fetchone()
            if row is None:
                raise ValueError("Không thể xóa môn học không thuộc tài khoản hiện tại.")
            storage_keys = [
                item["storage_key"]
                for item in conn.execute(
                    "SELECT storage_key FROM subject_documents WHERE subject_id = ?",
                    (subject_id,),
                ).fetchall()
            ]
            conn.execute("DELETE FROM subjects WHERE subject_id = ?", (subject_id,))
        for storage_key in storage_keys:
            path = os.path.abspath(os.path.join(UPLOAD_DIR, storage_key))
            root = os.path.abspath(UPLOAD_DIR)
            if os.path.commonpath([root, path]) == root and os.path.isfile(path):
                os.remove(path)
    finally:
        conn.close()


def _save_subject_documents_in_transaction(
    conn: sqlite3.Connection,
    subject_id: int,
    documents: list[Dict[str, Any]],
    uploaded_by: Optional[int],
    training_consent: bool,
    stored_paths: list[str],
) -> list[Dict[str, Any]]:
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    subject = conn.execute(
        "SELECT created_by FROM subjects WHERE subject_id = ?", (subject_id,)
    ).fetchone()
    if subject is None:
        raise ValueError(f"Môn học {subject_id} không tồn tại.")
    if subject["created_by"] != uploaded_by:
        raise ValueError("Chỉ chủ sở hữu môn học mới được thêm tài liệu.")

    saved: list[Dict[str, Any]] = []
    for document in documents:
        filename = os.path.basename(str(document["filename"]))
        extension = os.path.splitext(filename)[1].lower()
        if extension not in ALLOWED_DOCUMENT_EXTENSIONS:
            raise ValueError(f"Định dạng tài liệu không được hỗ trợ: {extension}")
        content = document["content"]
        if not isinstance(content, bytes):
            raise TypeError("Nội dung tài liệu phải ở dạng bytes.")
        storage_key = f"{uuid.uuid4().hex}{extension}"
        target_path = os.path.abspath(os.path.join(UPLOAD_DIR, storage_key))
        upload_root = os.path.abspath(UPLOAD_DIR)
        if os.path.commonpath([upload_root, target_path]) != upload_root:
            raise ValueError("Đường dẫn lưu tài liệu không hợp lệ.")
        with open(target_path, "xb") as target:
            target.write(content)
        stored_paths.append(target_path)
        sha256 = hashlib.sha256(content).hexdigest()
        content_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
        cursor = conn.execute(
            """INSERT INTO subject_documents
               (subject_id, uploaded_by, filename, storage_key, content_type,
                file_size, sha256, training_consent)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                subject_id, uploaded_by, filename, storage_key, content_type,
                len(content), sha256, int(training_consent),
            ),
        )
        if cursor.lastrowid is None:
            raise RuntimeError("Không thể lưu metadata tài liệu.")
        saved.append({
            "document_id": cursor.lastrowid,
            "subject_id": subject_id,
            "uploaded_by": uploaded_by,
            "filename": filename,
            "content_type": content_type,
            "file_size": len(content),
            "sha256": sha256,
            "training_consent": int(training_consent),
        })
    return saved


def save_subject_knowledge_graph(
    subject_id: int,
    concepts: List[Dict[str, Any]],
    edges: List[Dict[str, Any]],
    questions: List[Dict[str, Any]],
    quality_report: Dict[str, Any],
    db_path: str = DB_PATH,
    user_id: Optional[int] = None,
    documents: Optional[list[Dict[str, Any]]] = None,
    uploaded_by: Optional[int] = None,
    training_consent: bool = False,
) -> None:
    """Lưu toàn bộ đồ thị khái niệm, cạnh, bộ câu hỏi và báo cáo kiểm định của 1 môn."""
    conn = get_connection(db_path)
    stored_paths: list[str] = []
    committed = False
    try:
        with conn:
            subject = conn.execute(
                """SELECT created_by FROM subjects
                   WHERE subject_id = ?
                     AND (created_by IS NULL OR created_by = ? OR ? IS NULL)""",
                (subject_id, user_id, user_id),
            ).fetchone()
            if subject is None:
                raise ValueError(f"Môn học {subject_id} không tồn tại.")
            conn.execute("DELETE FROM concepts WHERE subject_id = ?", (subject_id,))
            conn.execute("DELETE FROM edges WHERE subject_id = ?", (subject_id,))
            conn.execute("DELETE FROM questions WHERE subject_id = ?", (subject_id,))

            for concept in concepts:
                conn.execute(
                    """INSERT INTO concepts
                       (concept_id, subject_id, name, description, chapter,
                        bloom_required, doc_references_json,
                        source_sections_json, source_pages_json)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        concept["concept_id"], subject_id,
                        concept.get("name", concept["concept_id"]),
                        concept.get("description", ""), concept.get("chapter", ""),
                        int(concept.get("bloom_required", 2)),
                        json.dumps(concept.get("doc_references", []), ensure_ascii=False),
                        json.dumps(concept.get("source_sections", []), ensure_ascii=False),
                        json.dumps(concept.get("source_pages", []), ensure_ascii=False),
                    ),
                )

            for edge in edges:
                edge_type = edge.get("edge_type") or edge.get("relation")
                if edge_type == "tests":
                    edge_type = "question_concept"
                conn.execute(
                    """INSERT INTO edges
                       (subject_id, source_id, target_id, edge_type, weight)
                       VALUES (?, ?, ?, ?, ?)""",
                    (
                        subject_id, edge["source_id"], edge["target_id"],
                        edge_type or "question_concept",
                        float(edge.get("weight", 1.0)),
                    ),
                )

            for question in questions:
                options = question.get("options")
                if options is None:
                    options = {
                        key: question.get(f"option_{key.lower()}", "")
                        for key in ("A", "B", "C", "D")
                    }
                conn.execute(
                    """INSERT INTO questions
                       (question_id, subject_id, content, options_json, correct_answer,
                        explanation, difficulty, bloom_level, source_snippet, source_page)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        question["question_id"], subject_id,
                        question.get("content", question.get("question_text", "")),
                        json.dumps(options, ensure_ascii=False),
                        question["correct_answer"], question.get("explanation", ""),
                        question.get(
                            "difficulty",
                            {1: "Nhận biết", 2: "Thông hiểu", 3: "Vận dụng"}.get(
                                int(question.get("bloom_level", 2)), "Thông hiểu"
                            ),
                        ),
                        int(question.get("bloom_level", 2)),
                        question.get("source_snippet", ""),
                        str(question.get("source_page", "")),
                    ),
                )

            updated = conn.execute(
                "UPDATE subjects SET quality_report_json = ? WHERE subject_id = ?",
                (json.dumps(quality_report, ensure_ascii=False), subject_id),
            )
            if updated.rowcount != 1:
                raise ValueError(f"Không tìm thấy môn học {subject_id}.")
            if documents:
                _save_subject_documents_in_transaction(
                    conn,
                    subject_id,
                    documents,
                    uploaded_by,
                    training_consent,
                    stored_paths,
                )
        committed = True
    finally:
        if not committed:
            for path in stored_paths:
                if os.path.isfile(path):
                    os.remove(path)
        conn.close()


def _json_value(value: Optional[str], fallback: Any) -> Any:
    if value is None or value == "":
        return fallback
    return json.loads(value)


def get_subjects(
    user_id: Optional[int] = None,
    db_path: str = DB_PATH,
) -> list[Dict[str, Any]]:
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            """SELECT subject_id, subject_name, description, bloom_target_json,
                      quality_report_json, created_by, created_at
               FROM subjects
               WHERE created_by IS NULL OR created_by = ?
               ORDER BY subject_id""",
            (user_id,),
        ).fetchall()
        return [
            {
                **dict(row),
                "bloom_target": _json_value(row["bloom_target_json"], {}),
                "quality_report": _json_value(row["quality_report_json"], None),
            }
            for row in rows
        ]
    finally:
        conn.close()


def get_subject_bundle(
    subject_id: int,
    user_id: Optional[int] = None,
    db_path: str = DB_PATH,
) -> Dict[str, Any]:
    conn = get_connection(db_path)
    try:
        subject_row = conn.execute(
            """SELECT subject_id, subject_name, description, bloom_target_json,
                      quality_report_json, created_by
               FROM subjects
               WHERE subject_id = ? AND (created_by IS NULL OR created_by = ?)""",
            (subject_id, user_id),
        ).fetchone()
        if subject_row is None:
            raise ValueError(f"Không tìm thấy môn học {subject_id}.")

        concepts: list[Dict[str, Any]] = [
            {
                **dict(row),
                "concept_name": row["name"],
                "doc_references": _json_value(row["doc_references_json"], []),
                "source_sections": _json_value(row["source_sections_json"], []),
                "source_pages": _json_value(row["source_pages_json"], []),
            }
            for row in conn.execute(
                """SELECT concept_id, name, description, chapter, bloom_required,
                          doc_references_json, source_sections_json, source_pages_json
                   FROM concepts WHERE subject_id = ? ORDER BY rowid""",
                (subject_id,),
            ).fetchall()
        ]
        edges: list[Dict[str, Any]] = [
            {
                **dict(row),
                "edge_type": (
                    "question_concept" if row["edge_type"] == "tests"
                    else row["edge_type"]
                ),
                "relation": (
                    "tests" if row["edge_type"] in {"tests", "question_concept"}
                    else row["edge_type"]
                ),
            }
            for row in conn.execute(
                """SELECT source_id, target_id, edge_type, weight
                   FROM edges WHERE subject_id = ? ORDER BY edge_id""",
                (subject_id,),
            ).fetchall()
        ]
        questions: list[Dict[str, Any]] = []
        for row in conn.execute(
            """SELECT question_id, content, options_json, correct_answer,
                      explanation, difficulty, bloom_level, source_snippet, source_page
               FROM questions WHERE subject_id = ? ORDER BY rowid""",
            (subject_id,),
        ).fetchall():
            options = _json_value(row["options_json"], {})
            questions.append({
                **dict(row),
                "question_text": row["content"],
                "options": options,
                **{
                    f"option_{key.lower()}": options.get(key, "")
                    for key in ("A", "B", "C", "D")
                },
            })
        documents = get_subject_documents(
            subject_id, uploaded_by=user_id, db_path=db_path, conn=conn
        )
        return {
            **dict(subject_row),
            "bloom_target": _json_value(subject_row["bloom_target_json"], {}),
            "quality_report": _json_value(subject_row["quality_report_json"], None),
            "concepts": concepts,
            "edges": edges,
            "questions": questions,
            "documents": documents,
        }
    finally:
        conn.close()


def get_subject_documents(
    subject_id: int,
    uploaded_by: Optional[int] = None,
    db_path: str = DB_PATH,
    conn: Optional[sqlite3.Connection] = None,
) -> list[Dict[str, Any]]:
    owned_connection = conn is None
    active_conn = conn or get_connection(db_path)
    try:
        rows = active_conn.execute(
            """SELECT document_id, subject_id, uploaded_by, filename, content_type,
                      file_size, sha256, training_consent, created_at
               FROM subject_documents
               WHERE subject_id = ? AND uploaded_by = ?
               ORDER BY created_at, document_id""",
            (subject_id, uploaded_by),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        if owned_connection:
            active_conn.close()


def get_training_consented_documents(
    subject_id: Optional[int] = None,
    db_path: str = DB_PATH,
) -> list[Dict[str, Any]]:
    conn = get_connection(db_path)
    try:
        if subject_id is None:
            rows = conn.execute(
                """SELECT document_id, subject_id, uploaded_by, filename, content_type,
                          file_size, sha256, created_at
                   FROM subject_documents
                   WHERE training_consent = 1 ORDER BY subject_id, document_id"""
            ).fetchall()
        else:
            rows = conn.execute(
                """SELECT document_id, subject_id, uploaded_by, filename, content_type,
                          file_size, sha256, created_at
                   FROM subject_documents
                   WHERE subject_id = ? AND training_consent = 1
                   ORDER BY document_id""",
                (subject_id,),
            ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def save_subject_documents(
    subject_id: int,
    documents: list[Dict[str, Any]],
    uploaded_by: Optional[int],
    training_consent: bool = False,
    db_path: str = DB_PATH,
) -> list[Dict[str, Any]]:
    conn = get_connection(db_path)
    stored_paths: list[str] = []
    committed = False
    try:
        with conn:
            saved = _save_subject_documents_in_transaction(
                conn,
                subject_id,
                documents,
                uploaded_by,
                training_consent,
                stored_paths,
            )
        committed = True
        return saved
    finally:
        if not committed:
            for path in stored_paths:
                if os.path.isfile(path):
                    os.remove(path)
        conn.close()


def read_subject_document(
    document_id: int,
    subject_id: int,
    user_id: int,
    db_path: str = DB_PATH,
) -> tuple[str, str, bytes]:
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            """SELECT filename, storage_key, content_type
               FROM subject_documents
               WHERE document_id = ? AND subject_id = ? AND uploaded_by = ?""",
            (document_id, subject_id, user_id),
        ).fetchone()
        if row is None:
            raise ValueError("Không tìm thấy tài liệu của môn học này.")
        upload_root = os.path.abspath(UPLOAD_DIR)
        target_path = os.path.abspath(os.path.join(upload_root, row["storage_key"]))
        if os.path.commonpath([upload_root, target_path]) != upload_root:
            raise ValueError("Đường dẫn tài liệu không hợp lệ.")
        with open(target_path, "rb") as source:
            return row["filename"], row["content_type"], source.read()
    finally:
        conn.close()


def update_subject_questions(
    subject_id: int,
    questions: list[Dict[str, Any]],
    db_path: str = DB_PATH,
    user_id: Optional[int] = None,
) -> None:
    conn = get_connection(db_path)
    try:
        with conn:
            subject = conn.execute(
                """SELECT subject_id FROM subjects
                   WHERE subject_id = ?
                     AND (created_by IS NULL OR created_by = ? OR ? IS NULL)""",
                (subject_id, user_id, user_id),
            ).fetchone()
            if subject is None:
                raise ValueError(f"Không tìm thấy môn học {subject_id} cho tài khoản.")
            for question in questions:
                options = question.get("options")
                if options is None:
                    options = {
                        key: question.get(f"option_{key.lower()}", "")
                        for key in ("A", "B", "C", "D")
                    }
                updated = conn.execute(
                    """UPDATE questions SET content = ?, options_json = ?,
                              correct_answer = ?, bloom_level = ?, source_snippet = ?,
                              source_page = ?, difficulty = ?
                       WHERE subject_id = ? AND question_id = ?""",
                    (
                        question.get("content", question.get("question_text", "")),
                        json.dumps(options, ensure_ascii=False),
                        question["correct_answer"], int(question["bloom_level"]),
                        question.get("source_snippet", ""),
                        str(question.get("source_page", "")),
                        question.get(
                            "difficulty",
                            {1: "Nhận biết", 2: "Thông hiểu", 3: "Vận dụng"}.get(
                                int(question["bloom_level"]), "Thông hiểu"
                            ),
                        ),
                        subject_id, question["question_id"],
                    ),
                )
                if updated.rowcount != 1:
                    raise ValueError(
                        f"Câu hỏi {question['question_id']} không tồn tại trong môn {subject_id}."
                    )
    finally:
        conn.close()


def create_test_session(
    user_id: int,
    subject_id: int,
    mode: str,
    question_count: int,
    db_path: str = DB_PATH,
) -> int:
    if mode not in {"quick", "deep"}:
        raise ValueError(f"Chế độ bài thi không hợp lệ: {mode}")
    if question_count < 1:
        raise ValueError("Phiên thi cần có ít nhất một câu hỏi.")
    conn = get_connection(db_path)
    try:
        with conn:
            accessible_subject = conn.execute(
                """SELECT subject_id FROM subjects
                   WHERE subject_id = ?
                     AND (created_by IS NULL OR created_by = ?)""",
                (subject_id, user_id),
            ).fetchone()
            if accessible_subject is None:
                raise ValueError("Môn học không tồn tại hoặc không thuộc tài khoản.")
            cursor = conn.execute(
                """INSERT INTO test_sessions
                   (user_id, subject_id, mode, question_count)
                   VALUES (?, ?, ?, ?)""",
                (user_id, subject_id, mode, question_count),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("Không thể tạo phiên thi.")
            return int(cursor.lastrowid)
    finally:
        conn.close()


def save_responses(
    session_id: int,
    user_id: int,
    subject_id: int,
    details: list[Dict[str, Any]],
    total_questions: int,
    mastery_scores: Dict[str, float],
    db_path: str = DB_PATH,
) -> Dict[str, Any]:
    conn = get_connection(db_path)
    try:
        with conn:
            session = conn.execute(
                """SELECT session_id FROM test_sessions
                   WHERE session_id = ? AND user_id = ? AND subject_id = ?
                     AND completed_at IS NULL""",
                (session_id, user_id, subject_id),
            ).fetchone()
            if session is None:
                raise ValueError("Phiên thi không tồn tại, đã hoàn tất hoặc không thuộc tài khoản.")

            normalized: list[Dict[str, Any]] = []
            seen_questions: set[str] = set()
            for detail in details:
                question_id = str(detail["question_id"])
                if question_id in seen_questions:
                    raise ValueError(f"Câu hỏi {question_id} bị lặp trong bài làm.")
                seen_questions.add(question_id)
                question = conn.execute(
                    """SELECT content, options_json, correct_answer, bloom_level,
                              source_snippet, source_page
                       FROM questions
                       WHERE subject_id = ? AND question_id = ?""",
                    (subject_id, question_id),
                ).fetchone()
                if question is None:
                    raise ValueError(f"Câu hỏi {question_id} không thuộc môn học này.")
                selected = detail.get("chosen")
                if selected not in {"A", "B", "C", "D"}:
                    raise ValueError(f"Đáp án đã chọn không hợp lệ cho {question_id}.")
                normalized.append({
                    "question_id": question_id,
                    "chosen": selected,
                    "correct_answer": question["correct_answer"],
                    "is_correct": selected == question["correct_answer"],
                    "question_text": question["content"],
                    "options": _json_value(question["options_json"], {}),
                    "bloom_level": int(question["bloom_level"]),
                    "source_snippet": question["source_snippet"],
                    "source_page": question["source_page"],
                })
            if not normalized:
                raise ValueError("Không thể lưu bài làm chưa có câu trả lời.")
            if total_questions < len(normalized):
                raise ValueError("Số câu đã trả lời lớn hơn tổng số câu của phiên.")

            correct_count = sum(
                bool(item["is_correct"]) for item in normalized
            )
            score_10 = round(correct_count / len(normalized) * 10, 2)
            for item in normalized:
                conn.execute(
                    """INSERT INTO responses
                       (session_id, subject_id, question_id, selected_answer, is_correct,
                        question_text, options_json, correct_answer, bloom_level,
                        source_snippet, source_page)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        session_id, subject_id, item["question_id"],
                        item["chosen"], int(item["is_correct"]), item["question_text"],
                        json.dumps(item["options"], ensure_ascii=False),
                        item["correct_answer"], item["bloom_level"],
                        item["source_snippet"], item["source_page"],
                    ),
                )
            for concept_id, raw_score in mastery_scores.items():
                score = float(raw_score)
                if not math.isfinite(score):
                    raise ValueError(f"Điểm thành thạo không hợp lệ cho {concept_id}.")
                score = min(1.0, max(0.0, score))
                status = "weak" if score < 0.5 else "moderate" if score < 0.75 else "mastered"
                conn.execute(
                    """INSERT INTO gnn_mastery_scores
                       (session_id, subject_id, concept_id, mastery_prob, status)
                       VALUES (?, ?, ?, ?, ?)""",
                    (session_id, subject_id, concept_id, score, status),
                )
            conn.execute(
                """UPDATE test_sessions
                   SET score = ?, completed_at = CURRENT_TIMESTAMP
                   WHERE session_id = ?""",
                (score_10, session_id),
            )
            return {
                "session_id": session_id,
                "correct_count": correct_count,
                "answered_count": len(normalized),
                "total_questions": total_questions,
                "score_10": score_10,
                "details": normalized,
                "saved_scores": {
                    concept_id: float(score)
                    for concept_id, score in mastery_scores.items()
                },
            }
    finally:
        conn.close()


def save_training_submission(
    concepts: List[Dict[str, Any]],
    edges: List[Dict[str, Any]],
    details: List[Dict[str, Any]],
    consent: bool,
    db_path: str = DB_PATH,
) -> int:
    """Store a consented, de-identified quiz snapshot for offline model training."""
    if not consent:
        raise ValueError("Cần có sự đồng ý trước khi lưu bài làm để huấn luyện.")
    if not concepts or not details:
        raise ValueError("Bài làm cần có khái niệm và câu trả lời.")

    training_concepts: List[Dict[str, Any]] = []
    concept_ids: set[str] = set()
    for concept in concepts:
        concept_id = str(concept.get("concept_id", "")).strip()
        if not concept_id or concept_id in concept_ids:
            raise ValueError("Danh sách khái niệm có ID trống hoặc bị trùng.")
        concept_ids.add(concept_id)
        training_concepts.append({
            "concept_id": concept_id,
            "name": str(concept.get("name") or concept.get("concept_name") or concept_id),
            "description": str(concept.get("description", "")),
            "bloom_required": int(concept.get("bloom_required", 2)),
        })

    training_edges: List[Dict[str, Any]] = []
    for edge in edges:
        raw_type = str(edge.get("relation") or edge.get("edge_type") or "")
        if raw_type in {"tests", "question_concept"}:
            edge_type = "question_concept"
        elif raw_type == "prerequisite":
            edge_type = raw_type
        else:
            continue

        source_id = str(edge.get("source_id", "")).strip()
        target_id = str(edge.get("target_id", "")).strip()
        if not source_id or target_id not in concept_ids:
            continue
        if edge_type == "prerequisite" and source_id not in concept_ids:
            continue
        weight = float(edge.get("weight", 1.0))
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("Trọng số cạnh dùng cho huấn luyện không hợp lệ.")
        training_edges.append({
            "source_id": source_id,
            "target_id": target_id,
            "edge_type": edge_type,
            "weight": weight,
        })

    training_responses: List[Dict[str, Any]] = []
    seen_question_ids: set[str] = set()
    for detail in details:
        question_id = str(detail.get("question_id", "")).strip()
        if not question_id or question_id in seen_question_ids:
            raise ValueError("Danh sách câu trả lời có ID trống hoặc bị trùng.")
        seen_question_ids.add(question_id)
        training_responses.append({
            "question_id": question_id,
            "is_correct": bool(detail.get("is_correct")),
        })

    graph_json = json.dumps(
        {"concepts": training_concepts, "edges": training_edges},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    subject_fingerprint = hashlib.sha256(graph_json.encode("utf-8")).hexdigest()
    concepts_json = json.dumps(training_concepts, ensure_ascii=False)
    edges_json = json.dumps(training_edges, ensure_ascii=False)
    responses_json = json.dumps(training_responses, ensure_ascii=False)

    conn = get_connection(db_path)
    try:
        with conn:
            cursor = conn.execute(
                """INSERT INTO training_submissions
                   (schema_version, consent_version, subject_fingerprint,
                    concepts_json, edges_json, responses_json)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    TRAINING_DATA_SCHEMA_VERSION,
                    TRAINING_CONSENT_VERSION,
                    subject_fingerprint,
                    concepts_json,
                    edges_json,
                    responses_json,
                ),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("Không thể lưu dữ liệu huấn luyện.")
            return int(cursor.lastrowid)
    finally:
        conn.close()


def get_training_submissions(
    db_path: str = DB_PATH,
) -> List[Dict[str, Any]]:
    """Read consented training snapshots in their stored structured form."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            """SELECT submission_id, schema_version, consent_version,
                      subject_fingerprint, concepts_json, edges_json,
                      responses_json, created_at
               FROM training_submissions
               ORDER BY submission_id"""
        ).fetchall()
        return [
            {
                "submission_id": int(row["submission_id"]),
                "schema_version": int(row["schema_version"]),
                "consent_version": row["consent_version"],
                "subject_fingerprint": row["subject_fingerprint"],
                "concepts": json.loads(row["concepts_json"]),
                "edges": json.loads(row["edges_json"]),
                "responses": json.loads(row["responses_json"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]
    finally:
        conn.close()


def get_history(
    user_id: int,
    subject_id: int,
    db_path: str = DB_PATH,
) -> list[Dict[str, Any]]:
    conn = get_connection(db_path)
    try:
        sessions = conn.execute(
            """SELECT session_id, mode, score, question_count, started_at, completed_at
               FROM test_sessions
               WHERE user_id = ? AND subject_id = ? AND completed_at IS NOT NULL
               ORDER BY completed_at DESC, session_id DESC""",
            (user_id, subject_id),
        ).fetchall()
        history: list[Dict[str, Any]] = []
        for session in sessions:
            session_id = int(session["session_id"])
            answers = conn.execute(
                """SELECT question_id, selected_answer, is_correct, question_text,
                          options_json, correct_answer, bloom_level, source_snippet, source_page
                   FROM responses WHERE session_id = ? AND subject_id = ?
                   ORDER BY response_id""",
                (session_id, subject_id),
            ).fetchall()
            scores = conn.execute(
                """SELECT concept_id, mastery_prob FROM gnn_mastery_scores
                   WHERE session_id = ? AND subject_id = ?""",
                (session_id, subject_id),
            ).fetchall()
            details: list[Dict[str, Any]] = [
                {
                    "question_id": row["question_id"],
                    "chosen": row["selected_answer"],
                    "is_correct": bool(row["is_correct"]),
                    "question_text": row["question_text"],
                    "options": _json_value(row["options_json"], {}),
                    "correct_answer": row["correct_answer"],
                    "bloom_level": int(row["bloom_level"]),
                    "source_snippet": row["source_snippet"],
                    "source_page": row["source_page"],
                }
                for row in answers
            ]
            correct_count = sum(bool(item["is_correct"]) for item in details)
            history.append({
                "session_id": session_id,
                "subject_id": subject_id,
                "mode": session["mode"],
                "submitted_at": session["completed_at"],
                "started_at": session["started_at"],
                "correct_count": correct_count,
                "answered_count": len(details),
                "total_questions": int(session["question_count"] or len(details)),
                "score_10": float(session["score"] or 0.0),
                "saved_scores": {
                    row["concept_id"]: float(row["mastery_prob"]) for row in scores
                },
                "details": details,
            })
        return history
    finally:
        conn.close()
