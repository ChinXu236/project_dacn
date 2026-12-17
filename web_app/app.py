import os
import random
import sqlite3
import sys
import tempfile
from typing import Any, cast

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import data_pipeline.database as db
from web_app.graph_viz import (
    build_knowledge_graph_html,
    generate_concept_explanations,
    generate_reinforcement_explanations,
)
from web_app.mock_ai import (
    build_demo_user_answers,
    run_gnn_diagnosis,
)
from web_app.subject_management import (
    option_map as _option_map,
    render_subject_management_tab,
)

st.set_page_config(page_title="Nền Tảng Hỗ Trợ Học Tập", layout="wide")

Question = dict[str, Any]
Concept = dict[str, Any]
Edge = dict[str, Any]
Subject = dict[str, Any]
GradeDetail = dict[str, Any]
HistoryRecord = dict[str, Any]
User = dict[str, Any]


@st.cache_resource
def _initialize_database(database_path: str) -> None:
    db.init_db(database_path)


def _init_state() -> None:
    _initialize_database(db.DB_PATH)
    defaults: dict[str, Any] = {
        "subjects": {},
        "active_subject_id": 1,
        "user": None,
        "local_history": [],
        "guest_subjects": {},
        "subject_overrides": {},
        "quiz_questions": [],
        "quiz_option_orders": {},
        "session_id": None,
        "grade_result": None,
        "answered_count": 0,
        "mastery_scores": None,
        "loaded_history_details": None,
        "loaded_history_total_q": 0,
        "limit_per_concept": 1,
        "training_data_saved": False,
        "training_save_error": None,
        "preview_pdf_path": None,
        "document_view_open": False,
        "document_view_selection": None,
        "quality_subject_id": None,
        "scroll_to_top_after_grade": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    user = cast(User | None, st.session_state.user)
    user_id = int(user["user_id"]) if user else None
    subjects = {
        int(item["subject_id"]): db.get_subject_bundle(
            int(item["subject_id"]), user_id=user_id
        )
        for item in db.get_subjects(user_id=user_id)
    }
    subjects.update(cast(dict[int, Subject], st.session_state.guest_subjects))
    user_scope = str(user_id) if user_id is not None else "guest"
    overrides = cast(
        dict[str, dict[int, Subject]], st.session_state.subject_overrides
    )
    subjects.update(overrides.get(user_scope, {}))
    st.session_state.subjects = subjects
    if not subjects:
        raise RuntimeError("Không có môn học khả dụng trong cơ sở dữ liệu.")
    if st.session_state.active_subject_id not in subjects:
        st.session_state.active_subject_id = next(iter(subjects))


_init_state()


def _active_subject() -> Subject:
    subjects = cast(dict[int, Subject], st.session_state.subjects)
    subject_id = int(st.session_state.active_subject_id)
    return subjects.get(subject_id, subjects[1])


def _reset_quiz() -> None:
    questions = cast(list[Question], st.session_state.quiz_questions)
    for question in questions:
        st.session_state.pop(f"radio_{question['question_id']}", None)
    st.session_state.quiz_questions = []
    st.session_state.quiz_option_orders = {}
    st.session_state.session_id = None
    st.session_state.grade_result = None
    st.session_state.answered_count = 0
    st.session_state.mastery_scores = None
    st.session_state.loaded_history_details = None
    st.session_state.loaded_history_total_q = 0
    st.session_state.training_data_saved = False
    st.session_state.training_save_error = None
    st.session_state.pop("save_quiz_for_training", None)
    st.session_state.scroll_to_top_after_grade = False


def _question_edges(subject: Subject) -> list[Edge]:
    edges = cast(list[Edge], subject["edges"])
    return [
        edge for edge in edges
        if edge.get("relation", edge.get("edge_type")) in {"tests", "question_concept"}
    ]


def _select_questions(subject: Subject, per_concept: int) -> list[Question]:
    questions = cast(list[Question], subject["questions"])
    concepts = cast(list[Concept], subject["concepts"])
    by_id: dict[str, Question] = {question["question_id"]: question for question in questions}
    selected_ids: set[str] = set()
    for concept in concepts:
        linked_ids = [
            edge["source_id"] for edge in _question_edges(subject)
            if edge["target_id"] == concept["concept_id"] and edge["source_id"] in by_id
        ]
        unique_ids = list(dict.fromkeys(linked_ids))
        random.shuffle(unique_ids)
        available_ids = [question_id for question_id in unique_ids if question_id not in selected_ids]
        selected_ids.update(available_ids[:per_concept])

    target_count = min(len(by_id), len(concepts) * per_concept)
    if len(selected_ids) < target_count:
        remaining_ids = [question_id for question_id in by_id if question_id not in selected_ids]
        random.shuffle(remaining_ids)
        selected_ids.update(remaining_ids[:target_count - len(selected_ids)])
    selected = [dict(by_id[question_id]) for question_id in selected_ids]
    random.shuffle(selected)
    return selected


def _select_route_questions(
    subject: Subject,
    weak_concepts: list[Concept],
    mastery_scores: dict[str, float],
    details: list[GradeDetail],
) -> list[Question]:
    questions = cast(list[Question], subject["questions"])
    edges = cast(list[Edge], subject["edges"])
    by_id = {str(question["question_id"]): question for question in questions}
    questions_by_concept: dict[str, list[str]] = {}
    prerequisites: dict[str, list[str]] = {}
    descendants: dict[str, list[str]] = {}
    prerequisite_weights: dict[tuple[str, str], float] = {}
    question_weights: dict[tuple[str, str], float] = {}

    for edge in edges:
        edge_type = str(edge.get("relation", edge.get("edge_type", "")))
        source = str(edge.get("source_id", ""))
        target = str(edge.get("target_id", ""))
        weight = max(0.0, float(edge.get("weight", 1.0)))
        if edge_type in {"tests", "question_concept"}:
            questions_by_concept.setdefault(target, []).append(source)
            question_weights[(source, target)] = weight
        elif edge_type == "prerequisite":
            prerequisites.setdefault(target, []).append(source)
            descendants.setdefault(source, []).append(target)
            prerequisite_weights[(source, target)] = weight

    weak_ids = [
        str(concept["concept_id"])
        for concept in weak_concepts
        if float(mastery_scores.get(str(concept["concept_id"]), 0.5)) < 0.75
    ]
    priority_coefficients: dict[str, float] = {}
    for concept_id in weak_ids:
        base_coefficient = 1.0 + (0.75 - float(mastery_scores.get(concept_id, 0.5)))
        priority_coefficients[concept_id] = max(
            priority_coefficients.get(concept_id, 0.0),
            base_coefficient,
        )

        pending = [
            (prereq, base_coefficient * 0.8 * prerequisite_weights.get((prereq, concept_id), 1.0))
            for prereq in prerequisites.get(concept_id, [])
        ]
        visited: dict[str, float] = {}
        while pending:
            related_id, coefficient = pending.pop(0)
            if coefficient <= visited.get(related_id, 0.0):
                continue
            visited[related_id] = coefficient
            priority_coefficients[related_id] = max(
                priority_coefficients.get(related_id, 0.0),
                coefficient,
            )
            pending.extend(
                (
                    prereq,
                    coefficient * 0.8 * prerequisite_weights.get((prereq, related_id), 1.0),
                )
                for prereq in prerequisites.get(related_id, [])
            )

        pending = [
            (
                descendant,
                base_coefficient
                * 0.5
                * prerequisite_weights.get((concept_id, descendant), 1.0),
            )
            for descendant in descendants.get(concept_id, [])
        ]
        visited: dict[str, float] = {}
        while pending:
            descendant, coefficient = pending.pop(0)
            if coefficient <= visited.get(descendant, 0.0) or descendant == concept_id:
                continue
            visited[descendant] = coefficient
            priority_coefficients[descendant] = max(
                priority_coefficients.get(descendant, 0.0),
                coefficient,
            )
            pending.extend(
                (
                    next_id,
                    coefficient
                    * 0.5
                    * prerequisite_weights.get((descendant, next_id), 1.0),
                )
                for next_id in descendants.get(descendant, [])
            )

    wrong_ids = [
        str(detail["question_id"])
        for detail in details
        if detail.get("is_correct") is False
    ]
    wrong_set = set(wrong_ids)
    question_coefficients = {
        question_id: max(
            (
                priority_coefficients.get(concept_id, 0.0)
                * question_weights.get((question_id, concept_id), 1.0)
                for concept_id, linked_ids in questions_by_concept.items()
                if question_id in linked_ids
            ),
            default=0.0,
        )
        for question_id in by_id
    }
    ranked_ids = sorted(
        by_id,
        key=lambda question_id: (
            question_id not in wrong_set,
            -question_coefficients[question_id],
            random.random(),
        ),
    )
    target_count = min(30, len(ranked_ids), max(10, len(priority_coefficients)))
    selected_ids = ranked_ids[:target_count]

    return [dict(by_id[question_id]) for question_id in selected_ids]


def _load_new_quiz(per_concept: int) -> None:
    subject: Subject = _active_subject()
    _reset_quiz()
    questions = _select_questions(subject, per_concept)
    st.session_state.quiz_questions = questions
    st.session_state.quiz_option_orders = {
        question["question_id"]: random.sample(["A", "B", "C", "D"], k=4)
        for question in questions
    }
    st.session_state.limit_per_concept = per_concept
    user = cast(User | None, st.session_state.user)
    if user and int(subject["subject_id"]) > 0:
        st.session_state.session_id = None
    else:
        st.session_state.session_id = random.randint(1, 2**31 - 1)


def _start_if_needed(per_concept: int) -> None:
    if not st.session_state.quiz_questions:
        _load_new_quiz(per_concept)


def _make_grade_details(
    questions: list[Question], answers: dict[str, str]
) -> list[GradeDetail]:
    details: list[GradeDetail] = []
    for question in questions:
        question_id = question["question_id"]
        if question_id not in answers:
            continue
        details.append({
            "question_id": question_id,
            "chosen": answers[question_id],
            "correct_answer": question.get("correct_answer", ""),
            "is_correct": answers[question_id] == question.get("correct_answer"),
        })
    return details


def _history_for_user_and_subject() -> list[HistoryRecord]:
    user = cast(User | None, st.session_state.user)
    subject_id = int(st.session_state.active_subject_id)
    if user:
        return (
            db.get_history(int(user["user_id"]), subject_id)
            if subject_id > 0 else []
        )
    records = cast(list[HistoryRecord], st.session_state.local_history)
    return list(reversed([
        record for record in records
        if record["subject_id"] == subject_id and record["user_id"] is None
    ]))


def _cumulative_grade_details(
    current_details: list[GradeDetail],
) -> list[GradeDetail]:
    previous_details = [
        detail
        for record in _history_for_user_and_subject()
        for detail in cast(list[GradeDetail], record.get("details", []))
    ]
    return previous_details + current_details


def _record_result(
    subject: Subject,
    details: list[GradeDetail],
    scores: dict[str, float],
    total_questions: int,
) -> HistoryRecord:
    user = cast(User | None, st.session_state.user)
    if user and int(subject["subject_id"]) > 0:
        session_id = st.session_state.session_id
        if session_id is None:
            session_id = db.create_test_session(
                user_id=int(user["user_id"]),
                subject_id=int(subject["subject_id"]),
                mode=(
                    "quick"
                    if st.session_state.limit_per_concept == 1 else "deep"
                ),
                question_count=total_questions,
            )
            st.session_state.session_id = session_id
        return db.save_responses(
            session_id=int(session_id),
            user_id=int(user["user_id"]),
            subject_id=int(subject["subject_id"]),
            details=details,
            total_questions=total_questions,
            mastery_scores=scores,
        )

    record: HistoryRecord = {
        "user_id": None,
        "subject_id": subject["subject_id"],
        "session_id": int(st.session_state.session_id),
        "submitted_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "correct_count": sum(bool(item["is_correct"]) for item in details),
        "answered_count": len(details),
        "total_questions": total_questions,
        "score_10": round(
            sum(bool(item["is_correct"]) for item in details) / max(1, len(details)) * 10,
            2,
        ),
        "saved_scores": scores,
        "details": details,
    }
    cast(list[HistoryRecord], st.session_state.local_history).append(record)
    return record


def _render_account_dropdown() -> None:
    user = cast(User | None, st.session_state.user)
    if user:
        with st.popover(f"{user['username']}"):
            st.caption("Tài khoản đã đăng nhập")
            if st.button("Đăng xuất", use_container_width=True, key="account_logout"):
                st.session_state.user = None
                _reset_quiz()
                st.rerun()
    else:
        with st.popover("Guest"):
            mode = st.radio(
                "Chế độ",
                ["Dùng thử (Guest)", "Đăng nhập", "Đăng ký"],
                horizontal=False,
                key="account_dropdown_mode",
            )
            if mode == "Dùng thử (Guest)":
                st.caption("Lịch sử Guest chỉ tồn tại trong phiên trình duyệt hiện tại.")
                return

            with st.form("account_dropdown_form"):
                username = st.text_input("Tên đăng nhập")
                password = st.text_input("Mật khẩu", type="password")
                submitted = st.form_submit_button(mode)
            if not submitted:
                return
            if not username.strip() or not password:
                st.error("Vui lòng nhập tên đăng nhập và mật khẩu.")
                return

            if mode == "Đăng ký":
                user_id = db.register_user(username.strip(), password)
                if user_id is None:
                    st.error("Tên đăng nhập đã tồn tại.")
                    return
                st.session_state.user = {
                    "user_id": user_id,
                    "username": username.strip(),
                    "role": "student",
                }
                _reset_quiz()
                st.success("Tạo tài khoản thành công.")
                st.rerun()

            account = db.authenticate_user(username.strip(), password)
            if account:
                st.session_state.user = {
                    "user_id": account["user_id"],
                    "username": username.strip(),
                    "role": account["role"],
                }
                _reset_quiz()
                st.rerun()
            st.error("Tên đăng nhập hoặc mật khẩu không đúng.")


def _render_pdf_preview(path: str, height: int = 560) -> None:
    if hasattr(st, "pdf"):
        st.pdf(path, height=height)
        return
    try:
        import fitz  # type: ignore[import-untyped]

        fitz_module = cast(Any, fitz)
        with fitz_module.open(path) as document:
            page_count = int(document.page_count)
            if not page_count:
                st.warning("Tệp PDF không có trang để hiển thị.")
                return
            page_number = int(st.number_input(
                f"Chọn trang (tổng {page_count})",
                min_value=1,
                max_value=page_count,
                value=1,
                key=f"pdf_page_{os.path.basename(path)}",
            ))
            st.image(document[page_number - 1].get_pixmap(dpi=130).tobytes("png"))
    except (OSError, RuntimeError) as error:
        st.warning(f"Không thể xem trước PDF: {error}")


_account_spacer, account_column = st.columns([9, 3], vertical_alignment="center")
with account_column:
    _render_account_dropdown()


with st.sidebar:
    st.title("Nền Tảng Hỗ Trợ Học Tập")
    st.divider()
    st.markdown("### Môn học")
    subjects = cast(dict[int, Subject], st.session_state.subjects)
    subject_ids: list[int] = list(subjects)
    subject_labels = {
        subject_id: subjects[subject_id]["subject_name"]
        for subject_id in subject_ids
    }
    if st.session_state.get("subject_selector") not in subject_ids:
        st.session_state.subject_selector = int(st.session_state.active_subject_id)
    active_id = int(st.selectbox(
        "Môn học đang hoạt động",
        subject_ids,
        format_func=lambda value: subject_labels[value],
        index=subject_ids.index(st.session_state.active_subject_id)
        if st.session_state.active_subject_id in subject_ids else 0,
        key="subject_selector",
    ))
    if active_id != st.session_state.active_subject_id:
        st.session_state.active_subject_id = active_id
        st.session_state.preview_pdf_path = None
        st.session_state.document_view_open = False
        st.session_state.document_view_selection = None
        _reset_quiz()
        st.rerun()

    subject = _active_subject()
    subject_docs = cast(list[dict[str, Any]], subject.get("documents", []))
    default_pdf_paths: list[str] = []
    if not subject_docs and subject["subject_id"] == 1:
        doc_dir = os.path.join(ROOT_DIR, "docs")
        default_pdf_paths = [
            os.path.join(doc_dir, filename)
            for filename in sorted(os.listdir(doc_dir))
            if filename.lower().endswith(".pdf")
        ] if os.path.isdir(doc_dir) else []
    has_documents = bool(subject_docs or default_pdf_paths)
    if st.button(
        "Xem tài liệu",
        use_container_width=True,
        disabled=not has_documents,
        key="open_document_view",
    ):
        st.session_state.document_view_open = True
        st.session_state.document_view_selection = 0
        st.rerun()
    if not has_documents:
        st.caption("Môn học này chưa có tài liệu.")

    st.divider()
    st.markdown("### Cấu hình bài kiểm tra")
    available_questions = len(cast(list[Question], subject["questions"]))
    available_concepts = len(cast(list[Concept], subject["concepts"]))
    quiz_mode = int(st.radio(
        "Quy mô đề",
        [1, 2],
        format_func=lambda value: (
            f"Chẩn đoán nhanh ({min(available_questions, available_concepts)} câu)"
            if value == 1 else
            f"Đánh giá chuyên sâu ({min(available_questions, available_concepts * 2)} câu)"
        ),
        index=0 if st.session_state.limit_per_concept == 1 else 1,
    ))
    st.caption(f"{len(subject['concepts'])} khái niệm · {len(subject['questions'])} câu có sẵn")
    if st.button("Tạo đề mới", type="primary", use_container_width=True):
        st.session_state["main_tabs"] = "1. Kiểm tra Chẩn đoán"
        _load_new_quiz(quiz_mode)
        st.rerun()
    if st.button("Chạy Demo nhanh (Điền sẵn bài mẫu)", use_container_width=True):
        st.session_state["main_tabs"] = "1. Kiểm tra Chẩn đoán"
        _load_new_quiz(quiz_mode)
        quiz_questions = cast(list[Question], st.session_state.quiz_questions)
        answers = build_demo_user_answers(
            quiz_questions, cast(list[Edge], subject["edges"])
        )
        details = _make_grade_details(quiz_questions, answers)
        try:
            scores = run_gnn_diagnosis(
                _cumulative_grade_details(details),
                subject["concepts"],
                subject["edges"],
            )
        except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
            st.error(f"Không thể chạy chẩn đoán GNN: {error}")
        else:
            _record_result(subject, details, scores, len(quiz_questions))
            st.session_state.grade_result = {
                "correct_count": sum(item["is_correct"] for item in details),
                "details": details,
            }
            st.session_state.answered_count = len(answers)
            st.session_state.mastery_scores = scores
            st.session_state.loaded_history_details = None
            st.session_state.scroll_to_top_after_grade = True
            st.rerun()

    st.divider()
    st.markdown("### Chú thích bản đồ")
    st.markdown("🔴 **Đỏ (< 50%):** Lỗ hổng kiến thức")
    st.markdown("🟠 **Cam (50–74%):** Cần củng cố")
    st.markdown("🟢 **Xanh (≥ 75%):** Đã nắm vững")


subject = _active_subject()
if bool(st.session_state.document_view_open):
    st.header(f"Tài liệu môn học — {subject['subject_name']}")

    subject_docs = cast(list[dict[str, Any]], subject.get("documents", []))
    default_pdf_paths: list[str] = []
    if not subject_docs and subject["subject_id"] == 1:
        doc_dir = os.path.join(ROOT_DIR, "docs")
        default_pdf_paths = [
            os.path.join(doc_dir, filename)
            for filename in sorted(os.listdir(doc_dir))
            if filename.lower().endswith(".pdf")
        ] if os.path.isdir(doc_dir) else []

    if subject_docs:
        filenames = [str(document["filename"]) for document in subject_docs]
        selected_index = int(st.session_state.document_view_selection or 0)
        selected_index = min(selected_index, len(subject_docs) - 1)

        selector_col, download_col, back_col = st.columns([6, 2, 1])
        with selector_col:
            selected_index = int(st.selectbox(
                "Chọn tài liệu",
                range(len(subject_docs)),
                index=selected_index,
                format_func=lambda index: filenames[int(index)],
                key="document_view_subject_selector",
            ))
        st.session_state.document_view_selection = selected_index
        document = subject_docs[selected_index]
        filename = filenames[selected_index]

        document_content: bytes | None = None
        if "content" in document:
            document_content = cast(bytes, document["content"])
        else:
            user = cast(User | None, st.session_state.user)
            if user:
                try:
                    _, _, document_content = db.read_subject_document(
                        int(document["document_id"]),
                        int(subject["subject_id"]),
                        int(user["user_id"]),
                    )
                except (OSError, RuntimeError, sqlite3.Error, KeyError, TypeError, ValueError):
                    document_content = None

        with download_col:
            if document_content is not None:
                st.download_button(
                    "Tải tài liệu",
                    document_content,
                    file_name=filename,
                    use_container_width=True,
                    key="document_view_download",
                )
            else:
                st.caption("Không thể tải tài liệu.")
        with back_col:
            if st.button("Quay lại", use_container_width=True, key="document_view_back"):
                st.session_state.document_view_open = False
                st.session_state.document_view_selection = None
                st.rerun()

        if filename.lower().endswith(".pdf") and document_content is not None:
            preview_path = os.path.join(
                tempfile.gettempdir(),
                f"project_dacn_subject_{int(subject['subject_id'])}_{selected_index}.pdf",
            )
            with open(preview_path, "wb") as preview_file:
                preview_file.write(document_content)
            st.session_state.preview_pdf_path = preview_path
            _render_pdf_preview(preview_path)
        elif document_content is not None:
            st.info("Tài liệu này không hỗ trợ xem trực tiếp. Hãy sử dụng nút Tải tài liệu.")
        else:
            st.info("Đăng nhập bằng tài khoản sở hữu môn học để xem tài liệu đã lưu.")
    elif default_pdf_paths:
        selected_index = int(st.session_state.document_view_selection or 0)
        selected_index = min(selected_index, len(default_pdf_paths) - 1)

        selector_col, download_col, back_col = st.columns([6, 2, 1])
        with selector_col:
            selected_index = int(st.selectbox(
                "Chọn tài liệu",
                range(len(default_pdf_paths)),
                index=selected_index,
                format_func=lambda index: os.path.basename(default_pdf_paths[int(index)]),
                key="document_view_default_selector",
            ))
        st.session_state.document_view_selection = selected_index
        selected_path = default_pdf_paths[selected_index]

        with download_col:
            with open(selected_path, "rb") as source:
                st.download_button(
                    "Tải tài liệu",
                    source.read(),
                    file_name=os.path.basename(selected_path),
                    use_container_width=True,
                    key="document_view_default_download",
                )
        with back_col:
            if st.button("Quay lại", use_container_width=True, key="document_view_default_back"):
                st.session_state.document_view_open = False
                st.session_state.document_view_selection = None
                st.rerun()

        st.session_state.preview_pdf_path = selected_path
        _render_pdf_preview(selected_path)
    else:
        if st.button("Quay lại", key="document_view_empty_back"):
            st.session_state.document_view_open = False
            st.rerun()
        st.info("Môn học này chưa có tài liệu.")

    st.stop()

st.header(f"Chẩn đoán lỗ hổng kiến thức — {subject['subject_name']}")

tabs = st.tabs([
    "1. Kiểm tra Chẩn đoán",
    "2. Bản đồ Tri thức",
    "3. Lộ trình Ôn tập",
    "4. Lịch sử Học tập",
    "5. Khởi tạo Môn học và bổ sung tài liệu",
], key="main_tabs", on_change="rerun")
if st.session_state.scroll_to_top_after_grade:
    components.html(
        """
        <script>
        const main = window.parent.document.querySelector('[data-testid="stMain"]');
        if (main) main.scrollTo({ top: 0, behavior: 'smooth' });
        </script>
        """,
        height=0,
    )
    st.session_state.scroll_to_top_after_grade = False

tab_quiz, tab_graph, tab_route, tab_history, tab_create = tabs

with tab_quiz:
    _start_if_needed(quiz_mode)
    questions = cast(list[Question], st.session_state.quiz_questions)
    if not questions:
        st.warning("Môn học chưa có câu hỏi. Hãy tải học liệu ở tab Khởi tạo Môn học.")
    else:
        st.info(
            f"Đề hiện có **{len(questions)} câu**. Câu trả lời được đảo thứ tự hiển thị; "
            "đáp án gốc không thay đổi."
        )
        grade_details: dict[str, GradeDetail] = {
            detail["question_id"]: detail
            for detail in cast(
                dict[str, Any], st.session_state.grade_result or {}
            ).get("details", [])
        }
        if st.session_state.grade_result:
            grade_summary = cast(dict[str, Any], st.session_state.grade_result)
            st.success(
                f"Đúng **{grade_summary['correct_count']}** / **{len(questions)}** câu; "
                f"đã trả lời **{st.session_state.answered_count}** câu."
            )
            if st.session_state.training_data_saved:
                st.caption(
                    "Bài làm đã được lưu, không gắn với tài khoản, để huấn luyện AI "
                    "theo lựa chọn của bạn."
                )
            if st.session_state.training_save_error:
                st.error(
                    f"Không thể lưu dữ liệu huấn luyện: "
                    f"{st.session_state.training_save_error}"
                )
        with st.form("diagnostic_quiz_form"):
            user_answers: dict[str, str] = {}
            for index, question in enumerate(questions, start=1):
                question_id = question["question_id"]
                option_orders = cast(dict[str, list[str]], st.session_state.quiz_option_orders)
                order = option_orders.setdefault(
                    question_id, random.sample(["A", "B", "C", "D"], k=4)
                )
                options = _option_map(question)
                shown_to_original: dict[str, str] = dict(zip(("A", "B", "C", "D"), order))
                original_to_shown: dict[str, str] = {
                    original: shown for shown, original in shown_to_original.items()
                }
                answer_detail: GradeDetail | None = grade_details.get(question_id)
                correct_key = str(question.get("correct_answer", "")).upper()
                graded = st.session_state.grade_result is not None
                bloom = question.get("bloom_level", "—")
                question_status = ""
                if graded:
                    if answer_detail:
                        question_status = (
                            "✅ "
                            if answer_detail.get("is_correct")
                            else "❌ "
                        )
                    else:
                        question_status = "⚪ "
                st.markdown(
                    f"**{question_status}Câu {index} ({question_id} · Bloom {bloom}):** "
                    f"{question.get('content', question.get('question_text', ''))}"
                )

                def format_quiz_option(
                    shown: str,
                    mapping: dict[str, str] = shown_to_original,
                    option_map: dict[str, str] = options,
                    correct: str = correct_key,
                    detail: GradeDetail | None = answer_detail,
                    is_graded: bool = graded,
                ) -> str:
                    original = mapping[shown]
                    marker = ""
                    if is_graded and original == correct:
                        marker = "✅ "
                    elif (
                        is_graded
                        and detail
                        and original == str(detail.get("chosen", "")).upper()
                    ):
                        marker = "❌ "
                    return f"{marker}{shown}. {option_map.get(original, '')}"

                selected = st.radio(
                    f"Chọn đáp án {question_id}",
                    ["A", "B", "C", "D"],
                    format_func=format_quiz_option,
                    index=(
                        ["A", "B", "C", "D"].index(original_to_shown[answer_detail["chosen"]])
                        if answer_detail and answer_detail.get("chosen") in original_to_shown else None
                    ),
                    key=f"radio_{question_id}",
                    disabled=st.session_state.grade_result is not None,
                    label_visibility="collapsed",
                )
                if selected:
                    user_answers[question_id] = shown_to_original[selected]
                st.divider()
            save_for_training = st.checkbox(
                "Đồng ý lưu bài làm không gắn với tài khoản để huấn luyện/cải thiện AI (tùy chọn)",
                help=(
                    "Chỉ lưu đồ thị khái niệm và trạng thái đúng/sai; không lưu "
                    "tài khoản hoặc phương án cụ thể bạn đã chọn."
                ),
                disabled=st.session_state.grade_result is not None,
                key="save_quiz_for_training",
            )
            submitted = st.form_submit_button(
                "Nộp bài & Phân tích",
                type="primary",
                disabled=st.session_state.grade_result is not None,
            )
        if submitted:
            minimum: int = min(10, len(questions))
            if len(user_answers) < minimum:
                st.warning(f"Hãy trả lời tối thiểu {minimum} câu trước khi nộp.")
            else:
                details = _make_grade_details(questions, user_answers)
                if save_for_training and not st.session_state.training_data_saved:
                    try:
                        db.save_training_submission(
                            subject["concepts"],
                            subject["edges"],
                            details,
                            consent=True,
                        )
                    except (
                        KeyError, RuntimeError, TypeError, ValueError, sqlite3.Error,
                    ) as error:
                        st.session_state.training_save_error = str(error)
                    else:
                        st.session_state.training_data_saved = True
                        st.session_state.training_save_error = None
                try:
                    scores = run_gnn_diagnosis(
                        _cumulative_grade_details(details),
                        subject["concepts"],
                        subject["edges"],
                    )
                except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
                    st.error(f"Không thể chạy chẩn đoán GNN: {error}")
                    if st.session_state.training_save_error:
                        st.error(
                            f"Không thể lưu dữ liệu huấn luyện: "
                            f"{st.session_state.training_save_error}"
                        )
                else:
                    _record_result(subject, details, scores, len(questions))
                    correct_count = sum(bool(item["is_correct"]) for item in details)
                    st.session_state.grade_result = {
                        "correct_count": correct_count,
                        "details": details,
                    }
                    st.session_state.answered_count = len(user_answers)
                    st.session_state.mastery_scores = scores
                    st.session_state.loaded_history_details = None
                    st.session_state.scroll_to_top_after_grade = True
                    st.rerun()

with tab_graph:
    scores = cast(dict[str, float] | None, st.session_state.mastery_scores)
    concepts = cast(list[Concept], subject["concepts"])
    if scores is None:
        st.info("Hoàn thành bài kiểm tra hoặc chọn Demo để tạo bản đồ chẩn đoán.")
    elif not concepts:
        st.info("Môn học chưa có khái niệm để dựng đồ thị.")
    else:
        grade_result = cast(dict[str, Any] | None, st.session_state.grade_result)
        details: list[GradeDetail] = (
            st.session_state.loaded_history_details
            if st.session_state.loaded_history_details is not None
            else (grade_result or {}).get("details", [])
        )
        red = sum(scores.get(item["concept_id"], 0.5) < 0.5 for item in concepts)
        orange = sum(0.5 <= scores.get(item["concept_id"], 0.5) < 0.75 for item in concepts)
        green = sum(scores.get(item["concept_id"], 0.5) >= 0.75 for item in concepts)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Tổng khái niệm", len(concepts))
        c2.metric("🔴 Lỗ hổng", red)
        c3.metric("🟠 Cần củng cố", orange)
        c4.metric("🟢 Đã nắm vững", green)
        chapters: list[str] = ["Tất cả"] + sorted({
            concept.get("chapter", "") for concept in concepts if concept.get("chapter")
        })
        selected_chapter = st.selectbox("Lọc chương / nhóm", chapters)
        html = build_knowledge_graph_html(
            scores,
            selected_chapter=selected_chapter,
            grade_details=details,
            subject_id=subject["subject_id"],
            concepts=concepts,
            edges=subject["edges"],
            questions=subject["questions"],
        )
        components.html(html, height=620, scrolling=True)
        explanations = generate_concept_explanations(
            scores,
            details,
            st.session_state.quiz_questions,
            subject_id=subject["subject_id"],
            concepts=concepts,
            edges=subject["edges"],
            questions=subject["questions"],
        )
        st.subheader("Phân tích lỗ hổng kiến thức")
        target_concepts = [
            concept for concept in concepts
            if scores.get(concept["concept_id"], 0.5) < 0.5
        ]
        if not target_concepts:
            st.success("Không có lỗ hổng kiến thức cần phân tích.")

        for concept in target_concepts:
            explanation = explanations[concept["concept_id"]]
            with st.container(border=True):
                st.markdown(
                    f"**{concept['concept_id']} · {explanation['concept_name']}** — "
                    f"{explanation['score']:.0%} · Bloom yêu cầu {explanation['bloom_required']}"
                )
                for reason in explanation["reasons"]:
                    st.markdown(f"- {reason}")

with tab_route:
    scores = cast(dict[str, float] | None, st.session_state.mastery_scores)
    if scores is None:
        st.info("Chưa có dữ liệu chẩn đoán để đề xuất lộ trình.")
    else:
        subject_concepts = cast(list[Concept], subject["concepts"])
        concepts = [
            concept for concept in subject_concepts
            if scores.get(concept["concept_id"], 0.5) < 0.75
        ]
        concepts = sorted(
            concepts,
            key=lambda concept: scores.get(concept["concept_id"], 0.5),
        )
        if not concepts:
            st.success("Không có node nào dưới 75% cần ôn tập.")

        grade_result = cast(dict[str, Any] | None, st.session_state.grade_result)
        route_details: list[GradeDetail] = (
            st.session_state.loaded_history_details
            if st.session_state.loaded_history_details is not None
            else (grade_result or {}).get("details", [])
        )
        route_explanations = generate_reinforcement_explanations(
            route_details,
            st.session_state.quiz_questions,
            subject_concepts,
            subject["edges"],
            subject["questions"],
            scores,
        )

        for concept in concepts:
            concept_id = str(concept["concept_id"])
            score = float(scores.get(concept_id, 0.5))
            status = "🔴 Lỗ hổng" if score < 0.5 else "🟠 Cần củng cố"
            references = cast(
                list[dict[str, Any]],
                concept.get("doc_references", []),
            )
            locations = []
            for reference in references:
                pages = str(reference.get("pages") or reference.get("page") or "").strip()
                if not pages:
                    continue
                filename = str(reference.get("file") or "").strip()
                source_type = str(reference.get("source_type") or "").casefold()
                if source_type == "slide":
                    label = filename or "Slide"
                elif source_type in {"textbook", "book"}:
                    label = filename or "Giáo trình"
                else:
                    label = filename or "Tài liệu"
                location = (
                    f"{label} — {pages}"
                    if pages.casefold().startswith("slide")
                    else f"{label} — trang {pages}"
                )
                if location not in locations:
                    locations.append(location)
            with st.container(border=True):
                name = str(
                    concept.get("concept_name")
                    or concept.get("name")
                    or concept["concept_id"]
                )
                st.markdown(f"**{status} · {name}** — {score:.0%}")
                study_steps = route_explanations[concept_id].get("study_steps", [])
                if study_steps:
                    st.markdown("**Thứ tự ôn tập đề xuất**")
                    for step in study_steps:
                        st.markdown(f"- {step}")
                if locations:
                    st.caption("Xem lại: " + " · ".join(locations))
                else:
                    st.caption("Chưa có thông tin trang trong slide/giáo trình.")

        if concepts:
            if st.button(
                "Tạo bài kiểm tra ôn tập",
                type="primary",
                use_container_width=True,
            ):
                for question in cast(list[Question], st.session_state.quiz_questions):
                    st.session_state.pop(
                        f"radio_{question['question_id']}",
                        None,
                    )
                rework_questions = _select_route_questions(
                    subject,
                    concepts,
                    scores,
                    route_details,
                )
                st.session_state.quiz_questions = rework_questions
                st.session_state.quiz_option_orders = {
                    question["question_id"]: random.sample(["A", "B", "C", "D"], k=4)
                    for question in rework_questions
                }
                st.session_state.limit_per_concept = 2
                user = cast(User | None, st.session_state.user)
                if user and int(subject["subject_id"]) > 0:
                    st.session_state.session_id = None
                else:
                    st.session_state.session_id = random.randint(1, 2**31 - 1)
                st.session_state.grade_result = None
                st.session_state.answered_count = 0
                st.session_state.loaded_history_details = None
                st.session_state.training_data_saved = False
                st.session_state.training_save_error = None
                st.toast(
                    f"Đã tạo bài kiểm tra ôn tập với {len(rework_questions)} câu."
                )
                st.rerun()

with tab_history:
    history = _history_for_user_and_subject()
    if not cast(User | None, st.session_state.user):
        st.caption("Guest: lịch sử chỉ được giữ trong phiên trình duyệt.")
    if not history:
        st.info("Chưa có lịch sử làm bài cho tài khoản và môn học hiện tại.")
    for index, record in enumerate(history, start=1):
        attempt_number = len(history) - index + 1
        with st.container(border=True):
            c1, c2, c3, c4 = st.columns([1, 2, 1, 1])
            c1.markdown(f"**Lần #{attempt_number}**")
            c2.caption(record["submitted_at"])
            c3.metric(
                "Số câu đúng",
                f"{record['correct_count']}/{record['total_questions']}",
            )
            c4.metric("Điểm", f"{record['score_10']}/10")
            if record["saved_scores"] and st.button(
                "Nạp lại bản đồ",
                key=f"history_{record['session_id']}_{index}",
            ):
                st.session_state.mastery_scores = record["saved_scores"]
                st.session_state.loaded_history_details = record["details"]
                st.session_state.loaded_history_total_q = record["total_questions"]
                st.toast("Đã nạp lại kết quả chẩn đoán.")
                st.rerun()

with tab_create:
    render_subject_management_tab(_reset_quiz)
