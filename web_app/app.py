import os
import random
import sqlite3
import sys
from typing import Any, cast

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import data_pipeline.database as db
from web_app.graph_viz import (
    build_draft_concept_graph_html,
    build_knowledge_graph_html,
    generate_concept_explanations,
)
from web_app.mock_ai import (
    build_demo_user_answers,
    generate_and_evaluate_subject,
    run_gnn_diagnosis,
)

st.set_page_config(page_title="Nền tảng Chẩn đoán Học tập", layout="wide")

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


def _option_map(question: Question) -> dict[str, str]:
    options: Any = question.get("options")
    if isinstance(options, dict):
        option_values = cast(dict[str, Any], options)
        return {key.upper(): str(value) for key, value in option_values.items()}
    return {
        key: str(question.get(f"option_{key.lower()}", ""))
        for key in ("A", "B", "C", "D")
    }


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


def _render_auth_sidebar() -> None:
    st.markdown("### Tài khoản")
    user = cast(User | None, st.session_state.user)
    if user:
        st.success(f"Đang đăng nhập: **{user['username']}**")
        if st.button("Đăng xuất", use_container_width=True):
            st.session_state.user = None
            _reset_quiz()
            st.rerun()
        return

    mode = st.radio(
        "Chế độ",
        ["Dùng thử (Guest)", "Đăng nhập", "Đăng ký"],
        horizontal=False,
        key="auth_mode",
    )
    if mode == "Dùng thử (Guest)":
        st.caption("Lịch sử Guest chỉ tồn tại trong phiên trình duyệt hiện tại.")
        return
    with st.form("account_form"):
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
    else:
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


def _render_quality_report(subject: Subject) -> None:
    report = cast(dict[str, Any] | None, subject.get("quality_report"))
    if not report:
        st.info("Môn học chưa có báo cáo kiểm định.")
        return
    metrics = cast(dict[str, float], report.get("metrics", {}))
    st.subheader("Bảng Kết quả Kiểm định Chất lượng Bộ đề")
    score_col, status_col = st.columns(2)
    score_col.metric("Điểm tổng", f"{report.get('overall_score', 0):.2f}/100")
    if report.get("passed"):
        status_col.success("ĐẠT")
    else:
        status_col.error("CHƯA ĐẠT")
    labels = [
        ("concept_coverage", "Độ phủ khái niệm"),
        ("bloom_alignment", "Độ khớp thang Bloom"),
        ("grounding_faithfulness", "Độ bám sát học liệu"),
        ("distractor_validity", "Chất lượng đáp án nhiễu"),
    ]
    columns = st.columns(4)
    for column, (key, label) in zip(columns, labels):
        value = float(metrics.get(key, 0))
        column.metric(label, f"{value:.1f}%")
        column.progress(max(0.0, min(1.0, value / 100)))
    warnings = report.get("warnings", [])
    if warnings:
        with st.expander("Cảnh báo kiểm định", expanded=True):
            for warning in warnings:
                st.warning(warning)

    graph_tab = st.tabs(["Đồ thị concepts & edges"])[0]
    with graph_tab:
        concepts = cast(list[Concept], subject.get("concepts", []))
        edges = cast(list[Edge], subject.get("edges", []))
        if not concepts:
            st.info("Môn học này chưa có concepts để vẽ đồ thị.")
        else:
            prerequisite_count = sum(edge.get("edge_type", edge.get("relation")) == "prerequisite" for edge in edges)
            question_edge_count = sum(edge.get("edge_type", edge.get("relation")) in {"question_concept", "tests"} for edge in edges)
            metric_cols = st.columns(3)
            metric_cols[0].metric("Concepts", len(concepts))
            metric_cols[1].metric("Liên kết tiên quyết", prerequisite_count)
            metric_cols[2].metric("Liên kết câu hỏi", question_edge_count)
            st.caption("Concept màu xanh; câu hỏi màu cam. Mũi tên xám là quan hệ tiên quyết, mũi tên nét đứt cam nối câu hỏi với concept được kiểm tra. Rê chuột lên nút để xem chi tiết.")
            graph_html = build_draft_concept_graph_html(concepts, edges, cast(list[Question], subject.get("questions", [])))
            components.html(graph_html, height=640, scrolling=True)
    edited = cast(pd.DataFrame | None, st.session_state.get("quality_edited_questions"))
    if edited is None or st.session_state.get("quality_subject_id") != subject["subject_id"]:
        edited = pd.DataFrame([
            {
                "question_id": question["question_id"],
                "question": question.get("content", question.get("question_text", "")),
                "bloom_level": int(question.get("bloom_level", 2)),
                "correct_answer": question.get("correct_answer", "A"),
                **{f"option_{key}": value for key, value in _option_map(question).items()},
                "source_snippet": question.get("source_snippet", ""),
                "source_page": question.get("source_page", ""),
            }
            for question in cast(list[Question], subject["questions"])
        ])
    with st.form(f"edit_questions_{subject['subject_id']}"):
        edited = st.data_editor(
            edited,
            use_container_width=True,
            hide_index=True,
            disabled=["question_id", "source_snippet", "source_page"],
            column_config={
                "bloom_level": st.column_config.SelectboxColumn(
                    "Bloom", options=[1, 2, 3], required=True
                ),
                "correct_answer": st.column_config.SelectboxColumn(
                    "Đáp án đúng", options=["A", "B", "C", "D"], required=True
                ),
                "source_snippet": st.column_config.TextColumn("Trích dẫn nguồn"),
                "source_page": st.column_config.TextColumn("Trang/slide"),
            },
            key=f"question_editor_{subject['subject_id']}",
        )
        save_edited = st.form_submit_button("Lưu chỉnh sửa câu hỏi")
    if save_edited:
        changed: list[Question] = []
        for row in edited.to_dict("records"):
            changed.append({
                "question_id": row["question_id"],
                "content": row["question"],
                "question_text": row["question"],
                "bloom_level": int(row["bloom_level"]),
                "correct_answer": row["correct_answer"],
                "options": {
                    key: row.get(f"option_{key}", "")
                    for key in ("A", "B", "C", "D")
                },
                "source_snippet": row["source_snippet"],
                "source_page": row["source_page"],
            })
        if int(subject["subject_id"]) > 0:
            user = cast(User | None, st.session_state.user)
            db.update_subject_questions(
                int(subject["subject_id"]),
                changed,
                user_id=int(user["user_id"]) if user else None,
            )
        subject["questions"] = changed
        st.session_state.quality_edited_questions = edited
        st.success("Đã lưu chỉnh sửa câu hỏi.")


with st.sidebar:
    st.title("Nền tảng học tập GNN")
    _render_auth_sidebar()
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
        _reset_quiz()
        st.rerun()

    st.divider()
    st.markdown("### Cấu hình bài kiểm tra")
    subject = _active_subject()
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
        _load_new_quiz(quiz_mode)
        st.rerun()
    if st.button("Chạy Demo nhanh (Điền sẵn bài mẫu)", use_container_width=True):
        _load_new_quiz(quiz_mode)
        quiz_questions = cast(list[Question], st.session_state.quiz_questions)
        answers = build_demo_user_answers(
            quiz_questions, cast(list[Edge], subject["edges"])
        )
        details = _make_grade_details(quiz_questions, answers)
        try:
            scores = run_gnn_diagnosis(
                details, subject["concepts"], subject["edges"]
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
            st.rerun()

    st.divider()
    st.markdown("### Kho tài liệu")
    subject_docs = cast(list[dict[str, Any]], subject.get("documents", []))
    if subject_docs:
        selected_doc = int(st.selectbox(
            "Tài liệu môn học", range(len(subject_docs)),
            format_func=lambda index: subject_docs[int(index)]["filename"],
        ))
        document = subject_docs[selected_doc]
        user = cast(User | None, st.session_state.user)
        if "content" in document:
            st.download_button(
                f"Tải {document['filename']}",
                document["content"],
                file_name=document["filename"],
                use_container_width=True,
            )
        elif not user:
            st.info("Đăng nhập bằng tài khoản sở hữu môn học để tải tài liệu đã lưu.")
        else:
            filename, content_type, content = db.read_subject_document(
                int(document["document_id"]),
                int(subject["subject_id"]),
                int(user["user_id"]),
            )
            st.download_button(
                f"Tải {filename}",
                content,
                file_name=filename,
                mime=content_type,
                use_container_width=True,
            )
        if document["filename"].lower().endswith(".pdf"):
            st.caption("Tệp PDF đã tải lên có thể tải xuống để xem.")
    elif subject["subject_id"] == 1:
        doc_dir = os.path.join(ROOT_DIR, "docs")
        pdf_paths = [
            os.path.join(doc_dir, filename)
            for filename in sorted(os.listdir(doc_dir))
            if filename.lower().endswith(".pdf")
        ] if os.path.isdir(doc_dir) else []
        if pdf_paths:
            selected_path = st.selectbox(
                "Slide / giáo trình",
                pdf_paths,
                format_func=os.path.basename,
            )
            with open(selected_path, "rb") as source:
                st.download_button(
                    f"Tải {os.path.basename(selected_path)}",
                    source.read(),
                    file_name=os.path.basename(selected_path),
                    use_container_width=True,
                )
            if st.toggle("Xem trực tiếp PDF"):
                st.session_state.preview_pdf_path = selected_path
            else:
                st.session_state.preview_pdf_path = None
        else:
            st.caption("Chưa tìm thấy PDF trong thư mục docs/.")
    else:
        st.caption("Môn học này chưa có tài liệu.")
    st.divider()
    st.markdown("### Chú thích bản đồ")
    st.markdown("🔴 **Đỏ (< 50%):** Lỗ hổng kiến thức")
    st.markdown("🟠 **Cam (50–74%):** Cần củng cố")
    st.markdown("🟢 **Xanh (≥ 75%):** Đã nắm vững")


subject = _active_subject()
st.header(f"Chẩn đoán lỗ hổng kiến thức — {subject['subject_name']}")
if st.session_state.preview_pdf_path and os.path.exists(st.session_state.preview_pdf_path):
    with st.expander(f"Tài liệu: {os.path.basename(st.session_state.preview_pdf_path)}", expanded=True):
        _render_pdf_preview(st.session_state.preview_pdf_path)

tabs = st.tabs([
    "1. Kiểm tra Chẩn đoán",
    "2. Bản đồ Tri thức",
    "3. Lộ trình Ôn tập",
    "4. Lịch sử Học tập",
    "5. Khởi tạo Môn học & Kiểm định Đề",
])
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
                        details, subject["concepts"], subject["edges"]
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
        st.subheader("Giải thích chi tiết từng khái niệm")
        explanations = generate_concept_explanations(
            scores,
            details,
            st.session_state.quiz_questions,
            subject_id=subject["subject_id"],
            concepts=concepts,
            edges=subject["edges"],
            questions=subject["questions"],
        )
        for concept in concepts:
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
            if scores.get(concept["concept_id"], 0.5) < 0.5
        ]
        if not concepts:
            st.success("Không có lỗ hổng kiến thức cần ôn tập.")
        for concept in concepts:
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
                st.markdown(f"**{name}**")
                if locations:
                    st.caption("Xem lại: " + " · ".join(locations))
                else:
                    st.caption("Chưa có thông tin trang trong slide/giáo trình.")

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
    st.subheader("Khởi tạo môn học từ học liệu")
    with st.form("create_subject_form"):
        name = st.text_input("Tên môn học")
        description = st.text_area("Mô tả")
        bloom_cols = st.columns(3)
        bloom_1 = bloom_cols[0].number_input("Nhận biết (%)", min_value=0, max_value=100, value=30)
        bloom_2 = bloom_cols[1].number_input("Thông hiểu (%)", min_value=0, max_value=100, value=40)
        bloom_3 = bloom_cols[2].number_input("Vận dụng (%)", min_value=0, max_value=100, value=30)
        uploaded_files = st.file_uploader(
            "Tải học liệu (PDF, PPTX, DOCX)",
            type=["pdf", "pptx", "docx"],
            accept_multiple_files=True,
        )
        st.caption("Cần cấu hình GEMINI_API_KEY để sinh bộ đề từ học liệu.")
        training_consent = st.checkbox(
            "Cho phép dùng tài liệu này làm dữ liệu huấn luyện sau này (không bắt buộc).",
            value=False,
        )
        create = st.form_submit_button("Tạo bộ đề & Chấm điểm chất lượng", type="primary")
    if create:
        total = bloom_1 + bloom_2 + bloom_3
        if total != 100:
            st.error(f"Tổng tỷ lệ Bloom hiện là {total}%; cần bằng 100%.")
        else:
            try:
                result: Subject = generate_and_evaluate_subject(
                    name,
                    description,
                    uploaded_files,
                    {
                        "1": bloom_1 / 100,
                        "2": bloom_2 / 100,
                        "3": bloom_3 / 100,
                    },
                )
                subjects = cast(dict[int, Subject], st.session_state.subjects)
                if any(
                    subject["subject_name"].casefold() == name.strip().casefold()
                    for subject in subjects.values()
                ):
                    raise ValueError("Tên môn học đã tồn tại trong danh sách.")
                user = cast(User | None, st.session_state.user)
                if user:
                    new_id = db.create_subject(
                        name.strip(),
                        result["bloom_target"],
                        description.strip(),
                        created_by=int(user["user_id"]),
                    )
                    try:
                        db.save_subject_knowledge_graph(
                            new_id,
                            result["concepts"],
                            result["edges"],
                            result["questions"],
                            result["quality_report"],
                            user_id=int(user["user_id"]),
                        )
                        db.save_subject_documents(
                            new_id,
                            result["documents"],
                            uploaded_by=int(user["user_id"]),
                            training_consent=training_consent,
                        )
                        result = db.get_subject_bundle(
                            new_id, user_id=int(user["user_id"])
                        )
                    except (ValueError, OSError, RuntimeError, KeyError, TypeError, sqlite3.Error):
                        db.delete_subject(new_id, created_by=int(user["user_id"]))
                        raise
                else:
                    new_id = min([0, *subjects.keys()]) - 1
                    result["subject_id"] = new_id
                    st.session_state.guest_subjects[new_id] = result
                    st.info(
                        "Môn học và tài liệu Guest chỉ được giữ trong phiên trình duyệt này."
                    )
                subjects[new_id] = result
                st.session_state.active_subject_id = new_id
                st.session_state.quality_subject_id = new_id
                st.session_state.quality_edited_questions = None
                _reset_quiz()
                st.success("Đã tạo môn học. Câu hỏi do AI tạo cần được giảng viên rà soát.")
            except (
                ValueError, OSError, RuntimeError, KeyError, TypeError,
                ImportError, sqlite3.Error,
            ) as error:
                st.error(f"Không thể tạo bộ đề: {error}")
    subjects = cast(dict[int, Subject], st.session_state.subjects)
    quality_subject_id = cast(int | None, st.session_state.quality_subject_id)
    if quality_subject_id in subjects:
        _render_quality_report(
            subjects[quality_subject_id]
        )
    else:
        st.info("Tạo một môn học để xem báo cáo kiểm định và chỉnh sửa câu hỏi.")
