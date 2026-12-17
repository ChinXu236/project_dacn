import sqlite3
from typing import Any, Callable, cast

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import data_pipeline.database as db
from web_app.graph_viz import build_draft_concept_graph_html
from web_app.mock_ai import generate_and_evaluate_subject

Question = dict[str, Any]
Concept = dict[str, Any]
Edge = dict[str, Any]
Subject = dict[str, Any]
User = dict[str, Any]
DEFAULT_BLOOM_TARGET = dict(db.DEFAULT_BLOOM_TARGET)


def option_map(question: Question) -> dict[str, str]:
    options: Any = question.get("options")
    if isinstance(options, dict):
        option_values = cast(dict[str, Any], options)
        return {key.upper(): str(value) for key, value in option_values.items()}
    return {
        key: str(question.get(f"option_{key.lower()}", ""))
        for key in ("A", "B", "C", "D")
    }


def _unique_id(preferred: str, used_ids: set[str]) -> str:
    candidate = preferred
    suffix = 2
    while candidate in used_ids:
        candidate = f"{preferred}_{suffix}"
        suffix += 1
    used_ids.add(candidate)
    return candidate


def _concept_name_key(concept: Concept) -> str:
    name = str(concept.get("name") or concept.get("concept_name") or "")
    return " ".join(name.casefold().split())


def _merge_generated_subject(existing: Subject, generated: Subject) -> Subject:
    concepts = [
        dict(concept)
        for concept in cast(list[Concept], existing.get("concepts", []))
    ]
    questions = [
        dict(question)
        for question in cast(list[Question], existing.get("questions", []))
    ]
    edges = [
        dict(edge)
        for edge in cast(list[Edge], existing.get("edges", []))
    ]
    concepts_by_name = {
        _concept_name_key(concept): concept
        for concept in concepts
        if _concept_name_key(concept)
    }
    used_concept_ids = {
        str(concept["concept_id"])
        for concept in concepts
    }
    concept_id_map: dict[str, str] = {}
    for concept in cast(list[Concept], generated.get("concepts", [])):
        source_id = str(concept.get("concept_id", ""))
        if not source_id or source_id in concept_id_map:
            raise ValueError("Tài liệu mới có ID khái niệm trống hoặc bị trùng.")
        name_key = _concept_name_key(concept)
        matched = concepts_by_name.get(name_key) if name_key else None
        if matched is not None:
            target_id = str(matched["concept_id"])
            for field in ("doc_references", "source_sections", "source_pages"):
                values = list(matched.get(field, []))
                for value in concept.get(field, []):
                    if value not in values:
                        values.append(value)
                matched[field] = values
            matched["bloom_required"] = max(
                int(matched.get("bloom_required", 2)),
                int(concept.get("bloom_required", 2)),
            )
        else:
            target_id = _unique_id(source_id, used_concept_ids)
            added_concept = dict(concept)
            added_concept["concept_id"] = target_id
            concepts.append(added_concept)
            if name_key:
                concepts_by_name[name_key] = added_concept
        concept_id_map[source_id] = target_id

    used_question_ids = {
        str(question["question_id"])
        for question in questions
    }
    question_id_map: dict[str, str] = {}
    for question in cast(list[Question], generated.get("questions", [])):
        source_id = str(question.get("question_id", ""))
        if not source_id or source_id in question_id_map:
            raise ValueError("Tài liệu mới có ID câu hỏi trống hoặc bị trùng.")
        target_id = _unique_id(f"ADD_{source_id}", used_question_ids)
        added_question = dict(question)
        added_question["question_id"] = target_id
        questions.append(added_question)
        question_id_map[source_id] = target_id

    def normalized_edge_type(edge: Edge) -> str:
        edge_type = str(edge.get("edge_type") or edge.get("relation") or "")
        return "question_concept" if edge_type == "tests" else edge_type

    edge_keys = {
        (
            str(edge.get("source_id", "")),
            str(edge.get("target_id", "")),
            normalized_edge_type(edge),
        )
        for edge in edges
    }
    for edge in cast(list[Edge], generated.get("edges", [])):
        edge_type = normalized_edge_type(edge)
        source_id = str(edge.get("source_id", ""))
        target_id = str(edge.get("target_id", ""))
        if edge_type == "prerequisite":
            mapped_source = concept_id_map.get(source_id)
            mapped_target = concept_id_map.get(target_id)
        elif edge_type == "question_concept":
            mapped_source = question_id_map.get(source_id)
            mapped_target = concept_id_map.get(target_id)
        else:
            mapped_source = concept_id_map.get(source_id) or question_id_map.get(source_id)
            mapped_target = concept_id_map.get(target_id) or question_id_map.get(target_id)
        if mapped_source is None or mapped_target is None:
            raise ValueError("Tài liệu mới có liên kết đến ID không hợp lệ.")
        if edge_type == "prerequisite" and mapped_source == mapped_target:
            continue
        edge_key = (mapped_source, mapped_target, edge_type)
        if edge_key not in edge_keys:
            edges.append({
                **edge,
                "source_id": mapped_source,
                "target_id": mapped_target,
                "edge_type": edge_type,
            })
            edge_keys.add(edge_key)

    prerequisite_graph: dict[str, list[str]] = {}
    for edge in edges:
        if normalized_edge_type(edge) == "prerequisite":
            prerequisite_graph.setdefault(str(edge["source_id"]), []).append(
                str(edge["target_id"])
            )
    visit_state: dict[str, int] = {}

    def has_prerequisite_cycle(concept_id: str) -> bool:
        state = visit_state.get(concept_id, 0)
        if state == 1:
            return True
        if state == 2:
            return False
        visit_state[concept_id] = 1
        if any(
            has_prerequisite_cycle(next_id)
            for next_id in prerequisite_graph.get(concept_id, [])
        ):
            return True
        visit_state[concept_id] = 2
        return False

    if any(
        has_prerequisite_cycle(str(concept["concept_id"]))
        for concept in concepts
    ):
        raise ValueError(
            "Tài liệu mới tạo vòng lặp trong quan hệ tiên quyết; "
            "không thể cập nhật đồ thị môn học."
        )

    quality_report = dict(generated.get("quality_report") or {})
    quality_report["scope"] = "added_material"
    return {
        **existing,
        "concepts": concepts,
        "edges": edges,
        "questions": questions,
        "documents": [
            *cast(list[dict[str, Any]], existing.get("documents", [])),
            *cast(list[dict[str, Any]], generated.get("documents", [])),
        ],
        "quality_report": quality_report,
    }


def _render_quality_report(subject: Subject) -> None:
    report = cast(dict[str, Any] | None, subject.get("quality_report"))
    if not report:
        st.info("Môn học chưa có báo cáo kiểm định.")
        return
    if report.get("scope") == "added_material":
        st.caption(
            "Báo cáo này áp dụng cho tài liệu và câu hỏi được bổ sung gần nhất."
        )
    st.subheader("Thông tin bộ đề")
    score_col, status_col, warning_col = st.columns([2, 2, 0.5])
    overall_score = float(report.get("overall_score", 0))
    score_col.metric("Điểm tổng", f"{overall_score:.2f}/100")
    warnings = report.get("warnings", [])
    show_warning_popover = overall_score > 90 and not report.get("passed")
    if show_warning_popover:
        with warning_col.popover("⚠️", help="Nhấp để xem cảnh báo kiểm định"):
            if warnings:
                for warning in warnings:
                    st.warning(warning)
            else:
                st.info("Không có cảnh báo chi tiết.")
    elif report.get("passed"):
        status_col.success("ĐẠT")
    else:
        status_col.error("CHƯA ĐẠT")

    if warnings and not show_warning_popover:
        with st.expander("Cảnh báo kiểm định", expanded=True):
            for warning in warnings:
                st.warning(warning)

    detail_key = f"quality_detail_view_{subject['subject_id']}"
    st.session_state.setdefault(detail_key, None)
    graph_button_col, questions_button_col = st.columns(2)
    if graph_button_col.button(
        "Xem bản đồ tri thức",
        type="primary" if st.session_state[detail_key] == "graph" else "secondary",
        use_container_width=True,
        key=f"view_quality_graph_{subject['subject_id']}",
    ):
        st.session_state[detail_key] = "graph"
        st.rerun()
    if questions_button_col.button(
        "Xem bộ câu hỏi",
        type="primary" if st.session_state[detail_key] == "questions" else "secondary",
        use_container_width=True,
        key=f"view_quality_questions_{subject['subject_id']}",
    ):
        st.session_state[detail_key] = "questions"
        st.rerun()

    if st.session_state[detail_key] == "graph":
        concepts = cast(list[Concept], subject.get("concepts", []))
        edges = cast(list[Edge], subject.get("edges", []))
        if not concepts:
            st.info("Môn học này chưa có concepts để vẽ đồ thị.")
        else:
            graph_html = build_draft_concept_graph_html(
                concepts,
                edges,
                cast(list[Question], subject.get("questions", [])),
            )
            components.html(graph_html, height=640, scrolling=True)
    elif st.session_state[detail_key] == "questions":
        questions = cast(list[Question], subject.get("questions", []))
        if not questions:
            st.info("Môn học chưa có câu hỏi.")
            return
        edited = cast(pd.DataFrame | None, st.session_state.get("quality_edited_questions"))
        if edited is None or st.session_state.get("quality_subject_id") != subject["subject_id"]:
            edited = pd.DataFrame([
                {
                    "question_id": question["question_id"],
                    "question": question.get("content", question.get("question_text", "")),
                    "bloom_level": int(question.get("bloom_level", 2)),
                    "correct_answer": question.get("correct_answer", "A"),
                    **{
                        f"option_{key}": value
                        for key, value in option_map(question).items()
                    },
                    "source_snippet": question.get("source_snippet", ""),
                    "source_page": question.get("source_page", ""),
                }
                for question in questions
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


def render_subject_management_tab(
    reset_quiz: Callable[[], None],
) -> None:
    subjects = cast(dict[int, Subject], st.session_state.subjects)
    user = cast(User | None, st.session_state.user)
    user_id = int(user["user_id"]) if user else None
    owned_subject_ids = {
        int(item["subject_id"])
        for item in db.get_subjects(user_id=user_id)
        if user_id is not None
        and int(item.get("created_by") or 0) == user_id
    }

    st.session_state.setdefault("subject_management_mode", "append")

    append_col, create_col = st.columns(2)
    if append_col.button(
        "Bổ sung môn đang có",
        type="primary" if st.session_state.subject_management_mode == "append" else "secondary",
        use_container_width=True,
        key="subject_management_append_button",
    ):
        st.session_state.subject_management_mode = "append"
        st.rerun()
    if create_col.button(
        "Tạo môn mới",
        type="primary" if st.session_state.subject_management_mode == "create" else "secondary",
        use_container_width=True,
        key="subject_management_create_button",
    ):
        st.session_state.subject_management_mode = "create"
        st.rerun()

    st.divider()

    if st.session_state.subject_management_mode == "append":
        st.subheader("Bổ sung tài liệu và câu hỏi cho môn đã có")
        if user:
            st.caption(
                "Môn do bạn tạo được cập nhật lâu dài. Môn dùng chung chỉ được cập nhật "
                "trong phiên hiện tại."
            )
        else:
            st.caption(
                "Bạn đang dùng Guest; nội dung bổ sung chỉ tồn tại trong phiên hiện tại."
            )
        subject_ids = list(subjects)
        if st.session_state.pop("clear_additional_material_form", False):
            st.session_state.pop("additional_subject_files", None)
            st.session_state.pop("additional_training_consent", None)
        if subject_ids:
            with st.form("append_subject_material_form"):
                existing_subject_id = int(st.selectbox(
                    "Môn học cần bổ sung",
                    subject_ids,
                    format_func=lambda value: subjects[int(value)]["subject_name"],
                ))
                additional_files = st.file_uploader(
                    "Tải tài liệu bổ sung (PDF, PPTX, DOCX)",
                    type=["pdf", "pptx", "docx"],
                    accept_multiple_files=True,
                    key="additional_subject_files",
                )
                additional_training_consent = st.checkbox(
                    "Cho phép dùng tài liệu này làm dữ liệu huấn luyện sau này (không bắt buộc).",
                    value=False,
                    key="additional_training_consent",
                )
                add_material = st.form_submit_button(
                    "Phân tích tài liệu và bổ sung câu hỏi",
                    type="primary",
                )
            if add_material:
                if not additional_files:
                    st.error("Hãy tải lên ít nhất một tài liệu để bổ sung.")
                else:
                    existing_subject = subjects[existing_subject_id]
                    try:
                        with st.spinner(
                            "Đang phân tích tài liệu và sinh câu hỏi. "
                            "Dự kiến khoảng 2–5 phút; tài liệu dài hoặc nhiều có thể lâu hơn."
                        ):
                            bloom_target = cast(
                                dict[str, float],
                                existing_subject.get("bloom_target")
                                or DEFAULT_BLOOM_TARGET,
                            )
                            generated = generate_and_evaluate_subject(
                                str(existing_subject["subject_name"]),
                                "",
                                additional_files,
                                dict(bloom_target),
                            )
                            merged_subject = _merge_generated_subject(
                                existing_subject,
                                generated,
                            )
                            if user and existing_subject_id in owned_subject_ids:
                                db.save_subject_knowledge_graph(
                                    existing_subject_id,
                                    cast(list[Concept], merged_subject["concepts"]),
                                    cast(list[Edge], merged_subject["edges"]),
                                    cast(list[Question], merged_subject["questions"]),
                                    cast(dict[str, Any], merged_subject["quality_report"]),
                                    user_id=user_id,
                                    documents=cast(
                                        list[dict[str, Any]], generated["documents"]
                                    ),
                                    uploaded_by=user_id,
                                    training_consent=additional_training_consent,
                                )
                                merged_subject = db.get_subject_bundle(
                                    existing_subject_id,
                                    user_id=user_id,
                                )
                            elif existing_subject_id < 0:
                                cast(
                                    dict[int, Subject],
                                    st.session_state.guest_subjects,
                                )[existing_subject_id] = merged_subject
                            else:
                                overrides = cast(
                                    dict[str, dict[int, Subject]],
                                    st.session_state.subject_overrides,
                                )
                                user_scope = str(user_id) if user_id is not None else "guest"
                                overrides.setdefault(user_scope, {})[
                                    existing_subject_id
                                ] = merged_subject
                            subjects[existing_subject_id] = merged_subject
                            st.session_state.active_subject_id = existing_subject_id
                            st.session_state.quality_subject_id = existing_subject_id
                            st.session_state.quality_edited_questions = None
                            reset_quiz()
                    except (
                        ValueError, OSError, RuntimeError, KeyError, TypeError,
                        ImportError, sqlite3.Error,
                    ) as error:
                        st.error(f"Không thể bổ sung tài liệu: {error}")
                    else:
                        st.session_state.clear_additional_material_form = True
                        st.toast(
                            f"Đã bổ sung tài liệu và cập nhật môn "
                            f"{existing_subject['subject_name']}."
                        )
                        st.rerun()
        else:
            st.info("Chưa có môn học để bổ sung tài liệu.")
    else:
        st.subheader("Khởi tạo môn học mới từ học liệu")
        with st.form("create_subject_form"):
            name = st.text_input("Tên môn học")
            uploaded_files = st.file_uploader(
                "Tải học liệu (PDF, PPTX, DOCX)",
                type=["pdf", "pptx", "docx"],
                accept_multiple_files=True,
            )
            training_consent = st.checkbox(
                "Cho phép dùng tài liệu này làm dữ liệu huấn luyện sau này (không bắt buộc).",
                value=False,
            )
            create = st.form_submit_button(
                "Tạo bộ đề & Chấm điểm chất lượng",
                type="primary",
            )
        if create:
            if any(
                subject["subject_name"].casefold() == name.strip().casefold()
                for subject in subjects.values()
            ):
                st.error("Tên môn học đã tồn tại trong danh sách.")
            else:
                try:
                    with st.spinner(
                        "Đang phân tích tài liệu và sinh câu hỏi. "
                        "Dự kiến khoảng 2–5 phút; tài liệu dài hoặc nhiều có thể lâu hơn."
                    ):
                        result: Subject = generate_and_evaluate_subject(
                            name,
                            "",
                            uploaded_files,
                            dict(DEFAULT_BLOOM_TARGET),
                        )
                        if user:
                            new_id = db.create_subject(
                                name.strip(),
                                dict(DEFAULT_BLOOM_TARGET),
                                "",
                                created_by=user_id,
                            )
                            try:
                                db.save_subject_knowledge_graph(
                                    new_id,
                                    result["concepts"],
                                    result["edges"],
                                    result["questions"],
                                    result["quality_report"],
                                    user_id=user_id,
                                    documents=result["documents"],
                                    uploaded_by=user_id,
                                    training_consent=training_consent,
                                )
                                result = db.get_subject_bundle(
                                    new_id, user_id=user_id
                                )
                            except (
                                ValueError, OSError, RuntimeError, KeyError, TypeError,
                                sqlite3.Error,
                            ):
                                db.delete_subject(
                                    new_id,
                                    created_by=int(user["user_id"]),
                                )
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
                        st.session_state[f"quality_detail_view_{new_id}"] = None
                        reset_quiz()
                    st.success("Đã tạo môn học và sinh đề thành công.")
                    st.caption(
                        "Câu hỏi do AI tạo cần được giảng viên rà soát. "
                        "Thông tin bộ đề được hiển thị bên dưới."
                    )
                except (
                    ValueError, OSError, RuntimeError, KeyError, TypeError,
                    ImportError, sqlite3.Error,
                ) as error:
                    st.error(f"Không thể tạo bộ đề: {error}")
    subjects = cast(dict[int, Subject], st.session_state.subjects)
    quality_subject_id = cast(int | None, st.session_state.quality_subject_id)
    if quality_subject_id in subjects:
        _render_quality_report(subjects[quality_subject_id])
    else:
        st.info("Tạo một môn học để xem báo cáo kiểm định và chỉnh sửa câu hỏi.")
