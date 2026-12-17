from html import escape
from typing import Any

from pyvis.network import Network

from web_app.mock_ai import load_default_subject


def get_node_style(score: float) -> tuple[str, str, str]:
    if score < 0.50:
        return "#FF4B4B", "#C0392B", "Lỗ hổng kiến thức (< 50%)"
    if score < 0.75:
        return "#FFA500", "#D35400", "Cần củng cố (50% - 74%)"
    return "#2ECC71", "#27AE60", "Đã nắm vững (≥ 75%)"


def shorten_name(name: str, max_len: int = 24) -> str:
    clean = str(name).split("(")[0].strip()
    return clean if len(clean) <= max_len else clean[:max_len - 2].rstrip() + "..."


def _data(
    concepts: list[dict[str, Any]] | None,
    edges: list[dict[str, Any]] | None,
    questions: list[dict[str, Any]] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    if concepts is None or edges is None:
        default = load_default_subject()
        concepts = concepts if concepts is not None else default["concepts"]
        edges = edges if edges is not None else default["edges"]
        questions = questions if questions is not None else default["questions"]
    return concepts or [], edges or [], questions or []


def _concept_name(concept: dict[str, Any]) -> str:
    return str(concept.get("concept_name") or concept.get("name") or concept["concept_id"])


def _edge_type(edge: dict[str, Any]) -> str:
    return str(edge.get("relation") or edge.get("edge_type") or "")


def _tooltip_text(value: str) -> str:
    return escape(value).replace("&amp;", "&")


def _sources(
    concept: dict[str, Any],
    questions: list[dict[str, Any]],
    concept_id: str,
    edges: list[dict[str, Any]],
) -> list[str]:
    citations = []
    for reference in concept.get("doc_references", []):
        filename = reference.get("file", "Tài liệu")
        page = reference.get("pages", reference.get("page", "N/A"))
        snippet = reference.get("snippet", "")
        citations.append(f"{filename}, trang/slide {page}" + (f": {snippet[:220]}" if snippet else ""))
    q_by_id = {question["question_id"]: question for question in questions}
    for edge in edges:
        if (
            edge.get("target_id") == concept_id
            and _edge_type(edge) in {"tests", "question_concept"}
        ):
            question = q_by_id.get(edge.get("source_id"), {})
            snippet = question.get("source_snippet", "")
            if snippet:
                page = question.get("source_page") or "N/A"
                citation = f"Trang/slide {page}: {snippet[:220]}"
                if citation not in citations:
                    citations.append(citation)
    return citations


def generate_reinforcement_explanations(
    grade_details: list[dict[str, Any]] | None,
    quiz_questions: list[dict[str, Any]] | None,
    concepts: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    questions: list[dict[str, Any]],
    mastery_scores: dict[str, float] | None = None,
) -> dict[str, dict[str, Any]]:
    concept_map = {str(concept["concept_id"]): concept for concept in concepts}
    question_map = {str(question["question_id"]): question for question in questions}
    if quiz_questions:
        for question in quiz_questions:
            question_id = str(question.get("question_id", ""))
            if not question_id:
                continue
            merged = dict(question_map.get(question_id, {}))
            merged.update(question)
            question_map[question_id] = merged
    order_map = {
        str(question["question_id"]): index
        for index, question in enumerate(quiz_questions or [], start=1)
        if question.get("question_id") is not None
    }
    grade_map = {
        str(item["question_id"]): item
        for item in (grade_details or [])
        if item.get("question_id") is not None
    }

    questions_by_concept: dict[str, list[str]] = {}
    next_concepts: dict[str, list[str]] = {}
    prerequisites: dict[str, list[str]] = {}
    for edge in edges:
        edge_type = _edge_type(edge)
        source = str(edge.get("source_id", ""))
        target = str(edge.get("target_id", ""))
        if edge_type in {"tests", "question_concept"}:
            questions_by_concept.setdefault(target, []).append(source)
        elif edge_type == "prerequisite":
            next_concepts.setdefault(source, []).append(target)
            prerequisites.setdefault(target, []).append(source)

    wrong_qids = [
        qid
        for qid, detail in grade_map.items()
        if detail.get("is_correct") is False
    ]
    explanations: dict[str, dict[str, Any]] = {}

    for concept_id, concept in concept_map.items():
        direct_wrong = [
            qid
            for qid in questions_by_concept.get(concept_id, [])
            if qid in wrong_qids
        ]
        reasons: list[str] = []
        study_steps: list[str] = []
        review_ids: list[str] = []

        for qid in direct_wrong:
            if concept_id not in review_ids:
                review_ids.append(concept_id)
            question_label = (
                    f"Câu {order_map[qid]} ({qid})"
                    if qid in order_map else qid
            )
            chosen = str(grade_map[qid].get("chosen", "")).strip()
            question = question_map.get(qid, {})
            correct = str(question.get("correct_answer", "")).strip()
            answer_detail = []
            if chosen:
                    answer_detail.append(f"đã chọn {chosen}")
            if correct:
                    answer_detail.append(f"đáp án đúng {correct}")
            answer_text = f" — {'; '.join(answer_detail)}" if answer_detail else ""

            reasons.append(
                    f"{question_label} sai{answer_text}, gắn trực tiếp với "
                    f"{concept_id} ({_concept_name(concept)})."
            )

            explanation = str(question.get("explanation", "")).strip()
            if explanation:
                    reasons.append(f"Lý do/dự kiến giải thích: {explanation}")

            visited: set[str] = set()
            pending = list(next_concepts.get(concept_id, []))
            descendants: list[str] = []
            while pending:
                    descendant = pending.pop(0)
                    if descendant in visited or descendant == concept_id:
                        continue
                    visited.add(descendant)
                    descendants.append(descendant)
                    pending.extend(next_concepts.get(descendant, []))
            descendant_names = [
                    f"{item} ({_concept_name(concept_map[item])})"
                    for item in descendants if item in concept_map
            ]
            if descendant_names:
                    reasons.append(
                        "Lỗi có thể ảnh hưởng tới: " + ", ".join(descendant_names) + "."
                    )

        for source_id, linked_qids in questions_by_concept.items():
            if source_id == concept_id:
                    continue
            inherited_wrong = [
                    qid for qid in linked_qids
                    if qid in wrong_qids
            ]
            if not inherited_wrong:
                    continue

            visited: set[str] = set()
            pending = list(next_concepts.get(source_id, []))
            while pending:
                    descendant = pending.pop(0)
                    if descendant in visited:
                        continue
                    visited.add(descendant)
                    pending.extend(next_concepts.get(descendant, []))
            if concept_id not in visited:
                    continue

            source_name = f"{source_id} ({_concept_name(concept_map[source_id])})"
            if source_id not in review_ids:
                review_ids.append(source_id)
            for qid in inherited_wrong:
                    question_label = (
                        f"Câu {order_map[qid]} ({qid})"
                        if qid in order_map else qid
                    )
                    reasons.append(
                        f"{question_label} sai ở node tiền quyết {source_name}, "
                        f"lỗi có thể ảnh hưởng tới node này."
                    )

        prereq_ids = [
            prereq for prereq in prerequisites.get(concept_id, [])
            if prereq in concept_map
        ]
        weak_prereqs = [
            prereq for prereq in prereq_ids
            if float((mastery_scores or {}).get(prereq, 0.5)) < 0.75
        ]
        if weak_prereqs:
            prereq_names = [
                    f"{item} ({_concept_name(concept_map[item])})"
                    for item in weak_prereqs
            ]
            study_steps.append(
                    "1. Ôn lại node tiên quyết: " + ", ".join(prereq_names) + "."
            )

        if direct_wrong:
            study_steps.append(
                    f"2. Nắm lại phần sai của {concept_id} "
                    f"({_concept_name(concept)}), bắt đầu bằng các câu sai đã nêu."
            )
        elif concept_id in review_ids:
            study_steps.append(
                    f"2. Củng cố node {concept_id} "
                    f"({_concept_name(concept)}) trước khi chuyển sang node kế tiếp."
            )
        else:
            study_steps.append(
                    f"2. Làm thêm câu kiểm tra trực tiếp cho {concept_id} "
                    f"({_concept_name(concept)}) để xác nhận kiến thức."
            )

        descendant_ids: list[str] = []
        pending = list(next_concepts.get(concept_id, []))
        visited: set[str] = set()
        while pending:
            descendant = pending.pop(0)
            if descendant in visited or descendant == concept_id:
                    continue
            visited.add(descendant)
            descendant_ids.append(descendant)
            pending.extend(next_concepts.get(descendant, []))
        descendant_names = [
            f"{item} ({_concept_name(concept_map[item])})"
            for item in descendant_ids if item in concept_map
        ]
        if descendant_names:
            study_steps.append(
                    "3. Sau đó ôn các node bị ảnh hưởng: "
                    + ", ".join(descendant_names)
                    + "."
            )

        explanations[concept_id] = {
            "reasons": reasons,
            "study_steps": study_steps,
        }

    return explanations


def generate_concept_explanations(
    mastery_scores: dict[str, float],
    grade_details: list[dict[str, Any]] | None = None,
    quiz_questions: list[dict[str, Any]] | None = None,
    subject_id: int | None = None,
    concepts: list[dict[str, Any]] | None = None,
    edges: list[dict[str, Any]] | None = None,
    questions: list[dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    concepts, edges, questions = _data(concepts, edges, questions)
    concept_map = {concept["concept_id"]: concept for concept in concepts}
    question_map = {question["question_id"]: question for question in questions}
    if quiz_questions:
        for question in quiz_questions:
            question_id = str(question.get("question_id", ""))
            if not question_id:
                continue
            merged = dict(question_map.get(question_id, {}))
            merged.update(question)
            question_map[question_id] = merged
    order_map = {
        question["question_id"]: index
        for index, question in enumerate(quiz_questions or [], start=1)
    }
    status_map = {
        item["question_id"]: bool(item.get("is_correct"))
        for item in (grade_details or [])
    }
    questions_by_concept: dict[str, list[str]] = {}
    prerequisites: dict[str, list[str]] = {}
    next_concepts: dict[str, list[str]] = {}
    for edge in edges:
        edge_type = _edge_type(edge)
        source, target = edge.get("source_id"), edge.get("target_id")
        if edge_type in {"tests", "question_concept"}:
            questions_by_concept.setdefault(target, []).append(source)
        elif edge_type == "prerequisite":
            prerequisites.setdefault(target, []).append(source)
            next_concepts.setdefault(source, []).append(target)

    wrong_question_impacts: dict[str, list[str]] = {}
    wrong_questions_by_source: dict[str, list[str]] = {}
    skipped_question_impacts: dict[str, list[str]] = {}
    skipped_questions_by_source: dict[str, list[str]] = {}
    for qid, is_correct in status_map.items():
        if is_correct:
            continue
        source_concepts = [
            concept_id
            for concept_id, linked_qids in questions_by_concept.items()
            if qid in linked_qids
        ]
        for source_concept in source_concepts:
            visited: set[str] = set()
            pending = list(next_concepts.get(source_concept, []))
            descendants: list[str] = []
            while pending:
                descendant = pending.pop(0)
                if descendant in visited or descendant == source_concept:
                    continue
                visited.add(descendant)
                descendants.append(descendant)
                pending.extend(next_concepts.get(descendant, []))

            affected = [
                item
                for item in concept_map
                if item == source_concept or item in descendants
            ]
            for concept_id in affected:
                wrong_question_impacts.setdefault(concept_id, []).append(qid)
                if concept_id != source_concept:
                    wrong_questions_by_source.setdefault(concept_id, []).append(source_concept)

    for qid in order_map:
        if qid in status_map:
            continue
        source_concepts = [
            concept_id
            for concept_id, linked_qids in questions_by_concept.items()
            if qid in linked_qids
        ]
        for source_concept in source_concepts:
            visited: set[str] = set()
            pending = list(next_concepts.get(source_concept, []))
            descendants: list[str] = []
            while pending:
                descendant = pending.pop(0)
                if descendant in visited or descendant == source_concept:
                    continue
                visited.add(descendant)
                descendants.append(descendant)
                pending.extend(next_concepts.get(descendant, []))

            affected = [
                item
                for item in concept_map
                if item == source_concept or item in descendants
            ]
            for concept_id in affected:
                skipped_question_impacts.setdefault(concept_id, []).append(qid)
                if concept_id != source_concept:
                    skipped_questions_by_source.setdefault(concept_id, []).append(source_concept)

    explanations = {}
    grade_map = {
        str(item["question_id"]): item
        for item in (grade_details or [])
        if item.get("question_id") is not None
    }
    for concept_id, concept in concept_map.items():
        score = float(mastery_scores.get(concept_id, 0.5))
        linked_qids = questions_by_concept.get(concept_id, [])
        wrong = [qid for qid in linked_qids if status_map.get(qid) is False]
        right = [qid for qid in linked_qids if status_map.get(qid) is True]
        skipped = [
            qid for qid in linked_qids
            if qid in order_map and qid not in status_map
        ]
        weak_prereqs = [
            prereq for prereq in prerequisites.get(concept_id, [])
            if mastery_scores.get(prereq, 0.5) < 0.5
        ]
        bloom = int(concept.get("bloom_required", 2))
        citations = _sources(concept, questions, concept_id, edges)
        reasons = []
        if score < 0.5:
            direct_wrong = list(dict.fromkeys(wrong))
            for qid in direct_wrong:
                question_label = (
                    f"Câu {order_map[qid]} ({qid})"
                    if qid in order_map else qid
                )
                question = question_map.get(qid, {})
                grade_detail = grade_map.get(qid, {})
                chosen = str(grade_detail.get("chosen", "")).strip()
                correct = str(question.get("correct_answer", "")).strip()

                direct_name = f"{concept_id} ({_concept_name(concept)})"
                visited: set[str] = set()
                pending = list(next_concepts.get(concept_id, []))
                descendants: list[str] = []
                while pending:
                    descendant = pending.pop(0)
                    if descendant in visited or descendant == concept_id:
                        continue
                    visited.add(descendant)
                    descendants.append(descendant)
                    pending.extend(next_concepts.get(descendant, []))
                descendants = [item for item in descendants if item in concept_map]

                answer_detail = []
                if chosen:
                    answer_detail.append(f"đã chọn {chosen}")
                if correct:
                    answer_detail.append(f"đáp án đúng {correct}")
                answer_text = "; ".join(answer_detail)
                if answer_text:
                    answer_text = f" — {answer_text}"

                reasons.append(
                    f"{question_label} sai{answer_text}, gắn trực tiếp với "
                    f"{direct_name}."
                )
                if descendants:
                    descendant_names = [
                        f"{item} ({_concept_name(concept_map[item])})"
                        for item in descendants
                    ]
                    reasons.append(
                        "Lỗi có thể lan truyền tới: "
                        + ", ".join(descendant_names)
                        + "."
                    )

                question_explanation = str(question.get("explanation", "")).strip()
                if question_explanation:
                    reasons.append(f"Lý do/dự kiến giải thích: {question_explanation}")

            if not wrong:
                incoming_sources = list(dict.fromkeys(
                    source_id
                    for source_id in wrong_questions_by_source.get(concept_id, [])
                    if source_id in concept_map
                ))
                inherited_qids = list(dict.fromkeys(
                    wrong_question_impacts.get(concept_id, [])
                ))
                for source_id in incoming_sources:
                    source_name = (
                        f"{source_id} ({_concept_name(concept_map[source_id])})"
                    )
                    source_qids = [
                        qid
                        for qid in inherited_qids
                        if qid in questions_by_concept.get(source_id, [])
                    ]
                    q_labels = [
                        f"Câu {order_map[qid]} ({qid})"
                        if qid in order_map else qid
                        for qid in source_qids
                    ]
                    if q_labels:
                        reasons.append(
                            f"{', '.join(q_labels)} sai ở node tiền quyết "
                            f"{source_name}, nên có thể lan truyền tới "
                            f"{concept_id} ({_concept_name(concept)})."
                        )

            direct_skipped = list(dict.fromkeys(skipped))
            for qid in direct_skipped:
                question_label = (
                    f"Câu {order_map[qid]} ({qid})"
                    if qid in order_map else qid
                )
                direct_name = f"{concept_id} ({_concept_name(concept)})"
                reasons.append(
                    f"{question_label} bị bỏ trống, gắn trực tiếp với "
                    f"{direct_name}. Việc không trả lời khiến không thể "
                    "xác nhận node này đã được nắm vững."
                )

                visited: set[str] = set()
                pending = list(next_concepts.get(concept_id, []))
                descendants: list[str] = []
                while pending:
                    descendant = pending.pop(0)
                    if descendant in visited or descendant == concept_id:
                        continue
                    visited.add(descendant)
                    descendants.append(descendant)
                    pending.extend(next_concepts.get(descendant, []))
                descendants = [item for item in descendants if item in concept_map]
                if descendants:
                    descendant_names = [
                        f"{item} ({_concept_name(concept_map[item])})"
                        for item in descendants
                    ]
                    reasons.append(
                        "Việc bỏ trống câu này có thể lan truyền tới "
                        + ", ".join(descendant_names)
                        + "."
                    )

            if not direct_skipped:
                incoming_skipped_sources = list(dict.fromkeys(
                    source_id
                    for source_id in skipped_questions_by_source.get(concept_id, [])
                    if source_id in concept_map
                ))
                inherited_skipped = list(dict.fromkeys(
                    skipped_question_impacts.get(concept_id, [])
                ))
                for source_id in incoming_skipped_sources:
                    source_name = (
                        f"{source_id} ({_concept_name(concept_map[source_id])})"
                    )
                    source_qids = [
                        qid
                        for qid in inherited_skipped
                        if qid in questions_by_concept.get(source_id, [])
                    ]
                    q_labels = [
                        f"Câu {order_map[qid]} ({qid})"
                        if qid in order_map else qid
                        for qid in source_qids
                    ]
                    if q_labels:
                        reasons.append(
                            f"{', '.join(q_labels)} bị bỏ trống ở node tiền quyết "
                            f"{source_name}, nên có thể lan truyền tới "
                            f"{concept_id} ({_concept_name(concept)})."
                        )

            if not reasons:
                weak_names = [
                    f"{item} ({_concept_name(concept_map[item])}: "
                    f"{mastery_scores.get(item, 0.5):.0%})"
                    for item in weak_prereqs if item in concept_map
                ]
                if weak_names:
                    reasons.append(
                        "Không phát hiện câu sai hoặc câu bỏ trống trực tiếp; "
                        "Dự đoán lỗ hổng dựa trên điểm thấp của các node tiền quyết: "
                        + ", ".join(weak_names)
                        + "."
                    )
                elif linked_qids:
                    related_ids = list(dict.fromkeys(
                        weak_prereqs
                        + [
                            item
                            for item in next_concepts.get(concept_id, [])
                            if mastery_scores.get(item, 0.5) < 0.5
                        ]
                    ))
                    related_names = [
                        f"{item} ({_concept_name(concept_map[item])}: "
                        f"{mastery_scores.get(item, 0.5):.0%})"
                        for item in related_ids if item in concept_map
                    ]
                    basis = []
                    if related_names:
                        basis.append("điểm thấp của node liên quan: " + ", ".join(related_names))
                    if basis:
                        reasons.append(
                            "Không phát hiện câu sai hoặc câu bỏ trống trực tiếp "
                            "liên kết với node này. Dự đoán điểm thấp dựa trên "
                            + "; ".join(basis)
                            + "."
                        )
                    else:
                        reasons.append(
                            "Node này có câu hỏi liên kết nhưng không phát hiện "
                            "câu sai, câu bỏ trống hoặc node tiền quyết yếu. "
                            "Đây là lỗ hổng dự đoán của GNN, cần xác nhận thêm "
                            "bằng câu hỏi trực tiếp với node này."
                        )
                else:
                    related_ids = list(dict.fromkeys(
                        weak_prereqs
                        + [
                            item
                            for item in next_concepts.get(concept_id, [])
                            if mastery_scores.get(item, 0.5) < 0.5
                        ]
                    ))
                    related_names = [
                        f"{item} ({_concept_name(concept_map[item])}: "
                        f"{mastery_scores.get(item, 0.5):.0%})"
                        for item in related_ids if item in concept_map
                    ]
                    reasons.append(
                        "Node này chưa có câu hỏi hoặc cạnh kiểm tra trực tiếp "
                        "trong dữ liệu. GNN dự đoán điểm thấp dựa trên quan hệ "
                        "tiên quyết và điểm thành thạo của "
                        + (
                            ", ".join(related_names)
                            if related_names
                            else "các node liên quan trong đồ thị"
                        )
                        + "."
                    )
            explanations[concept_id] = {
                "concept_id": concept_id,
                "concept_name": _concept_name(concept),
                "chapter": concept.get("chapter", ""),
                "score": score,
                "bloom_required": bloom,
                "category": "RED",
                "source_references": citations,
                "reasons": reasons,
            }
            continue

        if wrong:
            labels = [
                f"Câu {order_map[qid]} ({qid})" if qid in order_map else qid
                for qid in wrong
            ]
            reasons.append("Trả lời sai: " + ", ".join(labels) + ".")
            for qid in wrong:
                question_label = (
                    f"Câu {order_map[qid]} ({qid})"
                    if qid in order_map else qid
                )
                visited: set[str] = set()
                pending = list(next_concepts.get(concept_id, []))
                descendants: list[str] = []
                while pending:
                    descendant = pending.pop(0)
                    if descendant in visited or descendant == concept_id:
                        continue
                    visited.add(descendant)
                    descendants.append(descendant)
                    pending.extend(next_concepts.get(descendant, []))
                descendants = [
                    item for item in descendants
                    if item in concept_map
                ]
                direct_name = f"{concept_id} ({_concept_name(concept)})"
                if descendants:
                    descendant_names = [
                        f"{item} ({_concept_name(concept_map[item])})"
                        for item in descendants
                    ]
                    reasons.append(
                        f"{question_label} sai ảnh hưởng trực tiếp tới "
                        f"{direct_name}; lỗi này có thể lan truyền tới "
                        f"{', '.join(descendant_names)}."
                    )
                else:
                    reasons.append(
                        f"{question_label} sai ảnh hưởng trực tiếp tới "
                        f"{direct_name}; không tìm thấy node kế tiếp bị lan truyền."
                    )
        elif skipped:
            labels = [
                f"Câu {order_map[qid]} ({qid})" for qid in skipped
            ]
            reasons.append("Chưa trả lời: " + ", ".join(labels) + ".")
        elif right:
            reasons.append(f"Đã trả lời đúng {len(right)} câu hỏi liên kết.")
        if concept_id not in wrong and concept_id in wrong_question_impacts:
            source_ids = wrong_questions_by_source.get(concept_id, [])
            linked_wrong_qids = wrong_question_impacts[concept_id]
            question_labels = [
                f"Câu {order_map[qid]} ({qid})"
                if qid in order_map else qid
                for qid in linked_wrong_qids
            ]
            source_names = [
                f"{item} ({_concept_name(concept_map[item])})"
                for item in source_ids if item in concept_map
            ]
            if source_names:
                reasons.append(
                    f"Node này có thể bị ảnh hưởng lan truyền do sai ở "
                    f"{', '.join(question_labels)}; lỗi ban đầu từ "
                    f"{', '.join(source_names)}."
                )
        if weak_prereqs:
            names = [
                f"{item} ({_concept_name(concept_map[item])})"
                for item in weak_prereqs if item in concept_map
            ]
            reasons.append("Kiến thức tiên quyết cần củng cố: " + ", ".join(names) + ".")
        if not reasons:
            reasons.append("Điểm được ước lượng từ dữ liệu của các câu hỏi và liên kết đồ thị.")
        if citations:
            reasons.append("Nguồn học liệu: " + " | ".join(citations[:3]))
        explanations[concept_id] = {
            "concept_id": concept_id,
            "concept_name": _concept_name(concept),
            "chapter": concept.get("chapter", ""),
            "score": score,
            "bloom_required": bloom,
            "category": "RED" if score < 0.5 else "YELLOW" if score < 0.75 else "GREEN",
            "source_references": citations,
            "reasons": reasons,
        }
    return explanations


def build_knowledge_graph_html(
    mastery_scores: dict[str, float],
    selected_chapter: str = "Tất cả",
    grade_details: list[dict[str, Any]] | None = None,
    subject_id: int | None = None,
    concepts: list[dict[str, Any]] | None = None,
    edges: list[dict[str, Any]] | None = None,
    questions: list[dict[str, Any]] | None = None,
) -> str:
    concepts, edges, _ = _data(concepts, edges, questions)
    if selected_chapter != "Tất cả":
        concepts = [concept for concept in concepts if concept.get("chapter", "") == selected_chapter]
    valid_concepts = {concept["concept_id"] for concept in concepts}
    concepts_by_id = {concept["concept_id"]: concept for concept in concepts}

    net = Network(
        height="620px",
        width="100%",
        directed=True,
        bgcolor="#FAFAFA",
        font_color="#1E1E1E",
    )
    net.set_options("""
    {
      "layout": {"hierarchical": {"enabled": false}},
      "physics": {
        "forceAtlas2Based": {
          "gravitationalConstant": -85,
          "centralGravity": 0.01,
          "springLength": 155,
          "springConstant": 0.08
        },
        "maxVelocity": 50,
        "solver": "forceAtlas2Based",
        "timestep": 0.35,
        "stabilization": {"iterations": 180}
      },
      "interaction": {"hover": true, "tooltipDelay": 60, "navigationButtons": true}
    }
    """)

    for concept_id, concept in concepts_by_id.items():
        name = _concept_name(concept)
        score = float(mastery_scores.get(concept_id, 0.5))
        background, border, _ = get_node_style(score)
        net.add_node(
            concept_id,
            label=f"{concept_id}: {shorten_name(name)}\n({score:.0%})",
            title=_tooltip_text(name),
            color={
                "background": background,
                "border": border,
                "highlight": {"background": background, "border": "#000000"},
            },
            shape="dot",
            size=26 if score < 0.5 else 21,
            font={"size": 12, "face": "Arial", "bold": True},
        )
    for edge in edges:
        if (
            _edge_type(edge) == "prerequisite"
            and edge.get("source_id") in valid_concepts
            and edge.get("target_id") in valid_concepts
        ):
            net.add_edge(
                edge["source_id"],
                edge["target_id"],
                arrows="to",
                color={"color": "#95A5A6", "highlight": "#2C3E50"},
                width=2.0,
                title=f"Tiên quyết: {edge['source_id']} → {edge['target_id']}",
            )
    return net.generate_html()
def build_draft_concept_graph_html(
    concepts: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    questions: list[dict[str, Any]],
) -> str:
    """Render a generated draft graph locally without invoking an LLM."""
    net = Network(
        height="620px",
        width="100%",
        directed=True,
        bgcolor="#FAFAFA",
        font_color="#1E1E1E",
    )
    net.set_options("""
    {
      "physics": {
        "forceAtlas2Based": {
          "gravitationalConstant": -70,
          "centralGravity": 0.015,
          "springLength": 150,
          "springConstant": 0.08
        },
        "solver": "forceAtlas2Based",
        "stabilization": {"iterations": 180}
      },
      "interaction": {"hover": true, "tooltipDelay": 60, "navigationButtons": true}
    }
    """)

    concept_ids = {str(concept.get("concept_id")) for concept in concepts}
    question_map = {str(question.get("question_id")): question for question in questions}
    linked_question_ids = {
        str(edge.get("source_id"))
        for edge in edges
        if _edge_type(edge) in {"tests", "question_concept"}
        and str(edge.get("target_id")) in concept_ids
        and str(edge.get("source_id")) in question_map
    }
    for concept in concepts:
        concept_id = str(concept.get("concept_id", ""))
        name = _concept_name(concept)
        description = str(concept.get("description", ""))
        net.add_node(
            concept_id,
            label=f"{concept_id}: {shorten_name(name)}",
            title=_tooltip_text(name + ("\n" + description if description else "")),
            color={"background": "#DCEBFA", "border": "#3478B8"},
            shape="dot",
            size=25,
            font={"size": 14, "face": "Arial", "bold": True},
        )

    for question_id in linked_question_ids:
        question = question_map[question_id]
        label = str(question.get("content", question.get("question_text", question_id)))
        net.add_node(
            question_id,
            label=f"{question_id}: {shorten_name(label, 32)}",
            title=_tooltip_text(label),
            color={"background": "#FCE8D5", "border": "#D9822B"},
            shape="box",
            size=18,
            font={"size": 11, "face": "Arial"},
        )

    for edge in edges:
        source = str(edge.get("source_id", ""))
        target = str(edge.get("target_id", ""))
        edge_type = _edge_type(edge)
        if edge_type == "prerequisite" and source in concept_ids and target in concept_ids:
            net.add_edge(
                source,
                target,
                arrows="to",
                color={"color": "#718096", "highlight": "#2C3E50"},
                title="Quan hệ tiên quyết",
                label="tiên quyết",
            )
        elif edge_type in {"tests", "question_concept"} and source in linked_question_ids and target in concept_ids:
            net.add_edge(
                source,
                target,
                arrows="to",
                color={"color": "#D9822B", "highlight": "#A85D15"},
                dashes=True,
                title="Câu hỏi kiểm tra khái niệm",
            )
    return net.generate_html()
