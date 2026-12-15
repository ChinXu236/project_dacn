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
        question_map.update({question["question_id"]: question for question in quiz_questions})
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

    explanations = {}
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
        if wrong:
            labels = [
                f"Câu {order_map[qid]} ({qid})" if qid in order_map else qid
                for qid in wrong
            ]
            reasons.append("Trả lời sai: " + ", ".join(labels) + ".")
        elif skipped:
            labels = [
                f"Câu {order_map[qid]} ({qid})" for qid in skipped
            ]
            reasons.append("Chưa trả lời: " + ", ".join(labels) + ".")
        elif right:
            reasons.append(f"Đã trả lời đúng {len(right)} câu hỏi liên kết.")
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
            title=escape(name),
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
            title=escape(name + ("\n" + description if description else "")),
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
            title=escape(label),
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
