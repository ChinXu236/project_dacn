import io
import os
import sys
import xml.etree.ElementTree as ET
import zipfile
from typing import Any, Sequence

import pandas as pd

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_DIR = os.path.join(ROOT_DIR, "model_gnn")
SHARE_DATA_DIR = os.path.join(ROOT_DIR, "share_data")

if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

from model_gnn.inference import predict_mastery


def _bloom_level(difficulty: str) -> int:
    text = (difficulty or "").lower()
    if "vận dụng" in text or "phân tích" in text:
        return 3
    if "nhận biết" in text or "ghi nhớ" in text:
        return 1
    return 2


def load_default_subject() -> dict[str, Any]:
    """Load and normalize the current CSV dataset as the default subject."""
    concepts_df = pd.read_csv(os.path.join(SHARE_DATA_DIR, "concepts.csv"))
    questions_df = pd.read_csv(os.path.join(SHARE_DATA_DIR, "questions.csv"))
    edges_df = pd.read_csv(os.path.join(SHARE_DATA_DIR, "edges.csv"))

    concepts = []
    for row in concepts_df.to_dict("records"):
        references = []
        for file_key, pages_key, kind in (
            ("slide_file", "slide_pages", "slide"),
            ("textbook_file", "textbook_pages", "textbook"),
        ):
            if row.get(file_key):
                references.append({
                    "file": str(row[file_key]),
                    "pages": str(row.get(pages_key, "")),
                    "source_type": kind,
                })
        concepts.append({
            "concept_id": str(row["concept_id"]),
            "name": str(row["concept_name"]),
            "concept_name": str(row["concept_name"]),
            "description": str(row.get("description", "")),
            "chapter": str(row.get("chapter", "")),
            "bloom_required": 2,
            "doc_references": references,
        })

    questions = []
    for row in questions_df.to_dict("records"):
        questions.append({
            "question_id": str(row["question_id"]),
            "content": str(row["question_text"]),
            "question_text": str(row["question_text"]),
            "options": {
                key.upper(): str(row.get(f"option_{key}", ""))
                for key in ("a", "b", "c", "d")
            },
            "correct_answer": str(row["correct_answer"]),
            "difficulty": str(row.get("difficulty", "Thông hiểu")),
            "bloom_level": _bloom_level(str(row.get("difficulty", ""))),
            "source_snippet": "",
            "source_page": "",
        })
    edges = []
    for row in edges_df.to_dict("records"):
        edges.append({
            "source_id": str(row["source_id"]),
            "target_id": str(row["target_id"]),
            "edge_type": "question_concept" if row["relation"] == "tests" else str(row["relation"]),
            "relation": str(row["relation"]),
            "weight": float(row.get("weight", 1.0)),
        })
    return {
        "subject_id": 1,
        "subject_name": "Quản lý dự án CNTT",
        "description": "Bộ dữ liệu mặc định được nạp từ share_data/.",
        "concepts": concepts,
        "edges": edges,
        "questions": questions,
        "documents": [],
        "bloom_target": {"1": 0.3, "2": 0.4, "3": 0.3},
        "quality_report": None,
    }


def _uploaded_text(uploaded_file: Any) -> list[tuple[str, str]]:
    filename = os.path.basename(uploaded_file.name)
    extension = os.path.splitext(filename)[1].lower()
    payload = uploaded_file.getvalue()
    if extension == ".pdf":
        import fitz

        with fitz.open(stream=payload, filetype="pdf") as document:
            return [
                (str(index + 1), page.get_text("text").strip())
                for index, page in enumerate(document)
                if page.get_text("text").strip()
            ]
    if extension == ".pptx":
        from pptx import Presentation

        presentation = Presentation(io.BytesIO(payload))
        return [
            (
                f"Slide {index + 1}",
                "\n".join(
                    shape.text.strip()
                    for shape in slide.shapes
                    if hasattr(shape, "text") and shape.text.strip()
                ),
            )
            for index, slide in enumerate(presentation.slides)
            if any(hasattr(shape, "text") and shape.text.strip() for shape in slide.shapes)
        ]
    if extension == ".docx":
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            document_xml = archive.read("word/document.xml")
        root = ET.fromstring(document_xml)
        namespace = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        paragraphs = []
        for paragraph in root.findall(".//w:p", namespace):
            text = "".join(node.text or "" for node in paragraph.findall(".//w:t", namespace))
            if text.strip():
                paragraphs.append(text.strip())
        text = "\n".join(paragraphs)
        return [("Tài liệu", text)] if text else []
    raise ValueError(f"Định dạng không được hỗ trợ: {extension}")


def _metric_report(
    concepts: list[dict],
    questions: list[dict],
    edges: list[dict],
    bloom_target: dict[str, float],
) -> dict[str, Any]:
    concept_ids = {concept["concept_id"] for concept in concepts}
    covered_ids = {
        edge["target_id"] for edge in edges
        if edge["edge_type"] == "question_concept" and edge["target_id"] in concept_ids
    }
    coverage = len(covered_ids) / len(concept_ids) if concept_ids else 0.0
    counts = {level: 0 for level in (1, 2, 3)}
    for question in questions:
        counts[int(question["bloom_level"])] += 1
    total = max(1, len(questions))
    actual = {str(level): counts[level] / total for level in (1, 2, 3)}
    target = {str(level): float(bloom_target.get(str(level), 0.0)) for level in (1, 2, 3)}
    alignment = max(
        0.0,
        1.0 - sum(abs(actual[key] - target[key]) for key in target) / 2.0,
    )
    grounding = (
        sum(bool(question.get("source_snippet")) for question in questions) / len(questions)
        if questions else 0.0
    )
    distractors = []
    for question in questions:
        options = [str(value).strip().casefold() for value in question.get("options", {}).values()]
        distractors.append(
            min(1.0, len(set(options)) / 4.0) if len(options) == 4 and all(options) else 0.0
        )
    distractor_validity = sum(distractors) / len(distractors) if distractors else 0.0
    metrics = {
        "concept_coverage": round(coverage * 100, 2),
        "bloom_alignment": round(alignment * 100, 2),
        "grounding_faithfulness": round(grounding * 100, 2),
        "distractor_validity": round(distractor_validity * 100, 2),
    }
    overall_score = round(
        metrics["concept_coverage"] * 0.30
        + metrics["bloom_alignment"] * 0.30
        + metrics["grounding_faithfulness"] * 0.25
        + metrics["distractor_validity"] * 0.15,
        2,
    )
    warnings = []
    if len(covered_ids) < len(concept_ids):
        warnings.append(f"Còn {len(concept_ids) - len(covered_ids)} khái niệm chưa có câu hỏi liên kết.")
    if actual["3"] + 0.10 < target["3"]:
        warnings.append(
            f"Thiếu câu Vận dụng: thực tế {actual['3']:.0%}, mục tiêu {target['3']:.0%}."
        )
    if grounding < 1:
        warnings.append("Một số câu hỏi chưa có trích dẫn học liệu.")
    if distractor_validity < 1:
        warnings.append("Một số câu có phương án nhiễu trùng lặp hoặc thiếu lựa chọn.")
    return {
        "metrics": metrics,
        "overall_score": overall_score,
        "passed": (
            overall_score >= 75
            and coverage >= 0.9
            and actual["3"] + 0.10 >= target["3"]
        ),
        "bloom_distribution": {"target": target, "actual": actual},
        "warnings": warnings,
    }


def generate_and_evaluate_subject(
    subject_name: str,
    description: str,
    uploaded_files: Sequence[Any] | None,
    bloom_target: dict[str, float],
) -> dict[str, Any]:
    """Build a reviewable subject dataset from uploaded documents and score its quality."""
    if not subject_name.strip():
        raise ValueError("Vui lòng nhập tên môn học.")
    if set(bloom_target) != {"1", "2", "3"}:
        raise ValueError("Cấu hình Bloom cần đủ các mức 1, 2, 3.")
    if abs(sum(float(value) for value in bloom_target.values()) - 1.0) > 0.001:
        raise ValueError("Tổng tỷ lệ Bloom phải bằng 100%.")

    chunks = []
    documents = []
    warnings = []
    for uploaded_file in uploaded_files or []:
        filename = os.path.basename(uploaded_file.name)
        payload = uploaded_file.getvalue()
        documents.append({"filename": filename, "content": payload})
        if os.path.splitext(filename)[1].lower() not in {".pdf", ".pptx", ".docx"}:
            warnings.append(f"Bỏ qua {filename}: chỉ nhận PDF, PPTX hoặc DOCX.")
            continue
        for page, text in _uploaded_text(uploaded_file):
            clean_text = " ".join(text.split())
            if clean_text:
                chunks.append({"filename": filename, "page": page, "text": clean_text})
    if not chunks:
        raise ValueError("Không trích xuất được văn bản. Hãy tải tài liệu PDF, PPTX hoặc DOCX có nội dung.")

    concepts = []
    edges = []
    questions = []
    for index, chunk in enumerate(chunks, start=1):
        concept_id = f"K{index:02d}"
        name = f"{os.path.splitext(chunk['filename'])[0]} — Nội dung {index}"
        snippet = chunk["text"][:700]
        concepts.append({
            "concept_id": concept_id,
            "name": name,
            "concept_name": name,
            "description": snippet[:240],
            "chapter": chunk["filename"],
            "bloom_required": 2,
            "doc_references": [{
                "file": chunk["filename"], "pages": chunk["page"], "snippet": snippet,
            }],
        })
        if index > 1:
            edges.append({
                "source_id": f"K{index - 1:02d}",
                "target_id": concept_id,
                "edge_type": "prerequisite",
                "relation": "prerequisite",
                "weight": 1.0,
            })
        for bloom_level in (1, 2, 3):
            question_id = f"Q{len(questions) + 1:03d}"
            questions.append({
                "question_id": question_id,
                "content": (
                    f"Mức {bloom_level}: Nội dung nào được nêu trong tài liệu "
                    f"{chunk['filename']} ({chunk['page']})?"
                ),
                "question_text": (
                    f"Mức {bloom_level}: Nội dung nào được nêu trong tài liệu "
                    f"{chunk['filename']} ({chunk['page']})?"
                ),
                "options": {
                    "A": snippet[:260],
                    "B": "Nội dung không được đề cập trong đoạn trích.",
                    "C": "Kết luận trái ngược với thông tin trong đoạn trích.",
                    "D": "Không có phương án nào liên quan đến học liệu.",
                },
                "correct_answer": "A",
                "difficulty": {1: "Nhận biết", 2: "Thông hiểu", 3: "Vận dụng"}[bloom_level],
                "bloom_level": bloom_level,
                "explanation": "Câu hỏi mẫu được tạo để giảng viên rà soát trước khi sử dụng.",
                "source_snippet": snippet,
                "source_page": chunk["page"],
            })
            edges.append({
                "source_id": question_id,
                "target_id": concept_id,
                "edge_type": "question_concept",
                "relation": "tests",
                "weight": 1.0,
            })
    report = _metric_report(concepts, questions, edges, bloom_target)
    report["warnings"] = warnings + report["warnings"]
    return {
        "subject_name": subject_name.strip(),
        "description": description.strip(),
        "bloom_target": {key: float(value) for key, value in bloom_target.items()},
        "concepts": concepts,
        "edges": edges,
        "questions": questions,
        "documents": documents,
        "quality_report": report,
    }


def run_gnn_diagnosis(
    grade_details: list[dict[str, Any]],
    concepts: list[dict[str, Any]] | None = None,
    edges: list[dict[str, Any]] | None = None,
    questions: list[dict[str, Any]] | None = None,
    use_default_gnn: bool = True,
) -> dict[str, float]:
    student_answers = {
        item["question_id"]: 1.0 if item["is_correct"] else 0.0
        for item in grade_details
    }
    concept_ids = {concept["concept_id"] for concept in (concepts or [])}
    default_ids = {f"C{index:02d}" for index in range(1, 28)}
    default_question_ids = {f"Q{index:02d}" for index in range(1, 121)}
    if (
        use_default_gnn
        and concept_ids == default_ids
        and set(student_answers).issubset(default_question_ids)
    ):
        try:
            return predict_mastery(student_answers)
        except (FileNotFoundError, RuntimeError, ValueError, KeyError):
            pass

    answers = student_answers
    links: dict[str, list[tuple[float, float]]] = {}
    for edge in edges or []:
        if edge.get("relation", edge.get("edge_type")) not in {"tests", "question_concept"}:
            continue
        question_id, concept_id = edge["source_id"], edge["target_id"]
        if question_id in answers:
            links.setdefault(concept_id, []).append(
                (answers[question_id], max(0.0, float(edge.get("weight", 1.0))))
            )
    scores = {}
    for concept in concepts or []:
        concept_id = concept["concept_id"]
        linked = links.get(concept_id, [])
        total_weight = sum(weight for _, weight in linked)
        scores[concept_id] = (
            sum(answer * weight for answer, weight in linked) / total_weight
            if total_weight else 0.5
        )
    return scores


def build_demo_user_answers(
    questions: list[dict[str, Any]], edges: list[dict[str, Any]] | None = None
) -> dict[str, str]:
    if edges is None:
        edges_df = pd.read_csv(os.path.join(SHARE_DATA_DIR, "edges.csv"))
        edges = [
            {
                "source_id": row["source_id"],
                "target_id": row["target_id"],
                "relation": row["relation"],
            }
            for row in edges_df.to_dict("records")
        ]
    q_to_concepts: dict[str, set[str]] = {}
    for edge in edges:
        if edge.get("relation", edge.get("edge_type")) in {"tests", "question_concept"}:
            q_to_concepts.setdefault(edge["source_id"], set()).add(edge["target_id"])
    weak_targets = {"C05", "C08", "C12", "C21"}
    all_concepts = {concept for values in q_to_concepts.values() for concept in values}
    if not weak_targets.intersection(all_concepts):
        weak_targets = set(sorted(all_concepts)[::4])
    active_questions = questions[:-5] if len(questions) > 15 else questions
    answers = {}
    for question in active_questions:
        options = question.get("options") or {
            key: question.get(f"option_{key.lower()}", "")
            for key in ("A", "B", "C", "D")
        }
        correct = question.get("correct_answer", "A")
        if q_to_concepts.get(question["question_id"], set()) & weak_targets:
            answers[question["question_id"]] = next(
                (option for option in ("A", "B", "C", "D") if option != correct),
                correct,
            )
        else:
            answers[question["question_id"]] = correct
    return answers
