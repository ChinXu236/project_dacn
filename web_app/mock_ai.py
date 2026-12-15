from functools import lru_cache
import math
import os
import sys
import tempfile
from typing import Any, Protocol, Sequence

import pandas as pd

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SHARE_DATA_DIR = os.path.join(ROOT_DIR, "share_data")

if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)


class MasteryPredictor(Protocol):
    def predict_mastery(
        self,
        concepts: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        user_responses: list[dict[str, Any]],
    ) -> list[dict[str, Any]]: ...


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

    concepts: list[dict[str, Any]] = []
    for row in concepts_df.to_dict("records"):
        references: list[dict[str, str]] = []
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

    questions: list[dict[str, Any]] = []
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
    edges: list[dict[str, Any]] = []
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


def generate_and_evaluate_subject(
    subject_name: str,
    description: str,
    uploaded_files: Sequence[Any] | None,
    bloom_target: dict[str, float],
) -> dict[str, Any]:
    """Generate a subject with the document-grounded Gemini pipeline."""
    if not subject_name.strip():
        raise ValueError("Vui lòng nhập tên môn học.")
    if set(bloom_target) != {"1", "2", "3"}:
        raise ValueError("Cấu hình Bloom cần đủ các mức 1, 2, 3.")
    if abs(sum(float(value) for value in bloom_target.values()) - 1.0) > 0.001:
        raise ValueError("Tổng tỷ lệ Bloom phải bằng 100%.")

    documents: list[dict[str, Any]] = []
    allowed_extensions = {".pdf", ".pptx", ".docx"}
    paths: list[str] = []
    with tempfile.TemporaryDirectory() as working_dir:
        for index, uploaded_file in enumerate(uploaded_files or []):
            filename = os.path.basename(str(uploaded_file.name))
            extension = os.path.splitext(filename)[1].lower()
            if extension not in allowed_extensions:
                raise ValueError(f"Định dạng không được hỗ trợ: {extension}")
            payload = uploaded_file.getvalue()
            documents.append({"filename": filename, "content": payload})
            file_dir = os.path.join(working_dir, str(index))
            os.makedirs(file_dir)
            path = os.path.join(file_dir, filename)
            with open(path, "wb") as target:
                target.write(payload)
            paths.append(path)

        if not paths:
            raise ValueError("Hãy tải ít nhất một tài liệu PDF, PPTX hoặc DOCX.")

        pipeline_dir = os.path.join(ROOT_DIR, "data_pipeline")
        if pipeline_dir not in sys.path:
            sys.path.insert(0, pipeline_dir)
        from data_pipeline.doc_ingestion import parse_uploaded_files
        from data_pipeline.question_gen import SubjectKnowledgePipeline

        class WebSubjectKnowledgePipeline(SubjectKnowledgePipeline):
            def generate_questions_batch(
                self,
                subject_name: str,
                target_concepts: list[dict[str, Any]],
                all_chunks: list[dict[str, Any]],
                bloom_target: dict[str, float],
                num_questions: int,
                start_index: int = 1,
                force_bloom_level: int | None = None,
            ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
                return self._generate_questions_batch(
                    subject_name,
                    target_concepts,
                    all_chunks,
                    bloom_target,
                    num_questions,
                    start_index,
                    force_bloom_level,
                )

        chunks: list[dict[str, Any]] = parse_uploaded_files(paths)
        if not chunks:
            raise ValueError(
                "Không trích xuất được văn bản. Hãy tải tài liệu có nội dung đọc được."
            )

        pipeline = WebSubjectKnowledgePipeline()
        concepts, prerequisite_edges = pipeline.extract_concepts_and_prerequisites(
            subject_name, chunks
        )
        if not concepts:
            raise RuntimeError("Pipeline không trích xuất được khái niệm từ học liệu.")
        questions: list[dict[str, Any]] = []
        question_edges: list[dict[str, Any]] = []
        total_unverified = 0
        questions_per_concept = 3
        batch_size = 4
        for index in range(0, len(concepts), batch_size):
            concept_group = concepts[index : index + batch_size]
            batch_questions, batch_edges, unverified = pipeline.generate_questions_batch(
                subject_name=subject_name,
                target_concepts=concept_group,
                all_chunks=chunks,
                bloom_target=bloom_target,
                num_questions=len(concept_group) * questions_per_concept,
                start_index=len(questions) + 1,
            )
            questions.extend(batch_questions)
            question_edges.extend(batch_edges)
            total_unverified += unverified

        if not questions:
            raise RuntimeError("Pipeline không tạo được câu hỏi từ học liệu.")

        for _ in range(2):
            report: dict[str, Any] = pipeline.evaluator.evaluate_test_suite(
                concepts=concepts,
                questions=questions,
                edges=prerequisite_edges + question_edges,
                target_bloom_dist=bloom_target,
            )
            if report["passed"]:
                break

            if report["missing_concepts"]:
                missing_concept_rows = [
                    concept for concept in concepts
                    if concept["concept_id"] in report["missing_concepts"]
                ]
                extra_questions, extra_edges, unverified = pipeline.generate_questions_batch(
                    subject_name=subject_name,
                    target_concepts=missing_concept_rows,
                    all_chunks=chunks,
                    bloom_target=bloom_target,
                    num_questions=len(missing_concept_rows) * 2,
                    start_index=len(questions) + 1,
                )
                questions.extend(extra_questions)
                question_edges.extend(extra_edges)
                total_unverified += unverified

            actual_application = report["bloom_distribution"]["actual"]["Van_dung"]
            target_application = report["bloom_distribution"]["target"]["Van_dung"]
            if actual_application < target_application - 0.08:
                application_concepts = [
                    concept for concept in concepts
                    if concept.get("bloom_required", 2) >= 3
                ] or concepts
                additional_count = max(
                    3,
                    int((target_application - actual_application) * len(questions)) + 2,
                )
                extra_questions, extra_edges, unverified = pipeline.generate_questions_batch(
                    subject_name=subject_name,
                    target_concepts=application_concepts,
                    all_chunks=chunks,
                    bloom_target=bloom_target,
                    num_questions=additional_count,
                    start_index=len(questions) + 1,
                    force_bloom_level=3,
                )
                questions.extend(extra_questions)
                question_edges.extend(extra_edges)
                total_unverified += unverified

        edges = prerequisite_edges + question_edges
        report = pipeline.evaluator.evaluate_test_suite(
            concepts=concepts,
            questions=questions,
            edges=edges,
            target_bloom_dist=bloom_target,
        )
        report["snippet_verification"] = {
            "total_questions": len(questions),
            "verified_exact_snippets": len(questions) - total_unverified,
            "unverified_snippets": total_unverified,
        }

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


@lru_cache(maxsize=1)
def _get_mastery_predictor() -> MasteryPredictor:
    from model_gnn.inference import ZeroShotMasteryPredictor

    return ZeroShotMasteryPredictor()


def run_gnn_diagnosis(
    grade_details: list[dict[str, Any]],
    concepts: list[dict[str, Any]],
    edges: list[dict[str, Any]],
) -> dict[str, float]:
    if not concepts:
        raise ValueError("Môn học chưa có khái niệm để chẩn đoán.")
    if not grade_details:
        raise ValueError("Bài làm chưa có câu trả lời để chẩn đoán.")

    user_responses: list[dict[str, Any]] = [
        {
            "question_id": str(item["question_id"]),
            "is_correct": float(bool(item["is_correct"])),
        }
        for item in grade_details
    ]
    predictions = _get_mastery_predictor().predict_mastery(
        concepts, edges, user_responses
    )
    scores = {
        str(prediction["concept_id"]): float(prediction["mastery_prob"])
        for prediction in predictions
    }
    concept_ids = {str(concept["concept_id"]) for concept in concepts}
    if set(scores) != concept_ids:
        raise RuntimeError("Mô hình GNN không trả về điểm cho toàn bộ khái niệm.")
    if any(not math.isfinite(score) or not 0.0 <= score <= 1.0 for score in scores.values()):
        raise RuntimeError("Mô hình GNN trả về điểm thành thạo không hợp lệ.")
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
    answers: dict[str, str] = {}
    for question in active_questions:
        correct = question.get("correct_answer", "A")
        if q_to_concepts.get(question["question_id"], set()) & weak_targets:
            answers[question["question_id"]] = next(
                (option for option in ("A", "B", "C", "D") if option != correct),
                correct,
            )
        else:
            answers[question["question_id"]] = correct
    return answers
