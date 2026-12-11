import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from database import create_subject, init_db, save_subject_knowledge_graph
from doc_ingestion import enforce_dag_prerequisites, parse_uploaded_files
from test_evaluator import TestQualityEvaluator

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
SHARE_DIR = ROOT_DIR / "share_data"
DOCS_DIR = ROOT_DIR / "docs"

# Ánh xạ đầy đủ các nhãn độ khó/Bloom từ questions.csv sang thang Bloom (1: Nhớ, 2: Hiểu, 3: Vận dụng)
DIFFICULTY_TO_BLOOM = {
    "Nhớ": 1,
    "Nhận biết": 1,
    "Biết": 1,
    "Dễ": 1,
    "Hiểu": 2,
    "Thông hiểu": 2,
    "Trung bình": 2,
    "Vận dụng": 3,
    "Phân tích": 3,
    "Khó": 3,
}


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _build_doc_lookup() -> Dict[tuple, str]:
    pdf_files = [str(p) for p in sorted(DOCS_DIR.glob("*.pdf"))]
    if not pdf_files:
        return {}
    chunks = parse_uploaded_files(pdf_files)
    return {(c["file"], str(c["page"])): c["text"] for c in chunks}


def _parse_page_numbers(page_str: str) -> List[int]:
    """Trích xuất toàn bộ danh sách số trang từ chuỗi dạng '3, 5-8 (mục 2)'."""
    if not page_str:
        return []
    cleaned = re.sub(r"\(.*?\)", "", str(page_str))
    pages = []
    for part in cleaned.split(","):
        part = part.strip()
        if "-" in part:
            bounds = part.split("-", 1)
            if bounds[0].strip().isdigit() and bounds[1].strip().isdigit():
                a, b = int(bounds[0]), int(bounds[1])
                if a <= b:
                    pages.extend(range(a, b + 1))
        elif part.isdigit():
            pages.append(int(part))
    return sorted(set(pages))


def _collect_range_snippet(
    doc_lookup: Dict[tuple, str],
    file_name: str,
    page_str: str,
    fallback: str = "",
    max_chars: int = 1200,
) -> str:
    """Nối nội dung tất cả các trang thuộc phạm vi của concept thay vì chỉ lấy trang đầu tiên."""
    if not file_name or not page_str:
        return fallback[:max_chars]
    pages = _parse_page_numbers(page_str)
    texts = [doc_lookup[(file_name, str(p))] for p in pages if (file_name, str(p)) in doc_lookup]
    joined = "\n".join(texts).strip()
    return joined[:max_chars] if joined else fallback[:max_chars]


def migrate_qlda_subject() -> int:
    print("1. Khởi tạo schema database đa môn học (dacn_multisubject.db)...")
    init_db()

    # Tỷ lệ Bloom mục tiêu tham chiếu theo chuẩn đầu ra đề cương môn QLDA CNTT (MAN104):
    # 25% Nhớ khái niệm (CLO1), 40% Thông hiểu quy trình (CLO2), 35% Vận dụng tính toán CPM/EVM/NPV (CLO3)
    bloom_target = {"1": 0.25, "2": 0.40, "3": 0.35}
    subject_id = create_subject(
        subject_name="Quản lý dự án Công nghệ thông tin",
        bloom_target=bloom_target,
        description=(
            "Bộ dữ liệu chuẩn 27 khái niệm và 120 câu hỏi trắc nghiệm môn QLDA CNTT (MAN104). "
            "Phân phối Bloom mục tiêu (25/40/35) trích từ ma trận CLO đề cương chi tiết học phần."
        ),
    )
    print(f"   -> Đã tạo/cập nhật môn học với subject_id = {subject_id}")

    print("2. Đọc chỉ mục tài liệu PDF từ thư mục docs/...")
    doc_lookup = _build_doc_lookup()

    raw_concepts = _read_csv(SHARE_DIR / "concepts.csv")
    raw_questions = _read_csv(SHARE_DIR / "questions.csv")
    raw_edges = _read_csv(SHARE_DIR / "edges.csv")

    # Thống kê nhãn độ khó thực tế trong questions.csv
    diff_counter = Counter(row.get("difficulty", "").strip() for row in raw_questions)
    print(f"   -> Phân bổ nhãn 'difficulty' gốc trong questions.csv: {dict(diff_counter)}")

    # Chuẩn hóa Edges & xác định concept chính có weight cao nhất cho từng câu hỏi
    prereq_raw: List[Dict[str, Any]] = []
    qc_edges: List[Dict[str, Any]] = []
    question_main_concept: Dict[str, str] = {}
    question_max_weight: Dict[str, float] = {}

    for row in raw_edges:
        src = row["source_id"].strip()
        tgt = row["target_id"].strip()
        rel = (row.get("relation") or row.get("relation_type") or "").strip().lower()
        w = float(row.get("weight", 1.0))

        if src.startswith("C") and tgt.startswith("C") or "prereq" in rel:
            prereq_raw.append({
                "source_id": src,
                "target_id": tgt,
                "edge_type": "prerequisite",
                "weight": w,
            })
        elif src.startswith("Q") and tgt.startswith("C") or "test" in rel:
            qc_edges.append({
                "source_id": src,
                "target_id": tgt,
                "edge_type": "question_concept",
                "weight": w,
            })
            if src not in question_main_concept or w > question_max_weight[src]:
                question_main_concept[src] = tgt
                question_max_weight[src] = w

    clean_prereqs = enforce_dag_prerequisites(prereq_raw)
    all_edges = clean_prereqs + qc_edges

    # Xác định các concept có chứa câu hỏi Vận dụng (Bloom 3) để nâng bloom_required = 3
    q_bloom_map: Dict[str, int] = {}
    concepts_with_vandung = set()
    for row in raw_questions:
        qid = row["question_id"].strip()
        diff_label = row.get("difficulty", "Hiểu").strip()
        b_lvl = DIFFICULTY_TO_BLOOM.get(diff_label, 2)
        q_bloom_map[qid] = b_lvl
        if b_lvl >= 3 and qid in question_main_concept:
            concepts_with_vandung.add(question_main_concept[qid])

    # Chuẩn hóa Concepts kèm toàn bộ trích đoạn trang slide/giáo trình
    concepts_payload: List[Dict[str, Any]] = []
    concept_ref_map: Dict[str, Dict[str, str]] = {}

    for row in raw_concepts:
        cid = row["concept_id"].strip()
        slide_file = row.get("slide_file", "").strip()
        slide_pages = row.get("slide_pages", "").strip()
        tb_file = row.get("textbook_file", "").strip()
        tb_pages = row.get("textbook_pages", "").strip()

        slide_snippet = _collect_range_snippet(doc_lookup, slide_file, slide_pages, fallback=row.get("description", ""))
        tb_snippet = _collect_range_snippet(doc_lookup, tb_file, tb_pages, fallback="")
        combined_snippet = f"{slide_snippet}\n{tb_snippet}".strip()[:1400]

        concept_ref_map[cid] = {
            "file": slide_file,
            "page": slide_pages,
            "snippet": combined_snippet,
        }

        concepts_payload.append({
            "concept_id": cid,
            "name": row["concept_name"].strip(),
            "description": f"[{row.get('chapter', '').strip()}] {row.get('description', '').strip()}",
            "bloom_required": 3 if cid in concepts_with_vandung else 2,
            "doc_references": [
                {
                    "file": slide_file,
                    "pages": slide_pages,
                    "textbook": tb_file,
                    "textbook_pages": tb_pages,
                    "snippet": combined_snippet,
                }
            ],
        })

    # Chuẩn hóa Questions
    questions_payload: List[Dict[str, Any]] = []
    for row in raw_questions:
        qid = row["question_id"].strip()
        bloom_lvl = q_bloom_map[qid]
        linked_cid = question_main_concept.get(qid, "C01")
        ref_info = concept_ref_map.get(linked_cid, {"file": "", "page": "", "snippet": ""})

        questions_payload.append({
            "question_id": qid,
            "content": row["question_text"].strip(),
            "options": {
                "A": row["option_a"].strip(),
                "B": row["option_b"].strip(),
                "C": row["option_c"].strip(),
                "D": row["option_d"].strip(),
            },
            "correct_answer": row["correct_answer"].strip().upper(),
            "explanation": row.get("explanation", "").strip(),
            "bloom_level": bloom_lvl,
            "source_snippet": ref_info["snippet"],
            "source_page": f"{ref_info['file']} (tr.{ref_info['page']})" if ref_info["file"] else "",
        })

    print("3. Chạy kiểm định chất lượng bộ đề (TestQualityEvaluator)...")
    evaluator = TestQualityEvaluator()
    quality_report = evaluator.evaluate_test_suite(
        concepts=concepts_payload,
        questions=questions_payload,
        edges=all_edges,
        target_bloom_dist=bloom_target,
    )

    save_subject_knowledge_graph(
        subject_id=subject_id,
        concepts=concepts_payload,
        edges=all_edges,
        questions=questions_payload,
        quality_report=quality_report,
    )

    print("4. Hoàn tất Migrate! Kết quả kiểm định bộ đề mặc định:")
    print(json.dumps(quality_report, ensure_ascii=False, indent=2))
    return subject_id


if __name__ == "__main__":
    migrate_qlda_subject()