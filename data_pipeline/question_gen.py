import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai import OpenAI

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None

from database import create_subject, init_db, save_subject_knowledge_graph
from doc_ingestion import enforce_dag_prerequisites, parse_uploaded_files
from test_evaluator import TestQualityEvaluator


def _load_local_env() -> None:
    """Load provider keys from the project-root .env without overriding the process environment."""
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key not in {"GROQ_API_KEY", "GEMINI_API_KEY"}:
            continue
        value = value.strip().strip('"').strip("'")
        if value:
            os.environ.setdefault(key, value)


_load_local_env()


def _clean_json_text(raw_text: str) -> str:
    text = raw_text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def _tokenize_words(s: str) -> List[str]:
    """Tách từ chữ/số (bỏ ký tự đặc biệt, dấu đầu dòng slide) để so khớp độ phủ từ vựng."""
    return re.findall(r"\w+", _norm(s))


def _sample_chunks(chunks: List[Dict[str, Any]], n: int = 25) -> List[Dict[str, Any]]:
    """Lấy mẫu đều trên toàn bộ chiều dài tài liệu thay vì chỉ cắt các trang đầu."""
    if len(chunks) <= n:
        return chunks
    step = max(1, len(chunks) // n)
    return chunks[::step][:n]


def locate_snippet(snippet: str, chunks: List[Dict[str, Any]], min_word_overlap: float = 0.75) -> Optional[Dict[str, Any]]:
    """
    Kiểm chứng đoạn trích dẫn của LLM có thực sự tồn tại trong tài liệu gốc hay không:
    - Tầng 1: Khớp chính xác chuỗi con chuẩn hóa (hoặc 60 ký tự đầu tiên).
    - Tầng 2: Kiểm tra tỷ lệ từ vựng trong snippet xuất hiện trong cùng một chunk (>= 75%),
      xử lý trường hợp slide PDF bị dính ký tự xuống dòng hoặc LLM chỉnh nhẹ dấu câu.
    """
    s = _norm(snippet)
    if len(s) < 20:
        return None
    probe = s[:60]

    # Tầng 1: Khớp chuỗi con trực tiếp
    exact_match = next((c for c in chunks if s in _norm(c["text"]) or probe in _norm(c["text"])), None)
    if exact_match:
        return exact_match

    # Tầng 2: Khớp độ chồng lấp từ vựng trên từng trang/slide gốc
    snip_words = _tokenize_words(s)
    if len(snip_words) < 5:
        return None
    snip_set = set(snip_words)

    best_chunk = None
    best_ratio = 0.0
    for c in chunks:
        chunk_words = set(_tokenize_words(c["text"]))
        if not chunk_words:
            continue
        overlap_ratio = len(snip_set & chunk_words) / len(snip_set)
        if overlap_ratio >= min_word_overlap and overlap_ratio > best_ratio:
            best_ratio = overlap_ratio
            best_chunk = c

    return best_chunk


def _valid_question(q: Dict[str, Any]) -> bool:
    """Kiểm tra tính hợp lệ của câu hỏi do LLM sinh ra."""
    opts = q.get("options") or {}
    if not isinstance(opts, dict) or set(opts.keys()) != set("ABCD"):
        return False
    if not str(q.get("content", "")).strip():
        return False
    if len({_norm(str(v)) for v in opts.values() if str(v).strip()}) < 4:
        return False
    return str(q.get("correct_answer", "")).strip().upper() in opts


def shuffle_options(q: Dict[str, Any], rng: random.Random) -> None:
    """Xáo ngẫu nhiên thứ tự 4 phương án A/B/C/D và cập nhật lại correct_answer."""
    letters = "ABCD"
    correct_text = q["options"][q["correct_answer"]]
    items = [q["options"][k] for k in letters]
    rng.shuffle(items)
    q["options"] = dict(zip(letters, items))
    q["correct_answer"] = letters[items.index(correct_text)]


class SubjectKnowledgePipeline:
    """
    Pipeline xây dựng đồ thị tri thức và bộ câu hỏi trắc nghiệm đa môn học:
    1. Đọc tài liệu (.pdf, .pptx, .docx) -> chunks kèm số trang/slide.
    2. Trích xuất Concepts & đồ thị tiên quyết DAG.
    3. Sinh bộ câu hỏi theo từng cụm concept gắn mức Bloom (1, 2, 3), kiểm chứng trích dẫn & xáo đáp án.
    4. Chạy TestQualityEvaluator; tự động sinh bù câu hỏi cho đến khi đạt chuẩn.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        groq_api_key: Optional[str] = None,
        gemini_api_key: Optional[str] = None,
        model_name: str = "llama-3.3-70b-versatile",
        fallback_models: Optional[List[str]] = None,
        seed: int = 42,
    ):
        # Tự động nhận diện loại key nếu giao diện truyền qua tham số api_key chung
        raw_key = (api_key or "").strip()
        detected_groq = raw_key if raw_key.startswith("gsk_") else ""
        detected_gemini = raw_key if raw_key and not raw_key.startswith("gsk_") else ""

        self.groq_key = (groq_api_key or detected_groq or os.getenv("GROQ_API_KEY", "")).strip()
        self.gemini_key = (gemini_api_key or detected_gemini or os.getenv("GEMINI_API_KEY", "")).strip()

        if not self.groq_key and not self.gemini_key:
            raise ValueError(
                "Thiếu khóa API (GROQ_API_KEY hoặc GEMINI_API_KEY). "
                "Hãy truyền api_key hoặc đặt biến môi trường GROQ_API_KEY / GEMINI_API_KEY."
            )

        self.groq_client = (
            OpenAI(
                base_url="https://api.groq.com/openai/v1",
                api_key=self.groq_key,
                timeout=30.0,
            )
            if self.groq_key
            else None
        )

        self.gemini_client = (
            genai.Client(api_key=self.gemini_key, http_options={"timeout": 30000})
            if (self.gemini_key and genai is not None)
            else None
        )

        self.model_name = model_name
        default_chain: List[str] = []
        if self.groq_client:
            try:
                avail = [
                    m.id
                    for m in self.groq_client.models.list().data
                    if not any(
                        bad in m.id.lower()
                        for bad in ["whisper", "guard", "tts", "embed", "orpheus", "safeguard"]
                    )
                ]
                preferred = [
                    model_name,
                    "llama-3.3-70b-versatile",
                    "meta-llama/llama-4-scout-17b-16e-instruct",
                    "meta-llama/llama-4-maverick-17b-128e-instruct",
                    "qwen/qwen3-32b",
                    "openai/gpt-oss-120b",
                    "openai/gpt-oss-20b",
                ]
                ordered = [m for m in preferred if m in avail] + [m for m in avail if m not in preferred]
                default_chain.extend(f"groq:{m}" for m in ordered[:4])
            except Exception:
                default_chain.extend([
                    "groq:llama-3.3-70b-versatile",
                    "groq:openai/gpt-oss-20b",
                ])

        if self.gemini_client:
            default_chain.extend([
                "gemini:gemini-2.5-flash-lite",
                "gemini:gemini-2.0-flash",
            ])

        raw_fallbacks = fallback_models or default_chain
        self.fallback_models = list(dict.fromkeys(raw_fallbacks))
        self.evaluator = TestQualityEvaluator()
        self.rng = random.Random(seed)

    def _generate_json(self, prompt: str, retries: int = 1) -> Any:
        errors: List[str] = []
        for entry in self.fallback_models:
            if ":" in entry:
                provider, current_model = entry.split(":", 1)
            else:
                provider = "groq" if self.groq_client else "gemini"
                current_model = entry

            for _ in range(retries):
                try:
                    print(f"   -> Đang gọi [{provider.upper()}] {current_model}...")
                    if provider == "groq" and self.groq_client:
                        response = self.groq_client.chat.completions.create(
                            model=current_model,
                            messages=[
                                {
                                    "role": "system",
                                    "content": "Bạn là trợ lý học thuật chuyên xuất dữ liệu JSON thuần túy, chính xác và đầy đủ.",
                                },
                                {"role": "user", "content": prompt},
                            ],
                            response_format={"type": "json_object"},
                            temperature=0.3,
                        )
                        raw_text = response.choices[0].message.content or ""
                        return json.loads(_clean_json_text(raw_text))

                    if provider == "gemini" and self.gemini_client and types is not None:
                        response = self.gemini_client.models.generate_content(
                            model=current_model,
                            contents=prompt,
                            config=types.GenerateContentConfig(
                                response_mime_type="application/json",
                                temperature=0.3,
                            ),
                        )
                        return json.loads(_clean_json_text(response.text))

                except Exception as exc:
                    err_msg = f"{current_model}: {str(exc)[:140]}"
                    errors.append(err_msg)
                    print(f"   [Chuyển model] {err_msg}")
                    time.sleep(1.5)
                    break

        raise RuntimeError(f"Gọi LLM thất bại trên tất cả model: {' | '.join(errors)}")

    def extract_concepts_and_prerequisites(
        self,
        subject_name: str,
        chunks: List[Dict[str, Any]],
        max_concepts: int = 16,
    ) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Trích xuất danh sách khái niệm phủ đều toàn bộ tài liệu và cạnh tiên quyết DAG."""
        sampled = _sample_chunks(chunks, n=25)
        combined_context = "\n\n".join(
            f"[{c['file']} - Trang/Slide {c['page']}]\n{c['text'][:450]}"
            for c in sampled
        )

        prompt = f"""
Bạn là chuyên gia thiết kế chương trình đào tạo đại học cho môn học "{subject_name}".
Dựa vào các trích đoạn rải đều từ đầu đến cuối tài liệu dưới đây, hãy trích xuất từ 8 đến {max_concepts} khái niệm/chủ đề cốt lõi (C01, C02, ...) và các quan hệ tiên quyết giữa chúng.

Yêu cầu đầu ra JSON nghiêm ngặt theo cấu trúc:
{{
  "concepts": [
    {{
      "concept_id": "C01",
      "name": "Tên khái niệm ngắn gọn",
      "description": "Mô tả phạm vi kiến thức cốt lõi",
      "bloom_required": 2,
      "source_file": "Tên file tài liệu chứa khái niệm",
      "source_page": "Số trang hoặc slide"
    }}
  ],
  "prerequisites": [
    {{
      "source_id": "C01",
      "target_id": "C02",
      "weight": 0.9
    }}
  ]
}}
Lưu ý:
- bloom_required: 1 (Nhận biết định nghĩa), 2 (Thông hiểu quy trình), 3 (Vận dụng/Tính toán/Phân tích tình huống).
- source_id phải là kiến thức nền tảng cần học trước target_id.
- Đảm bảo đồ thị liên thông thành một mạng lưới thống nhất: mọi khái niệm (đặc biệt là khái niệm nhập môn C01) đều có đường nối đến phần còn lại, tránh tạo ra các cụm nút bị cô lập tách rời.

TÀI LIỆU MÔN HỌC:
{combined_context}
"""
        data = self._generate_json(prompt)
        raw_concepts = data.get("concepts", [])
        raw_prereqs = data.get("prerequisites", [])

        concepts: List[Dict[str, Any]] = []
        valid_cids = set()
        for idx, c in enumerate(raw_concepts, 1):
            name = str(c.get("name", "")).strip()
            if not name:
                continue
            cid = f"C{len(concepts) + 1:02d}"
            valid_cids.add(cid)

            src_file = str(c.get("source_file", "")).strip()
            src_page = str(c.get("source_page", "")).strip()
            matched_snippet = ""
            for ch in chunks:
                if ch["file"] == src_file and str(ch["page"]) == src_page:
                    matched_snippet = ch["text"][:650]
                    break
            if not matched_snippet and chunks:
                fallback_ch = sampled[min(idx - 1, len(sampled) - 1)]
                src_file = fallback_ch["file"]
                src_page = str(fallback_ch["page"])
                matched_snippet = fallback_ch["text"][:650]

            concepts.append({
                "concept_id": cid,
                "name": name,
                "description": str(c.get("description", "")).strip(),
                "bloom_required": int(c.get("bloom_required", 2)),
                "doc_references": [
                    {
                        "file": src_file,
                        "pages": src_page,
                        "snippet": matched_snippet,
                    }
                ],
            })

        filtered_prereqs = [
            {
                "source_id": e["source_id"],
                "target_id": e["target_id"],
                "edge_type": "prerequisite",
                "weight": float(e.get("weight", 0.85)),
            }
            for e in raw_prereqs
            if isinstance(e, dict)
            and e.get("source_id") in valid_cids
            and e.get("target_id") in valid_cids
            and e["source_id"] != e["target_id"]
        ]
        clean_prereqs = enforce_dag_prerequisites(filtered_prereqs)
        return concepts, clean_prereqs

    def _generate_questions_batch(
        self,
        subject_name: str,
        target_concepts: List[Dict[str, Any]],
        all_chunks: List[Dict[str, Any]],
        bloom_target: Dict[str, float],
        num_questions: int,
        start_index: int = 1,
        force_bloom_level: Optional[int] = None,
    ) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]:
        """Sinh một lô nhỏ câu hỏi, kiểm chứng trích dẫn chống bịa và xáo đáp án."""
        concept_context = "\n\n".join(
            f"- {c['concept_id']} ({c['name']}): {c['description']}\n"
            f"  Học liệu gốc ({c['doc_references'][0]['file']} - {c['doc_references'][0]['pages']}): "
            f"{c['doc_references'][0]['snippet'][:550]}"
            for c in target_concepts
        )

        bloom_instruction = (
            f"TẤT CẢ các câu hỏi trong đợt này BẮT BUỘC ở mức Bloom {force_bloom_level} "
            f"({'Vận dụng / Phân tích tình huống thực tế hoặc tính toán' if force_bloom_level == 3 else 'Thông hiểu / Nhận biết'})."
            if force_bloom_level
            else f"Phân bổ tỷ lệ mức Bloom theo mục tiêu: Mức 1 (Nhớ) ~ {int(bloom_target.get('1', 0.25)*100)}%, "
                 f"Mức 2 (Hiểu) ~ {int(bloom_target.get('2', 0.40)*100)}%, "
                 f"Mức 3 (Vận dụng/Phân tích tình huống) ~ {int(bloom_target.get('3', 0.35)*100)}%."
        )

        prompt = f"""
Bạn là giảng viên ra đề thi đại học cho môn "{subject_name}".
Hãy biên soạn đúng {num_questions} câu hỏi trắc nghiệm 4 lựa chọn (A, B, C, D) phủ đều các khái niệm sau:

{concept_context}

YÊU CẦU BẮT BUỘC:
1. {bloom_instruction}
2. Câu hỏi mức 3 (Vận dụng) phải đặt ra tình huống thực tế, bài toán xử lý sự cố hoặc tính toán cụ thể dựa trên lý thuyết trong học liệu, KHÔNG hỏi định nghĩa suông.
3. 4 phương án A, B, C, D phải khác nhau hoàn toàn, độ dài tương đương, phương án nhiễu hợp lý.
4. Mỗi câu hỏi PHẢI chép nguyên văn 1-2 câu từ "Học liệu gốc" ở trên làm căn cứ vào trường "source_snippet" (không tự diễn giải lại).

Trả về JSON theo cấu trúc:
{{
  "questions": [
    {{
      "concept_ids": ["C01"],
      "content": "Nội dung câu hỏi...",
      "options": {{
        "A": "Phương án A",
        "B": "Phương án B",
        "C": "Phương án C",
        "D": "Phương án D"
      }},
      "correct_answer": "B",
      "explanation": "Giải thích ngắn gọn tại sao B đúng",
      "bloom_level": 3,
      "source_snippet": "Trích đoạn nguyên văn chép từ học liệu gốc"
    }}
  ]
}}
"""
        data = self._generate_json(prompt)
        raw_qs = data.get("questions", [])
        valid_cids = {c["concept_id"] for c in target_concepts}

        questions: List[Dict[str, Any]] = []
        qc_edges: List[Dict[str, Any]] = []
        unverified_count = 0

        for idx, q in enumerate(raw_qs):
            if not isinstance(q, dict) or not _valid_question(q):
                continue

            q["correct_answer"] = str(q["correct_answer"]).strip().upper()
            q["options"] = {k: str(q["options"][k]).strip() for k in "ABCD"}
            shuffle_options(q, self.rng)

            qid = f"Q{start_index + len(questions):03d}"
            cids = list(dict.fromkeys(cid for cid in q.get("concept_ids", []) if cid in valid_cids))
            if not cids:
                cids = [target_concepts[idx % len(target_concepts)]["concept_id"]]

            raw_snippet = str(q.get("source_snippet", "")).strip()
            matched_chunk = locate_snippet(raw_snippet, all_chunks)
            if matched_chunk:
                verified = True
                final_snippet = raw_snippet
                source_page = f"{matched_chunk['file']} (tr.{matched_chunk['page']})"
            else:
                verified = False
                unverified_count += 1
                first_c = next(c for c in target_concepts if c["concept_id"] == cids[0])
                final_snippet = first_c["doc_references"][0]["snippet"]
                source_page = f"{first_c['doc_references'][0]['file']} (tr.{first_c['doc_references'][0]['pages']}) [Chưa khớp nguyên văn]"

            questions.append({
                "question_id": qid,
                "content": str(q["content"]).strip(),
                "options": q["options"],
                "correct_answer": q["correct_answer"],
                "explanation": str(q.get("explanation", "")).strip(),
                "bloom_level": int(force_bloom_level or q.get("bloom_level", 2)),
                "source_snippet": final_snippet,
                "source_page": source_page,
                "verified": verified,
            })

            n_c = len(cids)
            weights = [round(1.0 / n_c, 4) for _ in range(n_c)]
            weights[-1] = round(1.0 - sum(weights[:-1]), 4)
            for cid, w in zip(cids, weights):
                qc_edges.append({
                    "source_id": qid,
                    "target_id": cid,
                    "edge_type": "question_concept",
                    "weight": w,
                })

        return questions, qc_edges, unverified_count

    def build_subject_from_files(
        self,
        subject_name: str,
        file_paths: List[str],
        bloom_target: Optional[Dict[str, float]] = None,
        questions_per_concept: int = 3,
        description: str = "",
        max_repair_rounds: int = 2,
    ) -> Dict[str, Any]:
        """Chạy trọn vẹn quy trình sinh bộ đề theo từng cụm concept, kiểm định và lưu SQLite."""
        init_db()
        target_dist = bloom_target or {"1": 0.25, "2": 0.40, "3": 0.35}

        chunks = parse_uploaded_files(file_paths)
        if not chunks:
            raise ValueError("Không trích xuất được nội dung văn bản từ các tài liệu đã tải lên.")

        concepts, prereq_edges = self.extract_concepts_and_prerequisites(subject_name, chunks)
        questions: List[Dict[str, Any]] = []
        qc_edges: List[Dict[str, Any]] = []
        total_unverified = 0

        batch_size = 4
        for i in range(0, len(concepts), batch_size):
            if i > 0:
                time.sleep(2.0)  # Giãn nhịp 2 giây giữa các lô để tránh vượt trần token/phút của gói miễn phí
            concept_group = concepts[i : i + batch_size]
            batch_q_count = len(concept_group) * questions_per_concept
            b_qs, b_edges, b_unver = self._generate_questions_batch(
                subject_name=subject_name,
                target_concepts=concept_group,
                all_chunks=chunks,
                bloom_target=target_dist,
                num_questions=batch_q_count,
                start_index=len(questions) + 1,
            )
            questions.extend(b_qs)
            qc_edges.extend(b_edges)
            total_unverified += b_unver

        for _ in range(max_repair_rounds):
            report = self.evaluator.evaluate_test_suite(
                concepts=concepts,
                questions=questions,
                edges=prereq_edges + qc_edges,
                target_bloom_dist=target_dist,
            )
            if report["passed"]:
                break

            if report["missing_concepts"]:
                time.sleep(2.0)
                missing_objs = [c for c in concepts if c["concept_id"] in report["missing_concepts"]]
                extra_qs, extra_edges, extra_unver = self._generate_questions_batch(
                    subject_name=subject_name,
                    target_concepts=missing_objs,
                    all_chunks=chunks,
                    bloom_target=target_dist,
                    num_questions=len(missing_objs) * 2,
                    start_index=len(questions) + 1,
                )
                questions.extend(extra_qs)
                qc_edges.extend(extra_edges)
                total_unverified += extra_unver

            actual_vandung = report["bloom_distribution"]["actual"]["Van_dung"]
            target_vandung = report["bloom_distribution"]["target"]["Van_dung"]
            if actual_vandung < target_vandung - 0.08:
                time.sleep(2.0)
                applied_concepts = [c for c in concepts if c.get("bloom_required", 2) >= 3] or concepts
                need_more = max(3, int((target_vandung - actual_vandung) * len(questions)) + 2)
                extra_qs, extra_edges, extra_unver = self._generate_questions_batch(
                    subject_name=subject_name,
                    target_concepts=applied_concepts,
                    all_chunks=chunks,
                    bloom_target=target_dist,
                    num_questions=need_more,
                    start_index=len(questions) + 1,
                    force_bloom_level=3,
                )
                questions.extend(extra_qs)
                qc_edges.extend(extra_edges)
                total_unverified += extra_unver

        final_edges = prereq_edges + qc_edges
        final_report = self.evaluator.evaluate_test_suite(
            concepts=concepts,
            questions=questions,
            edges=final_edges,
            target_bloom_dist=target_dist,
        )
        final_report["snippet_verification"] = {
            "total_questions": len(questions),
            "verified_exact_snippets": len(questions) - total_unverified,
            "unverified_snippets": total_unverified,
        }

        subject_id = create_subject(
            subject_name=subject_name,
            bloom_target=target_dist,
            description=description,
        )
        save_subject_knowledge_graph(
            subject_id=subject_id,
            concepts=concepts,
            edges=final_edges,
            questions=questions,
            quality_report=final_report,
        )

        return {
            "subject_id": subject_id,
            "subject_name": subject_name,
            "num_concepts": len(concepts),
            "num_questions": len(questions),
            "num_edges": len(final_edges),
            "quality_report": final_report,
        }


if __name__ == "__main__":
    import glob

    sample_pdfs = sorted(glob.glob("docs/Slide_Bai[1-2].pdf"))
    if sample_pdfs and (os.getenv("GROQ_API_KEY") or os.getenv("GEMINI_API_KEY")):
        pipeline = SubjectKnowledgePipeline()
        summary = pipeline.build_subject_from_files(
            subject_name="Demo Nhập môn QLDA (Bài 1-2)",
            file_paths=sample_pdfs,
            questions_per_concept=2,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print("Đặt biến môi trường GROQ_API_KEY (hoặc GEMINI_API_KEY) rồi chạy `python data_pipeline/question_gen.py` để test sinh đề tự động.")
