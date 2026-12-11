import numpy as np
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer, util


class TestQualityEvaluator:
    """
    Đánh giá chất lượng bộ đề sinh tự động trên 4 tiêu chí định lượng:
    1. Concept Coverage Score: Tỷ lệ chủ đề môn học được bao phủ.
    2. Bloom Alignment Score: Độ khớp phân phối mức độ nhận thức (Nhận biết / Thông hiểu / Vận dụng)
       so với chuẩn đầu ra yêu cầu của môn học (dùng Cosine Similarity).
    3. Grounding / Faithfulness Score: Độ bám sát học liệu gốc (chống LLM bịa đặt).
    4. Distractor Validity Score: Chất lượng phương án nhiễu (không trùng lặp, không quá ngắn/vô lý).
    """

    def __init__(self, model_name: str = "paraphrase-multilingual-MiniLM-L12-v2"):
        self.encoder = SentenceTransformer(model_name)

    def evaluate_test_suite(
        self,
        concepts: List[Dict[str, Any]],
        questions: List[Dict[str, Any]],
        edges: List[Dict[str, Any]],
        target_bloom_dist: Dict[str, float]  # VD: {"1": 0.25, "2": 0.40, "3": 0.35}
    ) -> Dict[str, Any]:
        if not concepts or not questions:
            return {"overall_score": 0.0, "passed": False, "warnings": ["Thiếu dữ liệu khái niệm hoặc câu hỏi."]}

        warnings = []

        # 1. ĐỘ BAO PHỦ KHÁI NIỆM (Concept Coverage)
        all_concept_ids = {c["concept_id"] for c in concepts}
        covered_concepts = {
            e["target_id"] for e in edges
            if e["edge_type"] == "question_concept" and e["target_id"] in all_concept_ids
        }
        coverage_score = len(covered_concepts) / len(all_concept_ids)
        missing_concepts = list(all_concept_ids - covered_concepts)
        if coverage_score < 1.0:
            warnings.append(f"Chưa bao phủ {len(missing_concepts)} khái niệm: {', '.join(missing_concepts)}.")

        # 2. ĐỘ KHỚP PHÂN PHỐI NHẬN THỨC BLOOM (Bloom Alignment)
        bloom_counts = {1: 0, 2: 0, 3: 0}
        for q in questions:
            lvl = int(q.get("bloom_level", 1))
            bloom_counts[lvl] = bloom_counts.get(lvl, 0) + 1

        total_q = len(questions)
        actual_vec = np.array([
            bloom_counts[1] / total_q,
            bloom_counts[2] / total_q,
            bloom_counts[3] / total_q
        ], dtype=float)

        target_vec = np.array([
            float(target_bloom_dist.get("1", 0.3)),
            float(target_bloom_dist.get("2", 0.4)),
            float(target_bloom_dist.get("3", 0.3))
        ], dtype=float)

        # Cosine similarity giữa phân phối thực tế và phân phối mục tiêu
        denom = (np.linalg.norm(actual_vec) * np.linalg.norm(target_vec)) + 1e-9
        bloom_alignment_score = float(np.dot(actual_vec, target_vec) / denom)

        if actual_vec[2] < target_vec[2] - 0.10:
            warnings.append(
                f"Thiếu câu hỏi Vận dụng/Phân tích: thực tế đạt {actual_vec[2]*100:.1f}% "
                f"so với yêu cầu môn học là {target_vec[2]*100:.1f}%."
            )

        # 3. ĐỘ BÁM SÁT HỌC LIỆU GỐC (Grounding / Faithfulness)
        grounding_sims = []
        ungrounded_qids = []
        for q in questions:
            snippet = (q.get("source_snippet") or "").strip()
            if not snippet:
                grounding_sims.append(0.0)
                ungrounded_qids.append(q["question_id"])
                continue

            ans_key = q["correct_answer"]
            ans_text = q["options"].get(ans_key, "")
            qa_pair = f"{q['content']} {ans_text}"

            emb_qa = self.encoder.encode(qa_pair, convert_to_tensor=True)
            emb_src = self.encoder.encode(snippet, convert_to_tensor=True)
            sim = float(util.cos_sim(emb_qa, emb_src).item())
            sim = max(0.0, min(1.0, sim))
            grounding_sims.append(sim)

            if sim < 0.45:
                ungrounded_qids.append(q["question_id"])

        grounding_score = float(np.mean(grounding_sims)) if grounding_sims else 0.0
        if ungrounded_qids:
            warnings.append(
                f"Có {len(ungrounded_qids)} câu hỏi độ bám sát học liệu thấp (<0.45): {', '.join(ungrounded_qids[:5])}."
            )

        # 4. CHẤT LƯỢNG PHƯƠNG ÁN NHIỄU (Distractor Validity)
        valid_distractor_flags = []
        for q in questions:
            opts = list(q.get("options", {}).values())
            if len(opts) < 4:
                valid_distractor_flags.append(0.0)
                continue
            # Kiểm tra trùng lặp nội dung giữa các lựa chọn
            normalized_opts = [o.strip().lower() for o in opts if o.strip()]
            unique_ratio = len(set(normalized_opts)) / 4.0
            valid_distractor_flags.append(1.0 if unique_ratio == 1.0 else 0.0)

        distractor_score = float(np.mean(valid_distractor_flags)) if valid_distractor_flags else 0.0
        if distractor_score < 1.0:
            warnings.append("Một số câu hỏi có phương án nhiễu bị trùng lặp hoặc thiếu lựa chọn.")

        # TỔNG HỢP ĐIỂM CHẤT LƯỢNG BỘ ĐỀ (Thang 100)
        overall_score = round(
            (0.30 * coverage_score +
             0.30 * bloom_alignment_score +
             0.25 * grounding_score +
             0.15 * distractor_score) * 100, 2
        )

        return {
            "overall_score": overall_score,
            "passed": bool(overall_score >= 75.0 and coverage_score >= 0.90 and actual_vec[2] >= (target_vec[2] - 0.10)),
            "metrics": {
                "concept_coverage": round(coverage_score * 100, 2),
                "bloom_alignment": round(bloom_alignment_score * 100, 2),
                "grounding_faithfulness": round(grounding_score * 100, 2),
                "distractor_validity": round(distractor_score * 100, 2)
            },
            "bloom_distribution": {
                "target": {"Nhan_biet": target_vec[0], "Thong_hieu": target_vec[1], "Van_dung": target_vec[2]},
                "actual": {"Nhan_biet": round(actual_vec[0], 3), "Thong_hieu": round(actual_vec[1], 3), "Van_dung": round(actual_vec[2], 3)}
            },
            "missing_concepts": missing_concepts,
            "warnings": warnings
        }