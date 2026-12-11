import os
import pickle
import numpy as np
from typing import List, Dict, Any

try:
    from graph_features import InductiveGraphBuilder
except ImportError:
    from graph_features import InductiveGraphBuilder

DATA_OUT = os.path.join(os.path.dirname(__file__), "multigraph_dataset.pkl")

SAMPLE_TOPICS = [
    "Lập trình hướng đối tượng", "Cấu trúc dữ liệu cây", "Giải thuật sắp xếp",
    "Chuẩn hóa cơ sở dữ liệu", "Giao thức TCP/IP", "Định tuyến mạng",
    "Mã hóa đối xứng AES", "Chữ ký số RSA", "Quản lý rủi ro dự án",
    "Ước lượng chi phí phần mềm", "Kiểm thử tích hợp", "Thiết kế giao diện UI",
    "Hồi quy tuyến tính", "Mạng nơ-ron tích chập", "Tối ưu hóa Gradient Descent",
    "Phân tích yêu cầu nghiệp vụ", "Biểu đồ tuần tự UML", "Quản lý tiến độ Gantt",
    "Hệ điều hành đa luồng", "Quản lý bộ nhớ ảo", "Truy vấn SQL nâng cao",
    "Lập trình bất đồng bộ", "Kiến trúc Microservices", "Bảo mật ứng dụng Web",
    "Xác thực OAuth2", "Phân tích độ phức tạp thuật toán", "Quy hoạch động",
    "Đồ thị có hướng", "Học tăng cường", "Xử lý ngôn ngữ tự nhiên",
    "Khai phá dữ liệu", "Điện toán đám mây", "Container và Docker",
    "Tích hợp liên tục CI/CD", "Quản lý cấu hình phần mềm", "Đảm bảo chất lượng QA",
    "Lập kế hoạch truyền thông", "Quản lý phạm vi dự án", "Đường găng CPM",
    "Phân rã công việc WBS", "Kiểm soát thay đổi", "Đánh giá hiệu năng hệ thống",
    "Cân bằng tải", "Bộ nhớ đệm Redis", "Giao dịch ACID"
]


def create_synthetic_subject_graph(
    num_concepts: int,
    seed: int,
    builder: InductiveGraphBuilder
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    chosen_names = rng.choice(SAMPLE_TOPICS, size=num_concepts, replace=(num_concepts > len(SAMPLE_TOPICS)))

    concepts = []
    for i in range(num_concepts):
        concepts.append({
            "concept_id": f"C{i+1:02d}",
            "name": f"{chosen_names[i]} (Chủ đề {i+1})",
            "description": f"Kiến thức cốt lõi và kỹ năng áp dụng về {chosen_names[i]}",
            "bloom_required": int(rng.choice([1, 2, 3], p=[0.25, 0.45, 0.30]))
        })

    # Tạo cạnh tiên quyết DAG (chỉ nối từ chỉ số nhỏ -> lớn để đảm bảo không có chu trình)
    edges = []
    for i in range(num_concepts):
        for j in range(i + 1, min(i + 6, num_concepts)):
            if rng.random() < 0.28:
                edges.append({
                    "source_id": f"C{i+1:02d}",
                    "target_id": f"C{j+1:02d}",
                    "edge_type": "prerequisite",
                    "weight": float(np.round(rng.uniform(0.6, 1.0), 2))
                })

    # Tạo câu hỏi (3 câu / khái niệm)
    questions = []
    q_idx = 1
    for c in concepts:
        for b in [1, 2, 3]:
            qid = f"Q{q_idx:03d}"
            q_idx += 1
            questions.append({
                "question_id": qid,
                "bloom_level": b,
                "difficulty": -1.0 + 1.0 * (b - 1) + rng.normal(0, 0.25)
            })
            edges.append({
                "source_id": qid,
                "target_id": c["concept_id"],
                "edge_type": "question_concept",
                "weight": 1.0
            })

    sem_emb = builder.encode_concepts(concepts)
    return {
        "concepts": concepts,
        "edges": edges,
        "questions": questions,
        "sem_emb": sem_emb
    }


def simulate_students_for_graph(
    graph_data: Dict[str, Any],
    num_students: int,
    seed: int,
    builder: InductiveGraphBuilder
) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    concepts = graph_data["concepts"]
    edges = graph_data["edges"]
    questions = graph_data["questions"]
    n_c = len(concepts)
    id_to_idx = {c["concept_id"]: i for i, c in enumerate(concepts)}

    # Tìm danh sách tiên quyết của từng nút
    prereqs: Dict[int, List[int]] = {i: [] for i in range(n_c)}
    for e in edges:
        if e["edge_type"] == "prerequisite":
            u, v = id_to_idx[e["source_id"]], id_to_idx[e["target_id"]]
            prereqs[v].append(u)

    q_to_c = {}
    for e in edges:
        if e["edge_type"] == "question_concept":
            q_to_c[e["source_id"]] = id_to_idx[e["target_id"]]

    samples = []
    for _ in range(num_students):
        # Năng lực nền tảng của sinh viên
        base_ability = rng.normal(0.0, 1.0)
        true_theta = np.zeros(n_c, dtype=np.float32)

        # Lan truyền năng lực theo thứ tự topo (0 -> n_c - 1)
        for i in range(n_c):
            if prereqs[i]:
                parent_mean = np.mean([true_theta[p] for p in prereqs[i]])
                true_theta[i] = 0.65 * parent_mean + 0.35 * (base_ability + rng.normal(0, 0.5))
            else:
                true_theta[i] = base_ability + rng.normal(0, 0.6)

        # Chuyển năng lực theta sang xác suất thành thạo thực tế [0, 1]
        true_mastery = 1.0 / (1.0 + np.exp(-1.5 * true_theta))

        # Sinh viên chỉ làm một tập con câu hỏi (che 30% - 60% để mô phỏng bài test nhanh)
        mask_rate = rng.uniform(0.35, 0.65)
        responses = []
        for q in questions:
            if rng.random() < mask_rate:
                continue
            c_idx = q_to_c[q["question_id"]]
            prob_correct = 1.0 / (1.0 + np.exp(-(true_theta[c_idx] - q["difficulty"])))
            is_corr = 1 if rng.random() < prob_correct else 0
            responses.append({"question_id": q["question_id"], "is_correct": is_corr})

        x, adj, _ = builder.build_graph_tensors(
            concepts, edges, responses, precomputed_sem_emb=graph_data["sem_emb"]
        )
        samples.append({
            "x": x,
            "adj": adj,
            "y": true_mastery.astype(np.float32)
        })

    return samples


def main():
    builder = InductiveGraphBuilder()
    # Tạo 5 đồ thị huấn luyện với kích thước khác nhau (15, 22, 27, 35, 45 nút)
    train_sizes = [15, 22, 27, 35, 45]
    train_samples = []
    for idx, size in enumerate(train_sizes):
        g = create_synthetic_subject_graph(size, seed=100 + idx, builder=builder)
        train_samples.extend(simulate_students_for_graph(g, num_students=400, seed=200 + idx, builder=builder))

    # Tạo 2 đồ thị hoàn toàn mới (18 nút và 32 nút) làm tập Unseen Test đánh giá Zero-shot
    unseen_samples = []
    for idx, size in enumerate([18, 32]):
        g = create_synthetic_subject_graph(size, seed=900 + idx, builder=builder)
        unseen_samples.extend(simulate_students_for_graph(g, num_students=250, seed=950 + idx, builder=builder))

    with open(DATA_OUT, "wb") as f:
        pickle.dump({"train": train_samples, "unseen_test": unseen_samples}, f)
    print(f"Đã lưu {len(train_samples)} mẫu train và {len(unseen_samples)} mẫu unseen_test tại {DATA_OUT}")


if __name__ == "__main__":
    main()