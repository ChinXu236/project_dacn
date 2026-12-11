import numpy as np
import torch
from typing import List, Dict, Any, Tuple
from sentence_transformers import SentenceTransformer

FEATURE_DIM = 390  # 384 (MiniLM) + 3 (Cấu trúc) + 3 (Trạng thái làm bài)


class InductiveGraphBuilder:
    def __init__(self, model_name: str = "paraphrase-multilingual-MiniLM-L12-v2"):
        self.encoder = SentenceTransformer(model_name)
        self._embed_cache: Dict[str, np.ndarray] = {}

    def encode_concepts(self, concepts: List[Dict[str, Any]]) -> np.ndarray:
        """Tạo ma trận ngữ nghĩa (N, 384) cho danh sách khái niệm của môn bất kỳ."""
        texts = []
        for c in concepts:
            raw = f"{c['name']}: {c.get('description', '')}".strip()
            texts.append(raw)

        embeddings = self.encoder.encode(texts, normalize_embeddings=True)
        return np.array(embeddings, dtype=np.float32)

    def build_graph_tensors(
        self,
        concepts: List[Dict[str, Any]],
        edges: List[Dict[str, Any]],
        user_responses: List[Dict[str, Any]],
        precomputed_sem_emb: np.ndarray = None
    ) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
        """
        Chuyển dữ liệu thô của 1 môn học + 1 phiên làm bài thành Tensor cho GAT:
        - x: Tensor (N, 390)
        - adj: Tensor (N, N) ma trận kề có trọng số + self-loop (gồm cả 2 chiều tiên quyết để lan truyền ngược/xuôi)
        - concept_ids: Danh sách ID khái niệm tương ứng từng hàng
        """
        n_nodes = len(concepts)
        concept_ids = [c["concept_id"] for c in concepts]
        id_to_idx = {cid: idx for idx, cid in enumerate(concept_ids)}

        # 1. Semantic embeddings (N, 384)
        if precomputed_sem_emb is not None:
            sem_emb = precomputed_sem_emb
        else:
            sem_emb = self.encode_concepts(concepts)

        # 2. Xây dựng ma trận kề từ các cạnh prerequisite (N, N)
        adj = np.eye(n_nodes, dtype=np.float32)  # Self-loop
        in_deg = np.zeros(n_nodes, dtype=np.float32)
        out_deg = np.zeros(n_nodes, dtype=np.float32)

        q_to_concepts: Dict[str, List[Tuple[int, float]]] = {}

        for e in edges:
            etype = e["edge_type"]
            src = e["source_id"]
            tgt = e["target_id"]
            w = float(e.get("weight", 1.0))

            if etype == "prerequisite" and src in id_to_idx and tgt in id_to_idx:
                u, v = id_to_idx[src], id_to_idx[tgt]
                adj[u, v] = max(adj[u, v], w)
                adj[v, u] = max(adj[v, u], 0.5 * w)  # Lan truyền hai chiều yếu hơn ở chiều ngược
                out_deg[u] += 1.0
                in_deg[v] += 1.0

            elif etype == "question_concept" and tgt in id_to_idx:
                q_to_concepts.setdefault(src, []).append((id_to_idx[tgt], w))

        # 3. Đặc trưng cấu trúc (N, 3)
        max_deg = max(float(n_nodes - 1), 1.0)
        struct_feats = np.zeros((n_nodes, 3), dtype=np.float32)
        for i, c in enumerate(concepts):
            struct_feats[i, 0] = in_deg[i] / max_deg
            struct_feats[i, 1] = out_deg[i] / max_deg
            struct_feats[i, 2] = float(c.get("bloom_required", 2)) / 3.0

        # 4. Đặc trưng trạng thái làm bài (N, 3)
        total_weight_per_node = np.zeros(n_nodes, dtype=np.float32)
        for _, c_list in q_to_concepts.items():
            for idx, w in c_list:
                total_weight_per_node[idx] += w

        answered_weight = np.zeros(n_nodes, dtype=np.float32)
        correct_weight = np.zeros(n_nodes, dtype=np.float32)

        for resp in user_responses:
            qid = resp["question_id"]
            is_corr = float(resp["is_correct"])
            for idx, w in q_to_concepts.get(qid, []):
                answered_weight[idx] += w
                correct_weight[idx] += w * is_corr

        perf_feats = np.zeros((n_nodes, 3), dtype=np.float32)
        for i in range(n_nodes):
            if answered_weight[i] > 0:
                perf_feats[i, 0] = correct_weight[i] / answered_weight[i]  # weighted_acc
                perf_feats[i, 1] = min(answered_weight[i] / max(total_weight_per_node[i], 1e-5), 1.0)
                perf_feats[i, 2] = 1.0  # is_observed
            else:
                perf_feats[i, 0] = 0.5  # Prior trung tính khi chưa làm câu nào
                perf_feats[i, 1] = 0.0
                perf_feats[i, 2] = 0.0

        x = np.concatenate([sem_emb, struct_feats, perf_feats], axis=1)
        return torch.tensor(x, dtype=torch.float32), torch.tensor(adj, dtype=torch.float32), concept_ids