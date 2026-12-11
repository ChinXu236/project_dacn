import os
import torch
from typing import List, Dict, Any
from .graph_features import InductiveGraphBuilder, FEATURE_DIM
from .train_gnn import InductiveKnowledgeGAT

MODEL_PATH = os.path.join(os.path.dirname(__file__), "gnn_model.pt")


class ZeroShotMasteryPredictor:
    def __init__(self, model_path: str = MODEL_PATH):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.builder = InductiveGraphBuilder()

        checkpoint = torch.load(model_path, map_location=self.device)
        self.model = InductiveKnowledgeGAT(
            in_dim=checkpoint.get("in_dim", FEATURE_DIM),
            hidden_dim=checkpoint.get("hidden_dim", 64),
            num_heads=checkpoint.get("num_heads", 4)
        ).to(self.device)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()

    def predict_mastery(
        self,
        concepts: List[Dict[str, Any]],
        edges: List[Dict[str, Any]],
        user_responses: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Suy luận xác suất thành thạo cho từng khái niệm của môn học bất kỳ.
        Trả về danh sách khớp trực tiếp với bảng gnn_mastery_scores trong SQLite.
        """
        if not concepts:
            return []

        x, adj, concept_ids = self.builder.build_graph_tensors(concepts, edges, user_responses)
        with torch.no_grad():
            probs = self.model(x.to(self.device), adj.to(self.device)).cpu().numpy()

        results = []
        for cid, prob in zip(concept_ids, probs):
            p = float(round(float(prob), 4))
            if p < 0.50:
                status = "weak"
            elif p < 0.75:
                status = "moderate"
            else:
                status = "mastered"

            results.append({
                "concept_id": cid,
                "mastery_prob": p,
                "status": status
            })
        return results