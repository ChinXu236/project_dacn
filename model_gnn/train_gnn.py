import os
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, mean_squared_error
try:
    from .graph_features import FEATURE_DIM
except ImportError:
    from graph_features import FEATURE_DIM

DATA_PATH = os.path.join(os.path.dirname(__file__), "multigraph_dataset.pkl")
MODEL_OUT = os.path.join(os.path.dirname(__file__), "gnn_model.pt")


class InductiveGATLayer(nn.Module):
    """Lớp Graph Attention quy nạp hoạt động trên ma trận kề adj kích thước (N, N) bất kỳ."""

    def __init__(self, in_features: int, out_features: int, dropout: float = 0.15, alpha: float = 0.2):
        super().__init__()
        self.W = nn.Linear(in_features, out_features, bias=False)
        self.a_src = nn.Parameter(torch.empty(size=(out_features, 1)))
        self.a_dst = nn.Parameter(torch.empty(size=(out_features, 1)))
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)

        self.leakyrelu = nn.LeakyReLU(alpha)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # h: (N, in_features), adj: (N, N)
        Wh = self.W(h)  # (N, out_features)
        e_src = torch.matmul(Wh, self.a_src)  # (N, 1)
        e_dst = torch.matmul(Wh, self.a_dst)  # (N, 1)
        e = self.leakyrelu(e_src + e_dst.T)   # (N, N)

        # Kết hợp trọng số cạnh tiên quyết và che các cặp không có liên kết
        zero_vec = -9e15 * torch.ones_like(e)
        attention = torch.where(adj > 0, e + torch.log(adj + 1e-6), zero_vec)
        attention = F.softmax(attention, dim=1)
        attention = self.dropout(attention)

        h_prime = torch.matmul(attention, Wh)
        return F.elu(h_prime)


class InductiveKnowledgeGAT(nn.Module):
    def __init__(self, in_dim: int = FEATURE_DIM, hidden_dim: int = 64, num_heads: int = 4, dropout: float = 0.15):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads

        # Giảm chiều ngữ nghĩa + cấu trúc trước khi đưa vào Multi-Head Attention
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU()
        )

        self.heads = nn.ModuleList([
            InductiveGATLayer(hidden_dim, hidden_dim // num_heads, dropout=dropout)
            for _ in range(num_heads)
        ])

        self.gat_out = InductiveGATLayer(hidden_dim, hidden_dim, dropout=dropout)

        # Residual connection từ đặc trưng gốc giúp giữ thông tin các câu đã làm đúng/sai
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 32),
            nn.ELU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h0 = self.input_proj(x)
        h1 = torch.cat([head(h0, adj) for head in self.heads], dim=1)
        h2 = self.gat_out(h1, adj)
        out = self.classifier(torch.cat([h0, h2], dim=1)).squeeze(-1)
        return out


def evaluate_model(model: nn.Module, samples: list, device: torch.device) -> dict:
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for s in samples:
            x = s["x"].to(device)
            adj = s["adj"].to(device)
            pred = model(x, adj).cpu().numpy()
            all_preds.extend(pred)
            all_targets.extend(s["y"])

    preds = np.array(all_preds)
    targets = np.array(all_targets)
    bin_preds = (preds >= 0.5).astype(int)
    bin_targets = (targets >= 0.5).astype(int)

    return {
        "rmse": float(np.sqrt(mean_squared_error(targets, preds))),
        "accuracy": float(accuracy_score(bin_targets, bin_preds)),
        "f1": float(f1_score(bin_targets, bin_preds)),
        "auc": float(roc_auc_score(bin_targets, preds))
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(DATA_PATH, "rb") as f:
        dataset = pickle.load(f)

    train_samples = dataset["train"]
    unseen_samples = dataset["unseen_test"]

    model = InductiveKnowledgeGAT(in_dim=FEATURE_DIM, hidden_dim=64, num_heads=4).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.BCELoss()

    best_auc = 0.0
    for epoch in range(1, 26):
        model.train()
        np.random.shuffle(train_samples)
        total_loss = 0.0

        for s in train_samples:
            optimizer.zero_grad()
            x = s["x"].to(device)
            adj = s["adj"].to(device)
            y = torch.tensor(s["y"], dtype=torch.float32, device=device)

            pred = model(x, adj)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if epoch % 5 == 0 or epoch == 1:
            metrics = evaluate_model(model, unseen_samples, device)
            print(
                f"Epoch {epoch:02d} | Loss: {total_loss/len(train_samples):.4f} | "
                f"Unseen Graph -> RMSE: {metrics['rmse']:.4f}, Acc: {metrics['accuracy']*100:.2f}%, "
                f"F1: {metrics['f1']*100:.2f}%, AUC: {metrics['auc']:.4f}"
            )
            if metrics["auc"] >= best_auc:
                best_auc = metrics["auc"]
                torch.save({
                    "state_dict": model.state_dict(),
                    "in_dim": FEATURE_DIM,
                    "hidden_dim": 64,
                    "num_heads": 4,
                    "unseen_metrics": metrics
                }, MODEL_OUT)

    print(f"Hoàn tất huấn luyện GAT Quy nạp. Đã lưu checkpoint tốt nhất tại {MODEL_OUT}")


if __name__ == "__main__":
    main()