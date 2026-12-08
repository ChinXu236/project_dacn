import os
import fitz  # PyMuPDF
import networkx as nx
from typing import List, Dict, Any

try:
    from pptx import Presentation
except ImportError:
    Presentation = None

try:
    import docx
except ImportError:
    docx = None


def parse_uploaded_files(file_paths: List[str]) -> List[Dict[str, Any]]:
    """
    Trích xuất văn bản kèm metadata (tên file, số trang/slide) từ PDF, PPTX, DOCX.
    """
    chunks = []
    for path in file_paths:
        filename = os.path.basename(path)
        ext = os.path.splitext(filename)[1].lower()

        if ext == ".pdf":
            doc = fitz.open(path)
            for page_idx in range(len(doc)):
                text = doc[page_idx].get_text("text").strip()
                if len(text) > 40:
                    chunks.append({
                        "file": filename,
                        "page": page_idx + 1,
                        "text": text
                    })
            doc.close()

        elif ext == ".pptx" and Presentation is not None:
            prs = Presentation(path)
            for slide_idx, slide in enumerate(prs.slides):
                texts = [shape.text.strip() for shape in slide.shapes if hasattr(shape, "text") and shape.text.strip()]
                joined = "\n".join(texts)
                if len(joined) > 30:
                    chunks.append({
                        "file": filename,
                        "page": f"Slide {slide_idx + 1}",
                        "text": joined
                    })

        elif ext == ".docx" and docx is not None:
            document = docx.Document(path)
            buffer = []
            section_idx = 1
            for para in document.paragraphs:
                if para.text.strip():
                    buffer.append(para.text.strip())
                if len("\n".join(buffer)) >= 1200:
                    chunks.append({
                        "file": filename,
                        "page": f"Mục {section_idx}",
                        "text": "\n".join(buffer)
                    })
                    buffer = []
                    section_idx += 1
            if buffer:
                chunks.append({
                    "file": filename,
                    "page": f"Mục {section_idx}",
                    "text": "\n".join(buffer)
                })

    return chunks


def enforce_dag_prerequisites(prerequisite_edges: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Đảm bảo đồ thị quan hệ tiên quyết là DAG (không có chu trình Ci -> Cj -> Ci).
    Nếu phát hiện chu trình, tự động gỡ cạnh có trọng số yếu nhất.
    """
    G = nx.DiGraph()
    for e in prerequisite_edges:
        G.add_edge(e["source_id"], e["target_id"], weight=e.get("weight", 1.0))

    while not nx.is_directed_acyclic_graph(G):
        cycle = nx.find_cycle(G, orientation="original")
        # Tìm cạnh có trọng số nhỏ nhất trong chu trình để loại bỏ
        weakest_edge = min(cycle, key=lambda edge: G[edge[0]][edge[1]]["weight"])
        G.remove_edge(weakest_edge[0], weakest_edge[1])

    cleaned_edges = []
    for u, v, data in G.edges(data=True):
        cleaned_edges.append({
            "source_id": u,
            "target_id": v,
            "edge_type": "prerequisite",
            "weight": data["weight"]
        })
    return cleaned_edges