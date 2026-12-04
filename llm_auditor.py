import json
import math
import re
from pathlib import Path
import numpy as np


COCO_JSON_PATH = Path("annotations/instances_default.json")
METRICS_JSON_PATH = Path("annotations/training_metrics.json")


class LocalVectorStore:
    """Lightweight local vector index using hashed n-gram embeddings + cosine similarity."""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.chunks: list[dict] = []
        self.embeddings: np.ndarray | None = None

    def _embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = re.findall(r"[a-z0-9_]+", text.lower())
        if not tokens:
            return vec
        for tok in tokens:
            idx = hash(tok) % self.dim
            vec[idx] += 1.0
        for i in range(len(tokens) - 1):
            bigram = f"{tokens[i]}_{tokens[i + 1]}"
            idx = hash(bigram) % self.dim
            vec[idx] += 0.5
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec

    def add_chunks(self, chunks: list[dict]) -> None:
        self.chunks = chunks
        if not chunks:
            self.embeddings = np.zeros((0, self.dim), dtype=np.float32)
            return
        matrix = [self._embed(c["text"]) for c in chunks]
        self.embeddings = np.vstack(matrix)

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        if self.embeddings is None or len(self.chunks) == 0:
            return []
        q_vec = self._embed(query)
        scores = self.embeddings @ q_vec
        top_indices = np.argsort(-scores)[:top_k]
        results = []
        for idx in top_indices:
            item = dict(self.chunks[int(idx)])
            item["score"] = round(float(scores[int(idx)]), 4)
            results.append(item)
        return results


def build_audit_chunks(
    coco_path: Path = COCO_JSON_PATH,
    metrics_path: Path = METRICS_JSON_PATH,
) -> tuple[list[dict], dict, dict]:
    """Load COCO JSON and training metrics and split them into retrievable chunks."""
    with open(coco_path, "r", encoding="utf-8") as f:
        coco_data = json.load(f)

    metrics_data: dict = {}
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics_data = json.load(f)

    images = coco_data.get("images", [])
    annotations = coco_data.get("annotations", [])
    categories = coco_data.get("categories", [])

    cat_map = {c["id"]: c["name"] for c in categories}
    areas = [float(a.get("area", a["bbox"][2] * a["bbox"][3])) for a in annotations]
    boxes_per_image: dict[int, int] = {img["id"]: 0 for img in images}
    for ann in annotations:
        img_id = ann.get("image_id")
        if img_id in boxes_per_image:
            boxes_per_image[img_id] += 1

    zero_box_images = sum(1 for cnt in boxes_per_image.values() if cnt == 0)
    mean_area = float(np.mean(areas)) if areas else 0.0
    median_area = float(np.median(areas)) if areas else 0.0
    min_area = float(np.min(areas)) if areas else 0.0
    max_area = float(np.max(areas)) if areas else 0.0

    chunks = [
        {
            "id": "coco_overview",
            "source": str(coco_path),
            "text": (
                f"Dataset overview: {len(images)} images, {len(annotations)} total bounding boxes, "
                f"{len(categories)} category ({', '.join(cat_map.values())}). "
                f"Images with zero detected boxes: {zero_box_images}."
            ),
        },
        {
            "id": "bbox_area_summary",
            "source": str(coco_path),
            "text": (
                f"Bounding box pixel areas: min={min_area:.1f} px^2, median={median_area:.1f} px^2, "
                f"mean={mean_area:.1f} px^2, max={max_area:.1f} px^2."
            ),
        },
    ]

    if metrics_data:
        history = metrics_data.get("history", [])
        final_ep = history[-1] if history else {}
        chunks.append(
            {
                "id": "training_summary",
                "source": str(metrics_path),
                "text": (
                    f"Model {metrics_data.get('model', 'CustomCNN')} completed "
                    f"{metrics_data.get('epochs_completed', len(history))} epochs with "
                    f"best_val_loss={metrics_data.get('best_val_loss', 'N/A')}. "
                    f"Final epoch stats: {final_ep}."
                ),
            }
        )

    return chunks, coco_data, metrics_data


# --- Custom Python Tools Callable by the Auditor ---

def tool_compute_bbox_area_stats(coco_data: dict) -> dict:
    """Parse COCO annotations and calculate detailed bounding-box area statistics."""
    annotations = coco_data.get("annotations", [])
    areas: list[float] = []
    for ann in annotations:
        bbox = ann.get("bbox", [0, 0, 0, 0])
        area = float(ann.get("area", float(bbox[2]) * float(bbox[3])))
        areas.append(area)

    if not areas:
        return {"count": 0, "min_area": 0.0, "max_area": 0.0, "mean_area": 0.0, "median_area": 0.0}

    arr = np.array(areas, dtype=np.float64)
    return {
        "count": len(areas),
        "min_area_px2": round(float(np.min(arr)), 2),
        "median_area_px2": round(float(np.median(arr)), 2),
        "mean_area_px2": round(float(np.mean(arr)), 2),
        "max_area_px2": round(float(np.max(arr)), 2),
    }


def tool_audit_small_boxes_and_imbalance(
    coco_data: dict,
    area_threshold_px2: float = 2500.0,
) -> dict:
    """Identify suspiciously small bounding boxes and check class/sample balance."""
    images = coco_data.get("images", [])
    annotations = coco_data.get("annotations", [])
    categories = coco_data.get("categories", [])

    small_boxes = []
    category_counts: dict[str, int] = {c["name"]: 0 for c in categories}
    cat_id_to_name = {c["id"]: c["name"] for c in categories}

    for ann in annotations:
        bbox = ann.get("bbox", [0, 0, 0, 0])
        area = float(ann.get("area", float(bbox[2]) * float(bbox[3])))
        cat_name = cat_id_to_name.get(ann.get("category_id"), "unknown")
        category_counts[cat_name] = category_counts.get(cat_name, 0) + 1

        if area < area_threshold_px2:
            small_boxes.append(
                {
                    "annotation_id": ann.get("id"),
                    "image_id": ann.get("image_id"),
                    "area_px2": round(area, 2),
                    "bbox": bbox,
                }
            )

    img_box_counts = {img["id"]: 0 for img in images}
    for ann in annotations:
        img_id = ann.get("image_id")
        if img_id in img_box_counts:
            img_box_counts[img_id] += 1

    images_without_boxes = sum(1 for v in img_box_counts.values() if v == 0)
    images_with_boxes = len(images) - images_without_boxes

    return {
        "area_threshold_px2": area_threshold_px2,
        "suspiciously_small_box_count": len(small_boxes),
        "sample_small_boxes": small_boxes[:5],
        "category_annotation_counts": category_counts,
        "images_with_boxes": images_with_boxes,
        "images_without_boxes": images_without_boxes,
        "class_imbalance_note": (
            "Single foreground category ('industrial_robotic_arm') with zero negative/background "
            "category in COCO annotations; check images_without_boxes for unannotated frames."
        ),
    }


def route_and_answer_query(
    question: str,
    store: LocalVectorStore,
    coco_data: dict,
    metrics_data: dict,
) -> dict:
    """RAG retrieval + Python tool dispatcher answering natural-language audit queries."""
    retrieved = store.retrieve(question, top_k=3)
    q_lower = question.lower()

    tool_used = None
    tool_output = None

    if any(k in q_lower for k in ("small", "imbalance", "tiny", "balance", "category")):
        tool_used = "tool_audit_small_boxes_and_imbalance"
        tool_output = tool_audit_small_boxes_and_imbalance(coco_data, area_threshold_px2=2500.0)
    elif any(k in q_lower for k in ("area", "size", "bbox", "bounding")):
        tool_used = "tool_compute_bbox_area_stats"
        tool_output = tool_compute_bbox_area_stats(coco_data)

    context_lines = [f"- [{c['id']}] {c['text']}" for c in retrieved]
    answer_parts = [
        f"Question: {question}",
        "Retrieved Grounding Chunks:",
        *context_lines,
    ]

    if tool_used is not None:
        answer_parts.append(f"Tool Invoked: {tool_used}")
        answer_parts.append(f"Tool Result: {json.dumps(tool_output)}")

    if metrics_data and ("train" in q_lower or "loss" in q_lower or "epoch" in q_lower):
        answer_parts.append(
            f"Training Summary: best_val_loss={metrics_data.get('best_val_loss')} "
            f"across {metrics_data.get('epochs_completed')} epochs."
        )

    return {
        "question": question,
        "retrieved_chunks": retrieved,
        "tool_used": tool_used,
        "tool_output": tool_output,
        "response": "\n".join(answer_parts),
    }


def run_demo() -> None:
    """Run two distinct tool-call demo scenarios and print full audit logs."""
    chunks, coco_data, metrics_data = build_audit_chunks()
    store = LocalVectorStore(dim=512)
    store.add_chunks(chunks)

    demo_queries = [
        "What are the bounding box area statistics and how did the custom CNN train?",
        "Are there suspiciously small bounding boxes or any class imbalance in the dataset?",
    ]

    print(f"[AUDITOR READY] Indexed {len(chunks)} chunks from COCO JSON and training metrics.\n")
    for idx, query in enumerate(demo_queries, start=1):
        print(f"=== DEMO SCENARIO {idx} ===")
        result = route_and_answer_query(query, store, coco_data, metrics_data)
        print(result["response"])
        print()


if __name__ == "__main__":
    run_demo() 