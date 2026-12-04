import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
import torch
from torch.utils.data import Dataset


DEFAULT_IMAGES_DIR = Path("images")
DEFAULT_COCO_JSON = Path("annotations/instances_default.json")
DEFAULT_PROCESSED_DIR = Path("processed_images")


def load_image_bgr_safe(image_path: Path) -> np.ndarray | None:
    """Load an image as uint8 BGR via OpenCV, with PIL fallback for tricky formats."""
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is not None and img_bgr.size > 0:
        return img_bgr

    try:
        with Image.open(image_path) as pil_img:
            rgb = np.array(pil_img.convert("RGB"), dtype=np.uint8)
            if rgb.size > 0:
                return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except (UnidentifiedImageError, OSError, Exception):
        return None

    return None


def transform_bboxes_affine(
    bboxes_xywh: list[list[float]],
    affine_matrix_2x3: np.ndarray,
    out_width: int,
    out_height: int,
    min_box_size: float = 4.0,
) -> list[list[float]]:
    """Apply a 2x3 affine matrix to COCO [x, y, w, h] boxes and clip to image bounds."""
    transformed_boxes: list[list[float]] = []

    for x, y, w, h in bboxes_xywh:
        corners = np.array(
            [
                [x, y, 1.0],
                [x + w, y, 1.0],
                [x, y + h, 1.0],
                [x + w, y + h, 1.0],
            ],
            dtype=np.float32,
        )
        mapped = corners @ affine_matrix_2x3.T

        x_min = float(np.clip(np.min(mapped[:, 0]), 0.0, float(out_width)))
        y_min = float(np.clip(np.min(mapped[:, 1]), 0.0, float(out_height)))
        x_max = float(np.clip(np.max(mapped[:, 0]), 0.0, float(out_width)))
        y_max = float(np.clip(np.max(mapped[:, 1]), 0.0, float(out_height)))

        new_w = x_max - x_min
        new_h = y_max - y_min
        if new_w >= min_box_size and new_h >= min_box_size:
            transformed_boxes.append(
                [round(x_min, 2), round(y_min, 2), round(new_w, 2), round(new_h, 2)]
            )

    return transformed_boxes


def apply_opencv_pipeline(
    image_bgr: np.ndarray,
    bboxes_xywh: list[list[float]],
    target_size: tuple[int, int] = (224, 224),
    augment: bool = True,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, torch.Tensor, list[list[float]]]:
    """
    Resize image, optionally apply affine transform (rotation + shift + scale),
    and normalize RGB pixels into a PyTorch tensor (C, H, W).
    """
    if rng is None:
        rng = np.random.default_rng(42)

    out_w, out_h = target_size
    orig_h, orig_w = image_bgr.shape[:2]

    scale_x = out_w / float(orig_w)
    scale_y = out_h / float(orig_h)
    resized_bgr = cv2.resize(image_bgr, (out_w, out_h), interpolation=cv2.INTER_LINEAR)

    boxes_after_resize: list[list[float]] = []
    for x, y, w, h in bboxes_xywh:
        nx = x * scale_x
        ny = y * scale_y
        nw = w * scale_x
        nh = h * scale_y
        if nw >= 2.0 and nh >= 2.0:
            boxes_after_resize.append([nx, ny, nw, nh])

    if augment:
        angle_deg = float(rng.uniform(-12.0, 12.0))
        scale_factor = float(rng.uniform(0.92, 1.08))
        shift_x = float(rng.uniform(-10.0, 10.0))
        shift_y = float(rng.uniform(-10.0, 10.0))
    else:
        angle_deg = 0.0
        scale_factor = 1.0
        shift_x = 0.0
        shift_y = 0.0

    center = (out_w / 2.0, out_h / 2.0)
    affine_mat = cv2.getRotationMatrix2D(center, angle_deg, scale_factor)
    affine_mat[0, 2] += shift_x
    affine_mat[1, 2] += shift_y

    vis_bgr = cv2.warpAffine(
        resized_bgr,
        affine_mat,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    adj_bboxes = transform_bboxes_affine(boxes_after_resize, affine_mat, out_w, out_h)

    rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    normalized_rgb = (rgb - mean) / std

    tensor_chw = torch.from_numpy(np.transpose(normalized_rgb, (2, 0, 1))).float()
    return vis_bgr, tensor_chw, adj_bboxes


class RoboticArmCocoDataset(Dataset):
    """Custom PyTorch Dataset reading images and bounding boxes from a COCO JSON file."""

    def __init__(
        self,
        coco_json_path: str | Path = DEFAULT_COCO_JSON,
        images_dir: str | Path = DEFAULT_IMAGES_DIR,
        image_size: tuple[int, int] = (224, 224),
        augment: bool = True,
        seed: int = 42,
    ) -> None:
        self.coco_json_path = Path(coco_json_path)
        self.images_dir = Path(images_dir)
        self.image_size = image_size
        self.augment = augment
        self.rng = np.random.default_rng(seed)

        with open(self.coco_json_path, "r", encoding="utf-8") as f:
            coco_data = json.load(f)

        self.images_info = coco_data.get("images", [])
        annotations = coco_data.get("annotations", [])

        self.boxes_by_image: dict[int, list[list[float]]] = {
            img["id"]: [] for img in self.images_info
        }
        for ann in annotations:
            img_id = ann.get("image_id")
            bbox = ann.get("bbox")
            if img_id in self.boxes_by_image and isinstance(bbox, list) and len(bbox) == 4:
                self.boxes_by_image[img_id].append([float(v) for v in bbox])

        self.samples: list[dict] = []
        for img_info in self.images_info:
            file_path = self.images_dir / img_info["file_name"]
            if file_path.exists():
                self.samples.append(
                    {
                        "id": img_info["id"],
                        "file_name": img_info["file_name"],
                        "path": file_path,
                    }
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        for offset in range(len(self.samples)):
            cur_idx = (idx + offset) % len(self.samples)
            sample = self.samples[cur_idx]
            image_bgr = load_image_bgr_safe(sample["path"])
            if image_bgr is not None:
                raw_boxes = self.boxes_by_image.get(sample["id"], [])
                _, tensor_chw, adj_boxes = apply_opencv_pipeline(
                    image_bgr=image_bgr,
                    bboxes_xywh=raw_boxes,
                    target_size=self.image_size,
                    augment=self.augment,
                    rng=self.rng,
                )
                has_arm = 1.0 if len(adj_boxes) > 0 else 0.0
                return {
                    "image": tensor_chw,
                    "label": torch.tensor(has_arm, dtype=torch.float32),
                    "bboxes": adj_boxes,
                    "image_id": sample["id"],
                    "file_name": sample["file_name"],
                }

        raise RuntimeError("No readable images found in dataset.")


def save_sample_previews(
    dataset: RoboticArmCocoDataset,
    out_dir: Path = DEFAULT_PROCESSED_DIR,
    num_samples: int = 5,
) -> None:
    """Save preview images with transformed bounding boxes drawn to verify geometry."""
    out_dir.mkdir(parents=True, exist_ok=True)
    count = min(num_samples, len(dataset))

    for i in range(count):
        item = dataset[i]
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
        rgb_np = np.clip((item["image"].numpy() * std + mean) * 255.0, 0, 255).astype(np.uint8)
        vis_bgr = cv2.cvtColor(np.transpose(rgb_np, (1, 2, 0)), cv2.COLOR_RGB2BGR)

        for x, y, w, h in item["bboxes"]:
            pt1 = (int(round(x)), int(round(y)))
            pt2 = (int(round(x + w)), int(round(y + h)))
            cv2.rectangle(vis_bgr, pt1, pt2, (0, 255, 0), 2)

        save_path = out_dir / f"preview_{i + 1:02d}_{item['file_name']}"
        cv2.imwrite(str(save_path), vis_bgr)


if __name__ == "__main__":
    ds = RoboticArmCocoDataset(augment=True)
    save_sample_previews(ds, num_samples=5)
    first = ds[0]
    print(
        f"[DATASET OK] Total samples: {len(ds)} | "
        f"Tensor shape: {tuple(first['image'].shape)} | "
        f"Adjusted boxes on sample 0: {len(first['bboxes'])}"
    )
    print(f"[PREVIEW SAVED] Check '{DEFAULT_PROCESSED_DIR}' for 5 bounding-box preview images.")