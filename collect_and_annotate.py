import json
import time
from pathlib import Path
from urllib.parse import quote_plus
from PIL import Image, UnidentifiedImageError
from playwright.sync_api import sync_playwright
from pycocotools.coco import COCO
import requests
import torch
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor


IMAGES_DIR = Path("images")
ANNOTATIONS_DIR = Path("annotations")
COCO_OUTPUT_PATH = ANNOTATIONS_DIR / "instances_default.json"

TARGET_SCRAPE_COUNT = 160
MIN_WIDTH = 400
MIN_HEIGHT = 300

MODEL_ID = "IDEA-Research/grounding-dino-tiny"
TEXT_PROMPT = "industrial robotic arm."
BOX_THRESHOLD = 0.25
TEXT_THRESHOLD = 0.20
MAX_IMAGES_TO_LABEL = 160

SEARCH_QUERIES = [
    "industrial robotic arm factory",
    "robotic arm manufacturing assembly line",
    "industrial robot welding arm",
    "collaborative industrial robot arm",
    "robotic arm automation production",
    "cnc robotic arm machinery",
]


def is_valid_image(file_path: Path) -> bool:
    """Return True only if file_path is a real image meeting minimum dimensions."""
    try:
        with Image.open(file_path) as img:
            img.verify()
        with Image.open(file_path) as img:
            width, height = img.size
            return width >= MIN_WIDTH and height >= MIN_HEIGHT
    except (UnidentifiedImageError, OSError, Exception):
        return False


def download_image(url: str, dest_path: Path, timeout: int = 10) -> bool:
    """Download an image safely and keep it only if valid and high-resolution."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
    }
    try:
        response = requests.get(url, headers=headers, timeout=timeout, stream=True)
        response.raise_for_status()
        content_type = response.headers.get("Content-Type", "").lower()
        if "image" not in content_type and not url.lower().split("?")[0].endswith(
            (".jpg", ".jpeg", ".png", ".webp")
        ):
            return False

        with open(dest_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)

        if is_valid_image(dest_path):
            return True

        dest_path.unlink(missing_ok=True)
        return False
    except Exception:
        dest_path.unlink(missing_ok=True)
        return False


def extract_bing_image_urls(page, query: str, max_scrolls: int = 12) -> list[str]:
    """Use Playwright on Bing Images, scroll down, and collect image URLs."""
    search_url = f"https://www.bing.com/images/search?q={quote_plus(query)}&form=HDRSC2"
    urls: list[str] = []
    seen: set[str] = set()

    try:
        page.goto(search_url, wait_until="domcontentloaded", timeout=30000)
        page.wait_for_timeout(2500)

        for _ in range(max_scrolls):
            found = page.evaluate(
                """() => {
                    const results = [];
                    document.querySelectorAll('a.iusc').forEach(a => {
                        const m = a.getAttribute('m');
                        if (m) {
                            try {
                                const parsed = JSON.parse(m);
                                if (parsed.murl) results.push(parsed.murl);
                                if (parsed.turl) results.push(parsed.turl);
                            } catch (e) {}
                        }
                    });
                    document.querySelectorAll('img').forEach(img => {
                        const src = img.getAttribute('src') || img.getAttribute('data-src') || '';
                        if (src.startsWith('http')) results.push(src);
                    });
                    return results;
                }"""
            )
            for u in found:
                if isinstance(u, str) and u.startswith("http") and u not in seen:
                    seen.add(u)
                    urls.append(u)

            page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            page.wait_for_timeout(1500)
    except Exception as exc:
        print(f"[WARN] Issue on Bing Images for '{query}': {exc}")

    return urls


def scrape_robot_arm_images(target_count: int = TARGET_SCRAPE_COUNT) -> int:
    """Scrape industrial robotic arm images into ./images."""
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    saved_count = len(list(IMAGES_DIR.glob("robot_*.*")))
    print(f"[INFO] Images in '{IMAGES_DIR}': {saved_count}/{target_count}.")

    if saved_count >= target_count:
        return saved_count

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            viewport={"width": 1366, "height": 768},
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            ),
        )
        page = context.new_page()

        try:
            for query in SEARCH_QUERIES:
                if saved_count >= target_count:
                    break
                print(f"[INFO] Searching: {query}")
                candidate_urls = extract_bing_image_urls(page, query)
                print(f"[INFO] Found {len(candidate_urls)} candidate URLs.")

                for img_url in candidate_urls:
                    if saved_count >= target_count:
                        break
                    saved_count += 1
                    out_path = IMAGES_DIR / f"robot_{saved_count:03d}.jpg"
                    if download_image(img_url, out_path):
                        if saved_count % 20 == 0 or saved_count == target_count:
                            print(f"[PROGRESS] Saved {saved_count}/{target_count} high-res images.")
                    else:
                        saved_count -= 1
                time.sleep(1)
        finally:
            browser.close()

    print(f"[DONE] Total images in '{IMAGES_DIR}': {saved_count}")
    return saved_count


def annotate_to_coco(
    images_dir: Path = IMAGES_DIR,
    output_json: Path = COCO_OUTPUT_PATH,
    max_images: int = MAX_IMAGES_TO_LABEL,
) -> dict:
    """Run zero-shot object detection on scraped images and save COCO JSON."""
    device = torch.device("cpu")
    print(f"[INFO] Loading zero-shot detector '{MODEL_ID}' on {device}...")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID).to(device)
    model.eval()

    image_files = sorted(images_dir.glob("robot_*.*"))[:max_images]
    if not image_files:
        raise FileNotFoundError(f"No images found in '{images_dir}'. Run scraping first.")

    coco_data = {
        "info": {
            "description": "Industrial Robotic Arms Zero-Shot Dataset",
            "version": "1.0",
        },
        "images": [],
        "annotations": [],
        "categories": [
            {
                "id": 1,
                "name": "industrial_robotic_arm",
                "supercategory": "machinery",
            }
        ],
    }

    annotation_id = 1
    total = len(image_files)
    print(f"[INFO] Annotating {total} images with prompt: '{TEXT_PROMPT}'")

    for idx, img_path in enumerate(image_files, start=1):
        try:
            with Image.open(img_path) as pil_img:
                rgb_img = pil_img.convert("RGB")
                width, height = rgb_img.size

            image_id = idx
            coco_data["images"].append(
                {
                    "id": image_id,
                    "file_name": img_path.name,
                    "width": width,
                    "height": height,
                }
            )

            inputs = processor(images=rgb_img, text=TEXT_PROMPT, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = model(**inputs)

            if hasattr(processor, "post_process_grounded_object_detection"):
                results = processor.post_process_grounded_object_detection(
                    outputs,
                    inputs.input_ids,
                    threshold=BOX_THRESHOLD,
                    text_threshold=TEXT_THRESHOLD,
                    target_sizes=[(height, width)],
                )
                boxes = results[0]["boxes"]
            else:
                results = processor.post_process_object_detection(
                    outputs,
                    threshold=BOX_THRESHOLD,
                    target_sizes=[(height, width)],
                )
                boxes = results[0]["boxes"]

            for box in boxes:
                x1, y1, x2, y2 = [float(v) for v in box.tolist()]
                x1 = max(0.0, min(x1, float(width)))
                y1 = max(0.0, min(y1, float(height)))
                x2 = max(0.0, min(x2, float(width)))
                y2 = max(0.0, min(y2, float(height)))

                box_w = x2 - x1
                box_h = y2 - y1
                if box_w <= 2.0 or box_h <= 2.0:
                    continue

                area = round(box_w * box_h, 2)
                coco_data["annotations"].append(
                    {
                        "id": annotation_id,
                        "image_id": image_id,
                        "category_id": 1,
                        "bbox": [round(x1, 2), round(y1, 2), round(box_w, 2), round(box_h, 2)],
                        "area": area,
                        "iscrowd": 0,
                    }
                )
                annotation_id += 1

            if idx % 20 == 0 or idx == total:
                print(
                    f"[ANNOTATE] Processed {idx}/{total} images | "
                    f"Total boxes so far: {len(coco_data['annotations'])}"
                )
        except Exception as exc:
            print(f"[WARN] Failed on image '{img_path.name}': {exc}")

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(coco_data, f, indent=2)

    print(f"[DONE] Saved COCO JSON to '{output_json}' with {len(coco_data['annotations'])} annotations.")
    return coco_data


def validate_coco_json(json_path: Path = COCO_OUTPUT_PATH) -> bool:
    """Validate required COCO JSON top-level keys, entries, and pycocotools loading."""
    if not json_path.exists():
        raise FileNotFoundError(f"COCO JSON not found at '{json_path}'.")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    required_top_keys = {"images", "annotations", "categories"}
    missing = required_top_keys - set(data.keys())
    if missing:
        raise ValueError(f"Missing required COCO top-level keys: {missing}")

    if not isinstance(data["images"], list) or len(data["images"]) == 0:
        raise ValueError("COCO 'images' list must be non-empty.")

    if not isinstance(data["annotations"], list) or len(data["annotations"]) == 0:
        raise ValueError("COCO 'annotations' list must be non-empty.")

    if not isinstance(data["categories"], list) or len(data["categories"]) == 0:
        raise ValueError("COCO 'categories' list must be non-empty.")

    image_ids = {img["id"] for img in data["images"]}
    category_ids = {cat["id"] for cat in data["categories"]}

    for ann in data["annotations"]:
        for req_key in ("id", "image_id", "category_id", "bbox", "area", "iscrowd"):
            if req_key not in ann:
                raise ValueError(f"Annotation missing '{req_key}': {ann}")
        if ann["image_id"] not in image_ids:
            raise ValueError(f"Annotation references unknown image_id: {ann['image_id']}")
        if ann["category_id"] not in category_ids:
            raise ValueError(f"Annotation references unknown category_id: {ann['category_id']}")
        if len(ann["bbox"]) != 4 or ann["bbox"][2] <= 0 or ann["bbox"][3] <= 0:
            raise ValueError(f"Invalid bbox dimensions in annotation {ann['id']}: {ann['bbox']}")

    coco_api = COCO(str(json_path))
    print(
        f"[VALIDATED] COCO JSON passed schema & pycocotools check: "
        f"{len(coco_api.getImgIds())} images, {len(coco_api.getAnnIds())} annotations, "
        f"{len(coco_api.getCatIds())} categories."
    )
    return True


if __name__ == "__main__":
    scrape_robot_arm_images()
    annotate_to_coco()
    validate_coco_json()