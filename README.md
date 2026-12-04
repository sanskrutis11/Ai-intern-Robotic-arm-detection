# Industrial Robotic Arms — Data Pipeline, Custom CNN & RAG Auditor

An end-to-end computer vision and data-auditing project focused on **industrial robotic arms**. It automates web image collection, creates COCO-formatted bounding-box annotations with Grounding DINO, preprocesses images and boxes with OpenCV, trains a custom PyTorch CNN from scratch with TensorBoard logging, and audits dataset stats and training metrics through a local RAG + Python tool-calling script.

---

## Project Layout

```text
AI_Intern_Assignment/
├── collect_and_annotate.py   # Playwright scraper + Grounding DINO zero-shot COCO annotator
├── dataset.py                # Custom PyTorch Dataset + OpenCV resize, affine & bbox transforms
├── train.py                  # Custom CNN from scratch, manual training loop, LR scheduler & TensorBoard
├── llm_auditor.py            # Local vector search + Python tool-calling auditor with demo scenarios
├── requirements.txt          # Exact pinned Python package versions
├── README.md                 # Setup guide, architecture notes & logged outputs
├── images/                   # 160 scraped industrial robotic arm images
├── annotations/              # Validated COCO JSON, training metrics JSON & saved model weights
├── processed_images/         # Sample transformed images with adjusted bounding boxes
└── runs/                     # TensorBoard event logs
```

---

## Setup & Running the Project

### 1. Create & Activate Virtual Environment (Windows PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install Dependencies & Playwright Browser
*(Run this when setting up on a fresh machine; skip if your environment is already set up.)*
```powershell
pip install -r requirements.txt
playwright install chromium
```

### 3. Run Each Stage in Order
```powershell
# Stage 1: Scrape 160 images, generate COCO annotations with Grounding DINO, and validate schema
python collect_and_annotate.py

# Stage 2: Run OpenCV resizing, affine transforms, bbox adjustments & sample previews
python dataset.py

# Stage 3: Train the custom CNN manually, apply early stopping & log to TensorBoard
python train.py

# Stage 4: Run local RAG + Python tool-calling audit demos
python llm_auditor.py
```

To inspect curves and logged sample images in TensorBoard:
```powershell
tensorboard --logdir runs/robot_arm_cnn
```

---

## Custom CNN Architecture Notes (`train.py`)

`IndustrialArmCNN` is built from scratch in PyTorch without using a pre-trained or off-the-shelf backbone like ResNet.

* **Depth (1 stem + 3 residual stages):** Four stages give enough representational capacity to move from basic metallic edges and surface textures up to broader robotic arm structures, while staying lightweight enough to train cleanly on CPU with 160 images without heavy overfitting.
* **Kernel Sizes (`7x7` stem, `3x3` residual blocks, `1x1` shortcuts):**
  * A `7x7` initial convolution with stride 2 looks across a wider patch of each `224x224` scene early on.
  * `3x3` convolutions inside `ResidualConvBlock` capture local contours and joint geometry efficiently with fewer parameters than larger filters.
  * `1x1` convolutions are used only when a skip path needs to match channel count or spatial resolution after downsampling.
* **Skip Connections (`ResidualConvBlock`):** Adding residual shortcuts (`out + identity`) helps gradients flow back cleanly during training and keeps early spatial details accessible in deeper layers.
* **Manual Training Loop:** Uses a custom loss (`RoboticArmCustomLoss` combining `BCEWithLogitsLoss` with a box-presence probability consistency term), `AdamW`, `CosineAnnealingLR`, and early stopping (`patience=3`).

---

## End-to-End Pipeline Run (Logged Outputs)

The logs below come from running each stage of the pipeline on the dataset:

### 1. Scraping, Grounding DINO Annotation & COCO Validation
```text
[INFO] Images in 'images': 160/160.
[INFO] Loading zero-shot detector 'IDEA-Research/grounding-dino-tiny' on cpu...
[INFO] Annotating 160 images with prompt: 'industrial robotic arm.'
[ANNOTATE] Processed 20/160 images | Total boxes so far: 65
[ANNOTATE] Processed 40/160 images | Total boxes so far: 103
[ANNOTATE] Processed 60/160 images | Total boxes so far: 197
[ANNOTATE] Processed 80/160 images | Total boxes so far: 238
[ANNOTATE] Processed 100/160 images | Total boxes so far: 276
[ANNOTATE] Processed 120/160 images | Total boxes so far: 350
[ANNOTATE] Processed 140/160 images | Total boxes so far: 425
[ANNOTATE] Processed 160/160 images | Total boxes so far: 509
[DONE] Saved COCO JSON to 'annotations\instances_default.json' with 509 annotations.
loading annotations into memory...
Done (t=0.00s)
creating index...
index created!
[VALIDATED] COCO JSON passed schema & pycocotools check: 160 images, 509 annotations, 1 categories.
```

### 2. OpenCV Preprocessing & PyTorch Dataset Check
```text
[DATASET OK] Total samples: 160 | Tensor shape: (3, 224, 224) | Adjusted boxes on sample 0: 3
[PREVIEW SAVED] Check 'processed_images' for 5 bounding-box preview images.
```

### 3. Custom CNN Training & Early Stopping
```text
[INFO] Training custom CNN on device: cpu
[Epoch 01/08] train_loss=0.2020 acc=0.992 | val_loss=0.1043 acc=1.000 | lr=0.000962
[Epoch 02/08] train_loss=0.0062 acc=1.000 | val_loss=0.0019 acc=1.000 | lr=0.000855
[Epoch 03/08] train_loss=0.0008 acc=1.000 | val_loss=0.0004 acc=1.000 | lr=0.000694
[Epoch 04/08] train_loss=0.0003 acc=1.000 | val_loss=0.0002 acc=1.000 | lr=0.000505
[Epoch 05/08] train_loss=0.0002 acc=1.000 | val_loss=0.0001 acc=1.000 | lr=0.000316
[Epoch 06/08] train_loss=0.0001 acc=1.000 | val_loss=0.0001 acc=1.000 | lr=0.000155
[Epoch 07/08] train_loss=0.0001 acc=1.000 | val_loss=0.0001 acc=1.000 | lr=0.000048
[EARLY STOP] No val_loss improvement for 3 epochs.
[DONE] Training finished. Best val_loss=0.0002. Logs in 'runs\robot_arm_cnn'.
```

### 4. Local RAG & Tool-Calling Auditor Demos
```text
[AUDITOR READY] Indexed 3 chunks from COCO JSON and training metrics.

=== DEMO SCENARIO 1 ===
Question: What are the bounding box area statistics and how did the custom CNN train?
Retrieved Grounding Chunks:
- [bbox_area_summary] Bounding box pixel areas: min=717.8 px^2, median=91596.2 px^2, mean=321231.9 px^2, max=6432559.4 px^2.
- [coco_overview] Dataset overview: 160 images, 509 total bounding boxes, 1 category (industrial_robotic_arm). Images with zero detected boxes: 0.
- [training_summary] Model IndustrialArmCNN completed 7 epochs with best_val_loss=0.0002. Final epoch stats: {'epoch': 7, 'train_loss': 0.0001, 'val_loss': 0.0001, 'train_acc': 1.0, 'val_acc': 1.0, 'lr': 4.8e-05}.
Tool Invoked: tool_compute_bbox_area_stats
Tool Result: {"count": 509, "min_area_px2": 717.75, "median_area_px2": 91596.24, "mean_area_px2": 321231.87, "max_area_px2": 6432559.37}
Training Summary: best_val_loss=0.0002 across 7 epochs.

=== DEMO SCENARIO 2 ===
Question: Are there suspiciously small bounding boxes or any class imbalance in the dataset?
Retrieved Grounding Chunks:
- [coco_overview] Dataset overview: 160 images, 509 total bounding boxes, 1 category (industrial_robotic_arm). Images with zero detected boxes: 0.
- [bbox_area_summary] Bounding box pixel areas: min=717.8 px^2, median=91596.2 px^2, mean=321231.9 px^2, max=6432559.4 px^2.
- [training_summary] Model IndustrialArmCNN completed 7 epochs with best_val_loss=0.0002. Final epoch stats: {'epoch': 7, 'train_loss': 0.0001, 'val_loss': 0.0001, 'train_acc': 1.0, 'val_acc': 1.0, 'lr': 4.8e-05}.
Tool Invoked: tool_audit_small_boxes_and_imbalance
Tool Result: {"area_threshold_px2": 2500.0, "suspiciously_small_box_count": 7, "sample_small_boxes": [{"annotation_id": 296, "image_id": 106, "area_px2": 965.48, "bbox": [197.31, 123.1, 27.16, 35.55]}, {"annotation_id": 408, "image_id": 136, "area_px2": 1385.35, "bbox": [336.04, 172.28, 32.37, 42.79]}, {"annotation_id": 410, "image_id": 136, "area_px2": 1827.98, "bbox": [531.13, 185.24, 35.59, 51.36]}, {"annotation_id": 412, "image_id": 136, "area_px2": 1153.25, "bbox": [291.12, 171.96, 27.43, 42.05]}, {"annotation_id": 416, "image_id": 137, "area_px2": 1982.66, "bbox": [132.77, 86.72, 35.26, 56.23]}], "category_annotation_counts": {"industrial_robotic_arm": 509}, "images_with_boxes": 160, "images_without_boxes": 0, "class_imbalance_note": "Single foreground category ('industrial_robotic_arm') with zero negative/background category in COCO annotations; check images_without_boxes for unannotated frames."}
```

---

## Practical Notes & Limitations

* **Stages run sequentially rather than through one single master script:** Each script is separated cleanly by task (`collect_and_annotate.py`, `dataset.py`, `train.py`, `llm_auditor.py`), and the end-to-end output above collects those stage runs.
* **Bounding boxes rather than masks:** COCO bounding boxes (`[x, y, w, h]`) are used and transformed across affine edits rather than pixel segmentation masks.
* **Binary presence target vs. box regression:** `IndustrialArmCNN` is trained on image-level robotic arm presence derived from bounding boxes; since all 160 scraped images had at least one detected box, validation accuracy reached `1.000` quickly, so adding negative background samples and direct box-coordinate regression would be a strong next step.