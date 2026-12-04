import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from dataset import RoboticArmCocoDataset


COCO_JSON_PATH = Path("annotations/instances_default.json")
IMAGES_DIR = Path("images")
LOG_DIR = Path("runs/robot_arm_cnn")
METRICS_OUT_PATH = Path("annotations/training_metrics.json")
BEST_MODEL_PATH = Path("annotations/best_robot_cnn.pt")


def collate_robot_batch(batch: list[dict]) -> dict:
    """Custom collate function because each image has a variable number of bboxes."""
    images = torch.stack([item["image"] for item in batch], dim=0)
    labels = torch.stack([item["label"] for item in batch], dim=0).unsqueeze(1)
    box_counts = torch.tensor(
        [float(len(item["bboxes"])) for item in batch], dtype=torch.float32
    ).unsqueeze(1)
    bboxes = [item["bboxes"] for item in batch]
    file_names = [item["file_name"] for item in batch]
    return {
        "images": images,
        "labels": labels,
        "box_counts": box_counts,
        "bboxes": bboxes,
        "file_names": file_names,
    }


class ResidualConvBlock(nn.Module):
    """Custom convolutional block with a skip connection when channel/spatial dims match."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        # Skip projection only if spatial downsampling or channel change occurs
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + identity, inplace=True)


class IndustrialArmCNN(nn.Module):
    """Custom CNN built from scratch (no pre-trained backbone) for robotic arm detection."""

    def __init__(self, dropout_p: float = 0.3) -> None:
        super().__init__()
        # Stem: 7x7 conv to capture broader edge/structure patterns, then 2x2 pool
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        # Stage blocks with skip connections
        self.stage1 = ResidualConvBlock(32, 64, stride=1)
        self.stage2 = ResidualConvBlock(64, 128, stride=2)
        self.stage3 = ResidualConvBlock(128, 256, stride=2)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout_p),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.pool(x)
        return self.classifier(x)


class RoboticArmCustomLoss(nn.Module):
    """Custom loss combining BCE-with-logits and a soft box-density alignment term."""

    def __init__(self, count_weight: float = 0.05) -> None:
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.count_weight = count_weight

    def forward(
        self, logits: torch.Tensor, targets: torch.Tensor, box_counts: torch.Tensor
    ) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        has_boxes = (box_counts > 0.0).float()
        # Small penalty when predicted probability disagrees with whether boxes exist
        alignment_loss = F.mse_loss(probs, has_boxes)
        return bce_loss + self.count_weight * alignment_loss


def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Run validation pass without gradient updates and compute loss + accuracy."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total_samples = 0

    with torch.no_grad():
        for batch in loader:
            images = batch["images"].to(device)
            labels = batch["labels"].to(device)
            box_counts = batch["box_counts"].to(device)

            logits = model(images)
            loss = criterion(logits, labels, box_counts)
            total_loss += float(loss.item()) * images.size(0)

            preds = (torch.sigmoid(logits) >= 0.5).float()
            correct += int((preds == labels).sum().item())
            total_samples += images.size(0)

    avg_loss = total_loss / max(total_samples, 1)
    accuracy = correct / max(total_samples, 1)
    return avg_loss, accuracy


def denormalize_for_tensorboard(images_tensor: torch.Tensor, max_imgs: int = 4) -> torch.Tensor:
    """Convert normalized (B, 3, H, W) tensor back to [0, 1] RGB for TensorBoard logging."""
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
    subset = images_tensor[:max_imgs].detach().cpu()
    denorm = subset * std + mean
    return torch.clamp(denorm, 0.0, 1.0)


def train_model(
    epochs: int = 8,
    batch_size: int = 16,
    lr: float = 1e-3,
    patience: int = 3,
    seed: int = 42,
) -> dict:
    """Manual PyTorch training loop with LR scheduler, early stopping, and TensorBoard."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Training custom CNN on device: {device}")

    train_full = RoboticArmCocoDataset(
        coco_json_path=COCO_JSON_PATH,
        images_dir=IMAGES_DIR,
        image_size=(224, 224),
        augment=True,
        seed=seed,
    )
    val_full = RoboticArmCocoDataset(
        coco_json_path=COCO_JSON_PATH,
        images_dir=IMAGES_DIR,
        image_size=(224, 224),
        augment=False,
        seed=seed,
    )

    n_total = len(train_full)
    indices = np.arange(n_total)
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)

    split_idx = int(0.8 * n_total)
    train_indices = indices[:split_idx].tolist()
    val_indices = indices[split_idx:].tolist()

    train_loader = DataLoader(
        Subset(train_full, train_indices),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_robot_batch,
    )
    val_loader = DataLoader(
        Subset(val_full, val_indices),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_robot_batch,
    )

    model = IndustrialArmCNN(dropout_p=0.3).to(device)
    criterion = RoboticArmCustomLoss(count_weight=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    writer = SummaryWriter(log_dir=str(LOG_DIR))
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        train_correct = 0
        train_total = 0
        last_batch_images = None

        for batch in train_loader:
            images = batch["images"].to(device)
            labels = batch["labels"].to(device)
            box_counts = batch["box_counts"].to(device)
            last_batch_images = images

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels, box_counts)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * images.size(0)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            train_correct += int((preds == labels).sum().item())
            train_total += images.size(0)

        scheduler.step()
        train_loss = running_loss / max(train_total, 1)
        train_acc = train_correct / max(train_total, 1)

        val_loss, val_acc = evaluate_epoch(model, val_loader, criterion, device)
        current_lr = float(optimizer.param_groups[0]["lr"])

        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("Accuracy/train", train_acc, epoch)
        writer.add_scalar("Accuracy/val", val_acc, epoch)
        writer.add_scalar("LearningRate", current_lr, epoch)

        if last_batch_images is not None:
            vis_grid = denormalize_for_tensorboard(last_batch_images, max_imgs=4)
            writer.add_images("AugmentedSamples/epoch", vis_grid, epoch)

        epoch_record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "train_acc": round(train_acc, 4),
            "val_acc": round(val_acc, 4),
            "lr": round(current_lr, 6),
        }
        history.append(epoch_record)

        print(
            f"[Epoch {epoch:02d}/{epochs:02d}] "
            f"train_loss={train_loss:.4f} acc={train_acc:.3f} | "
            f"val_loss={val_loss:.4f} acc={val_acc:.3f} | lr={current_lr:.6f}"
        )

        # Early stopping check
        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            torch.save(model.state_dict(), BEST_MODEL_PATH)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"[EARLY STOP] No val_loss improvement for {patience} epochs.")
                break

    writer.flush()
    writer.close()

    metrics_payload = {
        "model": "IndustrialArmCNN",
        "epochs_completed": len(history),
        "best_val_loss": round(best_val_loss, 4),
        "history": history,
    }
    METRICS_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(METRICS_OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"[DONE] Training finished. Best val_loss={best_val_loss:.4f}. Logs in '{LOG_DIR}'.")
    return metrics_payload


if __name__ == "__main__":
    train_model(epochs=8, batch_size=16, lr=1e-3, patience=3)