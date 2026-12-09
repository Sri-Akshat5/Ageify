import argparse
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import yaml

from face_detection.model import CustomFaceDetectorCNN
from training.dataset_validator import load_dataset_registry, validate_dataset_license
from training.onnx_export import export_to_onnx_and_register
from training.trainer_base import set_seed, train_model


def parse_wider_annotations(gt_file: Path, images_root: Path, max_samples: int = 0) -> List[Tuple[Path, List[List[float]]]]:
    samples: List[Tuple[Path, List[List[float]]]] = []
    if not gt_file.exists():
        raise FileNotFoundError(f"Missing WIDER FACE annotation file: {gt_file}")

    with open(gt_file, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f.readlines()]

    i = 0
    while i < len(lines):
        rel_path = lines[i]
        i += 1
        if i >= len(lines):
            break
        num_boxes = int(lines[i])
        i += 1
        boxes: List[List[float]] = []
        for _ in range(max(num_boxes, 1)):
            if i >= len(lines):
                break
            parts = lines[i].split()
            i += 1
            if num_boxes > 0 and len(parts) >= 4:
                x, y, w, h = map(float, parts[:4])
                if w > 4 and h > 4:
                    boxes.append([x, y, w, h])
        img_path = images_root / rel_path
        if boxes and img_path.exists():
            samples.append((img_path, boxes))
            if max_samples > 0 and len(samples) >= max_samples:
                break
    return samples


class WiderFaceGridDataset(Dataset):
    def __init__(self, samples: List[Tuple[Path, List[List[float]]]], input_size: int = 320, grid_size: int = 20):
        self.samples = samples
        self.input_size = input_size
        self.grid_size = grid_size

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path, boxes = self.samples[idx]
        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"Failed to read image: {img_path}")
        orig_h, orig_w = img.shape[:2]
        img_rgb = cv2.cvtColor(cv2.resize(img, (self.input_size, self.input_size)), cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0

        target = np.zeros((5, self.grid_size, self.grid_size), dtype=np.float32)
        for x, y, w, h in boxes:
            cx = (x + w / 2.0) / max(orig_w, 1)
            cy = (y + h / 2.0) / max(orig_h, 1)
            wn = np.clip(w / max(orig_w, 1), 0.0, 1.0)
            hn = np.clip(h / max(orig_h, 1), 0.0, 1.0)
            gx = min(int(cx * self.grid_size), self.grid_size - 1)
            gy = min(int(cy * self.grid_size), self.grid_size - 1)
            target[0, gy, gx] = 1.0
            target[1, gy, gx] = cx * self.grid_size - gx
            target[2, gy, gx] = cy * self.grid_size - gy
            target[3, gy, gx] = wn
            target[4, gy, gx] = hn

        return tensor, torch.from_numpy(target)


def detection_loss(preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    obj_mask = targets[:, 0:1, :, :] > 0.5
    obj_loss = nn.functional.binary_cross_entropy_with_logits(preds[:, 0:1, :, :], targets[:, 0:1, :, :])
    if obj_mask.sum() > 0:
        box_preds = torch.sigmoid(preds[:, 1:5, :, :])
        box_loss = nn.functional.smooth_l1_loss(
            box_preds.masked_select(obj_mask.expand_as(box_preds)),
            targets[:, 1:5, :, :].masked_select(obj_mask.expand_as(box_preds)),
        )
    else:
        box_loss = torch.tensor(0.0, device=preds.device)
    return obj_loss + 5.0 * box_loss


def main(config_path: Path) -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg.get("seed", 42))
    registry = load_dataset_registry(Path("datasets/registry.yaml"))
    ds_entry = validate_dataset_license(
        registry, cfg["dataset"], require_commercial=cfg.get("require_commercial_license", False)
    )
    raw_dir = Path(ds_entry["raw_path"])
    split_dir = raw_dir / "wider_face_split"
    train_samples = parse_wider_annotations(
        split_dir / "wider_face_train_bbx_gt.txt", raw_dir / "WIDER_train" / "images"
    )
    val_samples = parse_wider_annotations(
        split_dir / "wider_face_val_bbx_gt.txt", raw_dir / "WIDER_val" / "images"
    )

    input_size = cfg.get("input_size", 320)
    train_ds = WiderFaceGridDataset(train_samples, input_size=input_size)
    val_ds = WiderFaceGridDataset(val_samples, input_size=input_size)
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=0)

    device_pref = cfg.get("device", "auto")
    device = torch.device("cuda" if (device_pref == "auto" and torch.cuda.is_available()) else "cpu")

    model = CustomFaceDetectorCNN()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=1e-4)

    result = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=detection_loss,
        optimizer=optimizer,
        epochs=cfg["epochs"],
        patience=cfg["patience"],
        device=device,
        checkpoint_dir=Path(cfg["checkpoint_dir"]),
        model_name=cfg["model_name"],
    )

    eval_metrics = {"bestValLoss": round(float(result["best_val_loss"]), 4)}
    export_to_onnx_and_register(
        model=model.cpu(),
        checkpoint_path=Path(result["best_checkpoint"]),
        onnx_output_path=Path(cfg["onnx_path"]),
        input_shape=(1, 3, input_size, input_size),
        model_name=cfg["model_name"],
        model_type="FACE_DETECTION",
        model_version=cfg["model_version"],
        architecture="CustomFaceDetectorCNN",
        dataset_versions={cfg["dataset"]: ds_entry["version"]},
        dataset_licenses={cfg["dataset"]: ds_entry["license_name"]},
        metrics=eval_metrics,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/face_detection.yaml"))
    args = parser.parse_args()
    main(args.config)

