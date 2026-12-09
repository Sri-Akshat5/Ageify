import argparse
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import yaml

from age_estimation.models import CustomResNet18Age, LightweightAgeCNN, OrdinalResNet18Age, OrdinalResNet34Age
from evaluation.metrics import age_metrics, calibrate_conformal_margin
from training.dataset_validator import identity_based_split, load_dataset_registry, validate_dataset_license
from training.onnx_export import export_to_onnx_and_register
from training.trainer_base import set_seed, train_model


def parse_agedb_and_utkface(agedb_dir: Path, utk_dir: Path) -> Tuple[List[Path], List[float], List[str]]:
    paths, ages, identities = [], [], []
    if agedb_dir.exists():
        for p in agedb_dir.rglob("*.jpg"):
            parts = p.stem.split("_")
            if len(parts) >= 4:
                try:
                    age = float(parts[2])
                    if 1.0 <= age <= 100.0:
                        paths.append(p)
                        ages.append(age)
                        identities.append(f"agedb_{parts[1]}")
                except ValueError:
                    continue
    if utk_dir.exists():
        for p in utk_dir.rglob("*.jpg"):
            parts = p.stem.split("_")
            if len(parts) >= 3:
                try:
                    age = float(parts[0])
                    if 1.0 <= age <= 100.0:
                        paths.append(p)
                        ages.append(age)
                        identities.append(f"utk_{p.stem}")
                except ValueError:
                    continue
    return paths, ages, identities


class AgeImageDataset(Dataset):
    def __init__(
        self,
        paths: List[Path],
        ages: List[float],
        input_size: int = 224,
        is_train: bool = False,
        ordinal: bool = False,
        max_age: int = 100,
    ):
        self.paths = paths
        self.ages = ages
        self.input_size = input_size
        self.is_train = is_train
        self.ordinal = ordinal
        self.max_age = max_age

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        data = np.fromfile(str(self.paths[idx]), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Failed to read image: {self.paths[idx]}")

        if self.is_train:
            if np.random.rand() < 0.5:
                img = cv2.flip(img, 1)
            h, w = img.shape[:2]
            angle = float(np.random.uniform(-10.0, 10.0))
            scale = float(np.random.uniform(0.92, 1.08))
            mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
            img = cv2.warpAffine(img, mat, (w, h), borderMode=cv2.BORDER_REFLECT_101)
            alpha = float(np.random.uniform(0.85, 1.15))
            beta = float(np.random.uniform(-15.0, 15.0))
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        img_rgb = cv2.cvtColor(cv2.resize(img, (self.input_size, self.input_size)), cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
        age = float(self.ages[idx])
        if self.ordinal:
            thresholds = np.arange(1, self.max_age, dtype=np.float32)
            target = torch.from_numpy((age > thresholds).astype(np.float32))
            return tensor, target
        return tensor, torch.tensor(age, dtype=torch.float32)


def build_age_model(arch: str) -> nn.Module:
    if arch == "lightweight_cnn":
        return LightweightAgeCNN()
    if arch == "custom_resnet18_age":
        return CustomResNet18Age(out_dim=1)
    if arch == "ordinal_resnet18_age":
        return OrdinalResNet18Age(max_age=100)
    if arch == "ordinal_resnet34_age":
        return OrdinalResNet34Age(max_age=100)
    raise ValueError(f"Unsupported architecture: {arch}")


def main(config_path: Path) -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg.get("seed", 42))
    registry = load_dataset_registry(Path("datasets/registry.yaml"))
    ds_versions, ds_licenses = {}, {}
    for ds_name in cfg["datasets"]:
        entry = validate_dataset_license(
            registry, ds_name, require_commercial=cfg.get("require_commercial_license", False)
        )
        ds_versions[ds_name] = entry["version"]
        ds_licenses[ds_name] = entry["license_name"]

    paths, ages, identities = parse_agedb_and_utkface(
        Path(registry["agedb"]["raw_path"]),
        Path(registry["utkface"]["raw_path"]),
    )
    if not paths:
        raise RuntimeError("No valid AgeDB/UTKFace images found.")

    tr_idx, val_idx, te_idx = identity_based_split(
        [str(p) for p in paths], identities, val_ratio=0.15, test_ratio=0.15, seed=cfg.get("seed", 42)
    )

    arch = cfg.get("architecture", "custom_resnet18_age")
    is_ordinal = arch in ("ordinal_resnet18_age", "ordinal_resnet34_age")

    input_size = cfg.get("input_size", 224)
    train_ds = AgeImageDataset([paths[i] for i in tr_idx], [ages[i] for i in tr_idx], input_size, is_train=True, ordinal=is_ordinal)
    val_ds = AgeImageDataset([paths[i] for i in val_idx], [ages[i] for i in val_idx], input_size, is_train=False, ordinal=is_ordinal)
    test_ds = AgeImageDataset([paths[i] for i in te_idx], [ages[i] for i in te_idx], input_size, is_train=False, ordinal=is_ordinal)

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=0)

    device_pref = cfg.get("device", "auto")
    device = torch.device("cuda" if (device_pref == "auto" and torch.cuda.is_available()) else "cpu")

    model = build_age_model(arch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"], eta_min=1e-5)
    loss_fn = nn.BCEWithLogitsLoss() if is_ordinal else nn.SmoothL1Loss()

    result = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        epochs=cfg["epochs"],
        patience=cfg["patience"],
        device=device,
        checkpoint_dir=Path(cfg["checkpoint_dir"]),
        model_name=cfg["model_name"],
        scheduler=scheduler,
    )

    ckpt = torch.load(result["best_checkpoint"], map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    def predict(loader: DataLoader, raw_ages: List[float]) -> Tuple[np.ndarray, np.ndarray]:
        preds_l = []
        with torch.no_grad():
            for x, _ in loader:
                out = model(x.to(device))
                if is_ordinal:
                    out = OrdinalResNet18Age.logits_to_expected_age(out)
                preds_l.append(out.cpu().numpy())
        return np.array(raw_ages, dtype=np.float32), np.concatenate(preds_l)

    val_true, val_pred = predict(val_loader, val_ds.ages)
    margin = calibrate_conformal_margin(val_true, val_pred, alpha=0.10)

    test_true, test_pred = predict(test_loader, test_ds.ages)
    eval_metrics = age_metrics(test_true, test_pred, adult_threshold=18.0)
    eval_metrics["calibratedMargin90Pct"] = round(margin, 3)
    print("Test Age Metrics:", eval_metrics)

    export_to_onnx_and_register(
        model=model.cpu(),
        checkpoint_path=Path(result["best_checkpoint"]),
        onnx_output_path=Path(cfg["onnx_path"]),
        input_shape=(1, 3, input_size, input_size),
        model_name=cfg["model_name"],
        model_type="AGE_ESTIMATION",
        model_version=cfg["model_version"],
        architecture=arch,
        dataset_versions=ds_versions,
        dataset_licenses=ds_licenses,
        metrics=eval_metrics,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/age_estimation.yaml"))
    args = parser.parse_args()
    main(args.config)

