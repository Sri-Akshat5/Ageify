"""Reproducible benchmark & chart generator for the Ageify age estimation pipeline."""

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from app.core.config import model_registry
from app.services.age_service import _estimate_aligned_multiscale
from evaluation.metrics import age_metrics
from inference.runtime import run_face_detection
from training.dataset_validator import identity_based_split, load_dataset_registry
from training.train_age import parse_agedb_and_utkface

BUCKETS: List[Tuple[str, float, float]] = [
    ("0-12", 0.0, 12.99),
    ("13-17", 13.0, 17.99),
    ("18-25", 18.0, 25.99),
    ("26-40", 26.0, 40.99),
    ("41-60", 41.0, 60.99),
    ("61+", 61.0, 120.0),
]


def _bucket_for(age: float) -> str:
    for name, lo, hi in BUCKETS:
        if lo <= age <= hi:
            return name
    return "61+"


def _sample_stratified(paths: List[Path], ages: List[float], per_bucket: int, seed: int) -> List[Tuple[Path, float]]:
    rng = random.Random(seed)
    by_bucket: Dict[str, List[Tuple[Path, float]]] = {b[0]: [] for b in BUCKETS}
    for p, a in zip(paths, ages):
        by_bucket[_bucket_for(a)].append((p, a))

    selected: List[Tuple[Path, float]] = []
    for name, _, _ in BUCKETS:
        items = by_bucket[name]
        rng.shuffle(items)
        selected.extend(items[:per_bucket])
    return selected


def _save_charts(y_true: np.ndarray, y_pred: np.ndarray, metrics: Dict[str, float], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "axes.edgecolor": "#cbd5e1", "axes.linewidth": 0.8})

    # 1. Predicted vs Actual scatter
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.scatter(y_true, y_pred, alpha=0.55, s=20, color="#0f172a", label="Test Samples")
    lims = [0, 95]
    ax.plot(lims, lims, "--", color="#10b981", linewidth=1.8, label="Ideal (y = x)")
    ax.fill_between(lims, [x - 5 for x in lims], [x + 5 for x in lims], color="#10b981", alpha=0.12, label="±5 yrs band")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Actual Age (years)")
    ax.set_ylabel("Predicted Age (years)")
    ax.set_title(f"Predicted vs. Actual Age (MAE = {metrics['mae']:.2f} yrs, n = {len(y_true)})")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "predicted_vs_actual.png")
    plt.close(fig)

    # 2. Cumulative Score (CS) Curve
    errors = np.abs(y_true - y_pred)
    thresholds = np.arange(0, 16)
    cs_vals = [float(np.mean(errors <= t) * 100.0) for t in thresholds]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.plot(thresholds, cs_vals, marker="o", color="#2563eb", linewidth=2)
    ax.axvline(5, color="#10b981", linestyle="--", alpha=0.7, label=f"CS@5 = {metrics['cs5']*100:.1f}%")
    ax.set_xlabel("Error Tolerance (years)")
    ax.set_ylabel("Samples Within Tolerance (%)")
    ax.set_title("Cumulative Score (CS) Curve")
    ax.set_ylim(0, 102)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "cumulative_score_curve.png")
    plt.close(fig)

    # 3. MAE by Age Group
    names, maes = [], []
    for name, lo, hi in BUCKETS:
        mask = (y_true >= lo) & (y_true <= hi)
        if np.any(mask):
            names.append(f"{name}\n(n={int(np.sum(mask))})")
            maes.append(float(np.mean(errors[mask])))
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    bars = ax.bar(names, maes, color="#0f172a", width=0.55)
    for bar, val in zip(bars, maes):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.15, f"{val:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Mean Absolute Error (years)")
    ax.set_title("Age Estimation MAE by Age Group")
    ax.set_ylim(0, max(maes) * 1.22 if maes else 10)
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_dir / "mae_by_age_group.png")
    plt.close(fig)

    # 4. 18+ Threshold Confusion Matrix
    actual_adult = y_true >= 18.0
    pred_adult = y_pred >= 18.0
    tp = int(np.sum(actual_adult & pred_adult))
    fn = int(np.sum(actual_adult & (~pred_adult)))
    fp = int(np.sum((~actual_adult) & pred_adult))
    tn = int(np.sum((~actual_adult) & (~pred_adult)))
    cm = np.array([[tn, fp], [fn, tp]])

    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred Minor (<18)", "Pred Adult (≥18)"])
    ax.set_yticklabels(["Actual Minor (<18)", "Actual Adult (≥18)"])
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() * 0.5 else "#0f172a"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=14, fontweight="bold")
    ax.set_title(f"18+ Verification Matrix (FAAR={metrics['falseAdultAcceptanceRate']*100:.1f}%, FARR={metrics['falseAdultRejectionRate']*100:.1f}%)")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix_18plus.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-bucket", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("../docs/benchmarks"))
    args = parser.parse_args()

    registry = load_dataset_registry(Path("datasets/registry.yaml"))
    paths, ages, identities = parse_agedb_and_utkface(
        Path(registry["agedb"]["raw_path"]),
        Path(registry["utkface"]["raw_path"]),
    )
    _, _, te_idx = identity_based_split([str(p) for p in paths], identities, val_ratio=0.15, test_ratio=0.15, seed=args.seed)
    test_samples = _sample_stratified([paths[i] for i in te_idx], [ages[i] for i in te_idx], args.per_bucket, args.seed)

    y_true_l, y_pred_l, latencies = [], [], []
    for idx, (p, age) in enumerate(test_samples, 1):
        data = np.fromfile(str(p), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            continue
        t0 = time.perf_counter()
        det = run_face_detection(model_registry, img)
        if not det["faceDetected"]:
            h, w = img.shape[:2]
            bbox = {"x": 0, "y": 0, "width": w, "height": h}
        else:
            bbox = det["boundingBox"]
        pred = _estimate_aligned_multiscale(img, bbox)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        y_true_l.append(age)
        y_pred_l.append(pred)
        if idx % 30 == 0 or idx == len(test_samples):
            print(f"Evaluated {idx}/{len(test_samples)} images...")

    y_true = np.array(y_true_l, dtype=np.float32)
    y_pred = np.array(y_pred_l, dtype=np.float32)
    metrics = age_metrics(y_true, y_pred, adult_threshold=18.0)
    metrics["samplesEvaluated"] = int(len(y_true))
    metrics["avgLatencyMs"] = round(float(np.mean(latencies)), 2)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _save_charts(y_true, y_pred, metrics, args.out_dir)
    print("Benchmark Metrics:", json.dumps(metrics, indent=2))
    print("Charts saved to:", args.out_dir.resolve())


if __name__ == "__main__":
    main()

