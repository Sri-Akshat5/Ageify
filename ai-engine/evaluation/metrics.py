from typing import Dict, Tuple
import numpy as np
from sklearn.metrics import roc_auc_score


def age_metrics(y_true: np.ndarray, y_pred: np.ndarray, adult_threshold: float = 18.0) -> Dict[str, float]:
    errors = np.abs(y_true - y_pred)
    mae = float(np.mean(errors))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    cs3 = float(np.mean(errors <= 3.0))
    cs5 = float(np.mean(errors <= 5.0))

    actual_minor = y_true < adult_threshold
    pred_adult = y_pred >= adult_threshold
    actual_adult = y_true >= adult_threshold
    pred_minor = y_pred < adult_threshold

    faar = float(np.sum(actual_minor & pred_adult) / max(np.sum(actual_minor), 1))
    farr = float(np.sum(actual_adult & pred_minor) / max(np.sum(actual_adult), 1))

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "cs3": round(cs3, 4),
        "cs5": round(cs5, 4),
        "falseAdultAcceptanceRate": round(faar, 4),
        "falseAdultRejectionRate": round(farr, 4),
    }


def calibrate_conformal_margin(val_true: np.ndarray, val_pred: np.ndarray, alpha: float = 0.10) -> float:
    """Split-conformal quantile margin on held-out validation data for (1 - alpha) coverage."""
    residuals = np.abs(val_true - val_pred)
    n = len(residuals)
    q_level = min(np.ceil((n + 1) * (1.0 - alpha)) / n, 1.0)
    return float(np.quantile(residuals, q_level))


def landmark_nme(pred_pts: np.ndarray, gt_pts: np.ndarray, norm_dist: np.ndarray) -> Dict[str, float]:
    """Normalised Mean Error and failure rate (NME > 0.10)."""
    dists = np.linalg.norm(pred_pts - gt_pts, axis=-1)  # (N, L)
    per_sample_nme = np.mean(dists, axis=-1) / np.maximum(norm_dist, 1e-6)
    return {
        "nme": round(float(np.mean(per_sample_nme)), 5),
        "failureRateAt10Pct": round(float(np.mean(per_sample_nme > 0.10)), 4),
    }


def liveness_metrics(y_true_spoof: np.ndarray, y_score_spoof: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """APCER (spoof accepted as bona fide), BPCER (bona fide rejected as spoof), ROC-AUC."""
    pred_spoof = y_score_spoof >= threshold
    spoof_mask = y_true_spoof == 1
    bonafide_mask = y_true_spoof == 0

    apcer = float(np.sum(spoof_mask & (~pred_spoof)) / max(np.sum(spoof_mask), 1))
    bpcer = float(np.sum(bonafide_mask & pred_spoof) / max(np.sum(bonafide_mask), 1))
    auc = float(roc_auc_score(y_true_spoof, y_score_spoof)) if len(np.unique(y_true_spoof)) > 1 else 0.0

    return {
        "apcer": round(apcer, 4),
        "bpcer": round(bpcer, 4),
        "rocAuc": round(auc, 4),
    }

