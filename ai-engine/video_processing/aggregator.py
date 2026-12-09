from typing import Dict, List
import numpy as np


def aggregate_video_age_predictions(
    frame_ages: List[float],
    frame_sharpness: List[float],
    calibrated_margin: float,
    model_version: str,
) -> Dict[str, object]:
    """Aggregate multi-frame age estimates via quality-weighted median & flag high variance.

    Note: Frame agreement is NOT treated as calibrated age confidence.
    """
    if not frame_ages:
        raise ValueError("No valid frame predictions to aggregate.")

    ages = np.array(frame_ages, dtype=np.float64)
    median_age = float(np.median(ages))
    weights = np.maximum(np.array(frame_sharpness, dtype=np.float64), 1.0)
    weighted_mean = float(np.sum(ages * weights) / np.sum(weights))
    spread_std = float(np.std(ages))
    inconsistent = spread_std > 6.0

    return {
        "estimatedAge": round(median_age, 2),
        "qualityWeightedMeanAge": round(weighted_mean, 2),
        "frameSpreadStd": round(spread_std, 2),
        "inconsistentPredictions": inconsistent,
        "predictionInterval": {
            "lower": round(max(1.0, median_age - calibrated_margin), 2),
            "upper": round(min(100.0, median_age + calibrated_margin), 2),
        },
        "uncertainty": round(calibrated_margin, 2),
        "framesAggregated": len(frame_ages),
        "modelVersion": model_version,
    }

