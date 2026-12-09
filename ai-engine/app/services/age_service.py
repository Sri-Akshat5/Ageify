import logging
import time
from typing import Dict, List

import numpy as np

from app.core.config import model_registry
from app.core.image_utils import align_face_by_eyes, crop_face, decode_base64_image
from app.schemas.verification import AgeVerifyRequest
from face_quality.assessor import assess_face_quality
from inference.runtime import (
    ModelNotReadyError,
    _age_group,
    run_age_estimation,
    run_face_detection,
    run_facial_landmarks,
    run_insightface_age_estimation,
    run_mivolo_age_estimation,
)
from video_processing.aggregator import aggregate_video_age_predictions

logger = logging.getLogger("ageify.age_service")

MIN_DETECTION_SCORE = 0.25
MAX_FRAME_SPREAD_STD = 3.5
MIVOLO_MARGIN_YEARS = 4.5


def _estimate_aligned_multiscale(img: np.ndarray, bbox: Dict[str, int]) -> float:
    """Estimate age using eye-aligned crops (MiVOLO v2 with body+TTA when loaded, else custom multi-scale)."""
    crop_25 = crop_face(img, bbox, pad_ratio=0.25, square=True)
    try:
        lm = run_facial_landmarks(model_registry, crop_25, configuration=68)
        aligned_25 = align_face_by_eyes(crop_25, lm.get("points", []))
    except ModelNotReadyError:
        aligned_25 = crop_25

    if "mivolo_v2" in model_registry.sessions:
        mivolo_age = run_mivolo_age_estimation(model_registry, aligned_25, body_bgr=img, flip_tta=True)
        if "insightface_genderage" in model_registry.sessions and mivolo_age >= 12.0:
            ga_age = run_insightface_age_estimation(model_registry, aligned_25)
            if abs(ga_age - mivolo_age) <= 6.0:
                return 0.75 * mivolo_age + 0.25 * ga_age
        return mivolo_age

    crop_18 = crop_face(img, bbox, pad_ratio=0.18, square=True)
    try:
        lm18 = run_facial_landmarks(model_registry, crop_18, configuration=68)
        aligned_18 = align_face_by_eyes(crop_18, lm18.get("points", []))
    except ModelNotReadyError:
        aligned_18 = crop_18

    return float(
        np.mean(
            [
                float(run_age_estimation(model_registry, aligned_18)["estimatedAge"]),
                float(run_age_estimation(model_registry, aligned_25)["estimatedAge"]),
            ]
        )
    )


def execute_age_verification(req: AgeVerifyRequest) -> Dict[str, object]:
    t0 = time.perf_counter()
    if req.framesBase64:
        raw_frames = req.framesBase64
    elif req.imageBase64:
        raw_frames = [req.imageBase64]
    else:
        raise ValueError("Provide either imageBase64 or framesBase64")

    frame_ages: List[float] = []
    frame_sharpness: List[float] = []
    det_scores: List[float] = []
    last_det = None
    last_quality = None

    for b64 in raw_frames:
        img = decode_base64_image(b64)
        det = run_face_detection(model_registry, img)
        quality = assess_face_quality(img, det["boundingBox"], det["faceCount"])
        last_det = det
        last_quality = quality

        det_ok = det["faceDetected"] and det["faceCount"] == 1 and float(det.get("detectionScore", 0.0)) >= MIN_DETECTION_SCORE
        if det_ok and quality["qualityPassed"]:
            est = _estimate_aligned_multiscale(img, det["boundingBox"])
            frame_ages.append(est)
            frame_sharpness.append(float(quality["metrics"].get("sharpnessLaplacian", 50.0)))
            det_scores.append(float(det.get("detectionScore", 0.0)))

    min_required = min(3, len(raw_frames)) if len(raw_frames) >= 3 else 1
    logger.info(
        "AgeVerify | totalFrames=%d acceptedFrames=%d ages=%s lastQuality=%s",
        len(raw_frames),
        len(frame_ages),
        [round(a, 2) for a in frame_ages],
        last_quality,
    )

    if len(frame_ages) < min_required:
        feedback = list(last_quality["feedback"]) if last_quality and last_quality.get("feedback") else []
        if last_det and last_det.get("faceDetected") and float(last_det.get("detectionScore", 0.0)) < MIN_DETECTION_SCORE:
            feedback.append("LOW_FACE_CONFIDENCE")
        if not feedback:
            feedback.append("INSUFFICIENT_QUALITY_FRAMES")
        return {
            "decision": "RETRY_REQUIRED",
            "estimatedAge": None,
            "ageGroup": None,
            "confidence": "LOW",
            "framesAccepted": len(frame_ages),
            "feedback": feedback,
            "face": {"boundingBox": last_det["boundingBox"] if last_det else None},
        }

    effective_margin = (
        MIVOLO_MARGIN_YEARS
        if "mivolo_v2" in model_registry.sessions
        else model_registry.get_calibrated_margin()
    )

    if len(frame_ages) == 1:
        est_age_raw = frame_ages[0]
        spread_std = 0.0
        lower = round(max(0.1, est_age_raw - effective_margin), 2)
        upper = round(min(100.0, est_age_raw + effective_margin), 2)
    else:
        age_out = aggregate_video_age_predictions(
            frame_ages,
            frame_sharpness,
            effective_margin,
            model_registry.get_version("age_estimation"),
        )
        est_age_raw = float(age_out["estimatedAge"])
        spread_std = float(age_out["frameSpreadStd"])
        lower = float(age_out["predictionInterval"]["lower"])
        upper = float(age_out["predictionInterval"]["upper"])

        if spread_std > MAX_FRAME_SPREAD_STD:
            return {
                "decision": "RETRY_REQUIRED",
                "estimatedAge": None,
                "ageGroup": None,
                "confidence": "LOW",
                "framesAccepted": len(frame_ages),
                "feedback": ["INCONSISTENT_FRAMES", "HOLD_STEADY"],
                "face": {"boundingBox": last_det["boundingBox"] if last_det else None},
            }

    est_age = round(est_age_raw, 1)
    age_group = _age_group(est_age)
    avg_det = float(np.mean(det_scores))
    avg_sharp = float(np.mean(frame_sharpness))
    if len(frame_ages) >= 3 and spread_std <= 2.0 and avg_det >= 0.62 and avg_sharp >= 18.0:
        confidence = "HIGH"
    elif len(frame_ages) >= 1 and spread_std <= MAX_FRAME_SPREAD_STD:
        confidence = "MEDIUM"
    else:
        confidence = "LOW"

    response: Dict[str, object] = {
        "decision": "VERIFIED",
        "estimatedAge": est_age,
        "ageGroup": age_group,
        "confidence": confidence,
        "framesAccepted": len(frame_ages),
        "face": {
            "boundingBox": last_det["boundingBox"] if last_det else None,
            "detectionScore": round(avg_det, 3),
        },
    }

    if req.minimumAge is not None:
        if upper < req.minimumAge:
            decision, threshold_passed = "FAIL", False
        elif lower > req.minimumAge:
            decision, threshold_passed = "PASS", True
        else:
            decision, threshold_passed = "ALTERNATIVE_VERIFICATION_REQUIRED", False
        response["decision"] = decision
        response["minimumAge"] = req.minimumAge
        response["ageThresholdPassed"] = threshold_passed

    logger.info(
        "AgeVerify Result | decision=%s estAge=%s ageGroup=%s confidence=%s std=%.2f interval=[%s, %s] minAge=%s latencyMs=%.2f",
        response["decision"],
        est_age,
        age_group,
        confidence,
        spread_std,
        lower,
        upper,
        req.minimumAge,
        (time.perf_counter() - t0) * 1000.0,
    )

    return response
