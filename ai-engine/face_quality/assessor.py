from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np


def assess_face_quality(
    image_bgr: np.ndarray,
    face_box: Optional[Dict[str, int]],
    face_count: int,
    landmark_visibilities: Optional[List[float]] = None,
    head_pose: Optional[Tuple[float, float, float]] = None,
) -> Dict[str, object]:
    """Mathematical OpenCV face quality assessment with actionable feedback."""
    feedback: List[str] = []
    h, w = image_bgr.shape[:2]

    if face_count == 0 or face_box is None:
        return {
            "qualityPassed": False,
            "feedback": ["KEEP_FACE_INSIDE_FRAME"],
            "metrics": {"faceCount": face_count, "width": w, "height": h},
        }
    if face_count > 1:
        return {
            "qualityPassed": False,
            "feedback": ["SINGLE_FACE_ONLY"],
            "metrics": {"faceCount": face_count, "width": w, "height": h},
        }

    bx, by, bw, bh = face_box["x"], face_box["y"], face_box["width"], face_box["height"]
    x1, y1 = max(0, bx), max(0, by)
    x2, y2 = min(w, bx + bw), min(h, by + bh)
    face_crop = image_bgr[y1:y2, x1:x2]
    if face_crop.size == 0:
        return {"qualityPassed": False, "feedback": ["KEEP_FACE_INSIDE_FRAME"], "metrics": {}}

    gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    overexposed_ratio = float(np.mean(gray >= 245))
    underexposed_ratio = float(np.mean(gray <= 20))
    face_area_ratio = float((bw * bh) / max(w * h, 1))

    if bw < 65 or bh < 65 or face_area_ratio < 0.035:
        feedback.append("MOVE_CLOSER")
    elif face_area_ratio > 0.65:
        feedback.append("MOVE_FARTHER")

    if bx < 5 or by < 5 or (bx + bw) > (w - 5) or (by + bh) > (h - 5):
        feedback.append("KEEP_FACE_INSIDE_FRAME")

    if laplacian_var < 15.0:
        feedback.append("HOLD_STEADY")

    if brightness < 55.0 or underexposed_ratio > 0.35 or brightness > 215.0 or overexposed_ratio > 0.35:
        feedback.append("IMPROVE_LIGHTING")

    if head_pose is not None:
        yaw, pitch, roll = head_pose
        if abs(yaw) > 20.0 or abs(pitch) > 20.0 or abs(roll) > 15.0:
            feedback.append("LOOK_STRAIGHT")

    if landmark_visibilities is not None and len(landmark_visibilities) > 0:
        if float(np.mean(landmark_visibilities)) < 0.6:
            feedback.append("REMOVE_OBSTRUCTION")

    return {
        "qualityPassed": len(feedback) == 0,
        "feedback": feedback,
        "metrics": {
            "resolution": {"width": w, "height": h},
            "faceSizeRatio": round(face_area_ratio, 4),
            "sharpnessLaplacian": round(laplacian_var, 2),
            "brightness": round(brightness, 2),
            "overexposedRatio": round(overexposed_ratio, 4),
            "underexposedRatio": round(underexposed_ratio, 4),
        },
    }

