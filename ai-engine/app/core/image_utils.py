import base64
from typing import Optional

import cv2
import numpy as np
from fastapi.responses import JSONResponse


def decode_base64_image(image_b64: str) -> np.ndarray:
    payload = image_b64.split(",")[-1].strip()
    payload += "=" * (-len(payload) % 4)
    raw = base64.b64decode(payload)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Invalid image data")
    return img


def crop_face(img: np.ndarray, box: Optional[dict], pad_ratio: float = 0.25, square: bool = True) -> np.ndarray:
    if not box:
        return img
    h, w = img.shape[:2]
    bx, by, bw, bh = int(box["x"]), int(box["y"]), int(box["width"]), int(box["height"])
    if square:
        side = int(max(bw, bh) * (1.0 + pad_ratio))
        cx, cy = bx + bw // 2, by + bh // 2
        x1 = max(0, cx - side // 2)
        y1 = max(0, cy - side // 2)
        x2 = min(w, x1 + side)
        y2 = min(h, y1 + side)
    else:
        x1 = max(0, bx)
        y1 = max(0, by)
        x2 = min(w, bx + bw)
        y2 = min(h, by + bh)
    crop = img[y1:y2, x1:x2]
    return crop if crop.size > 0 else img


def align_face_by_eyes(face_bgr: np.ndarray, points_68: list) -> np.ndarray:
    """Level head roll using 68-point eye landmarks (indices 36..41 and 42..47)."""
    if not points_68 or len(points_68) < 48:
        return face_bgr
    left_pts = np.array(points_68[36:42], dtype=np.float32)
    right_pts = np.array(points_68[42:48], dtype=np.float32)
    if float(np.mean(left_pts[:, 2])) < 0.3 or float(np.mean(right_pts[:, 2])) < 0.3:
        return face_bgr
    lx, ly = float(np.mean(left_pts[:, 0])), float(np.mean(left_pts[:, 1]))
    rx, ry = float(np.mean(right_pts[:, 0])), float(np.mean(right_pts[:, 1]))
    dx, dy = rx - lx, ry - ly
    if dx <= 0.1:
        return face_bgr
    angle = float(np.degrees(np.arctan2(dy, dx)))
    if not (2.0 <= abs(angle) <= 25.0):
        return face_bgr
    h, w = face_bgr.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    return cv2.warpAffine(face_bgr, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def model_not_ready_response(model_name: str) -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={
            "errorCode": "MODEL_NOT_READY",
            "model": model_name,
            "modelStatus": "UNTRAINED",
            "message": f"Trained weights for '{model_name}' are not available. Train or place ONNX weights in weights/.",
        },
    )

