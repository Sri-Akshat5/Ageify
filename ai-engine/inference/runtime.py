import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

from facial_landmarks.model import convert_68_to_56


class ModelNotReadyError(RuntimeError):
    def __init__(self, model_name: str):
        super().__init__(f"Trained weights for '{model_name}' are not available.")
        self.model_name = model_name


class OnnxModelRegistry:
    REQUIRED_MODELS = {
        "face_detection": "face_detection.onnx",
        "facial_landmarks": "facial_landmarks.onnx",
        "age_estimation": "age_estimation.onnx",
    }
    OPTIONAL_MODELS = {
        "mivolo_v2": "mivolo_v2_onnx/mivolo_v2_age.onnx",
        "insightface_genderage": "insightface/genderage.onnx",
    }

    def __init__(self, weights_dir: Optional[Path] = None):
        self.weights_dir = weights_dir or Path(os.getenv("AI_WEIGHTS_DIR", "/app/weights"))
        self.sessions: Dict[str, ort.InferenceSession] = {}
        self.manifests: Dict[str, dict] = {}
        self.reload()

    def reload(self) -> Dict[str, str]:
        self.sessions.clear()
        self.manifests.clear()
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if os.getenv("AI_DEVICE", "cpu") == "cuda" else ["CPUExecutionProvider"]

        for name, filename in {**self.REQUIRED_MODELS, **self.OPTIONAL_MODELS}.items():
            onnx_path = self.weights_dir / filename
            if onnx_path.exists() and onnx_path.is_file():
                self.sessions[name] = ort.InferenceSession(str(onnx_path), providers=providers)
                manifest_path = onnx_path.with_suffix(".manifest.json")
                if manifest_path.exists():
                    with open(manifest_path, "r", encoding="utf-8") as f:
                        self.manifests[name] = json.load(f)
        return self.statuses()

    def statuses(self) -> Dict[str, str]:
        return {
            name: ("READY" if name in self.sessions else "MODEL_NOT_READY")
            for name in self.REQUIRED_MODELS
        }

    def get_session(self, model_name: str) -> ort.InferenceSession:
        if model_name not in self.sessions:
            raise ModelNotReadyError(model_name)
        return self.sessions[model_name]

    def get_version(self, model_name: str) -> str:
        return self.manifests.get(model_name, {}).get("modelVersion", "unregistered")

    def get_calibrated_margin(self) -> float:
        return float(self.manifests.get("age_estimation", {}).get("metrics", {}).get("calibratedMargin90Pct", 4.0))


def _prep_rgb_tensor(img_bgr: np.ndarray, size: int) -> np.ndarray:
    resized = cv2.resize(img_bgr, (size, size))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.transpose(rgb, (2, 0, 1))[None, ...]  # (1, 3, H, W)


_HAAR_FACE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def run_face_detection(registry: OnnxModelRegistry, img_bgr: np.ndarray, score_threshold: float = 0.25) -> Dict[str, object]:
    sess = registry.get_session("face_detection")
    h, w = img_bgr.shape[:2]
    inp = _prep_rgb_tensor(img_bgr, 320)
    out = sess.run(None, {"input": inp})[0][0]  # (5, 20, 20)

    obj_probs = 1.0 / (1.0 + np.exp(-out[0]))
    grid_h, grid_w = obj_probs.shape
    candidates: List[Tuple[float, List[int]]] = []

    for gy in range(grid_h):
        for gx in range(grid_w):
            score = float(obj_probs[gy, gx])
            if score >= score_threshold:
                cx = (gx + 1.0 / (1.0 + np.exp(-out[1, gy, gx]))) / grid_w
                cy = (gy + 1.0 / (1.0 + np.exp(-out[2, gy, gx]))) / grid_h
                bw = float(1.0 / (1.0 + np.exp(-out[3, gy, gx])))
                bh = float(1.0 / (1.0 + np.exp(-out[4, gy, gx])))
                x1 = max(0, int((cx - bw / 2.0) * w))
                y1 = max(0, int((cy - bh / 2.0) * h))
                box_w = max(1, int(bw * w))
                box_h = max(1, int(bh * h))
                candidates.append((score, [x1, y1, box_w, box_h]))

    if not candidates:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        haar_boxes = _HAAR_FACE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        if len(haar_boxes) == 0:
            return {"faceDetected": False, "faceCount": 0, "boundingBox": None, "detectionScore": 0.0}
        best = max(haar_boxes, key=lambda b: int(b[2]) * int(b[3]))
        bx, by, bw_px, bh_px = int(best[0]), int(best[1]), int(best[2]), int(best[3])
        return {
            "faceDetected": True,
            "faceCount": len(haar_boxes),
            "boundingBox": {"x": bx, "y": by, "width": bw_px, "height": bh_px},
            "detectionScore": 0.5,
        }

    boxes = [c[1] for c in candidates]
    scores = [c[0] for c in candidates]
    idxs = cv2.dnn.NMSBoxes(boxes, scores, score_threshold, 0.4)
    kept = [int(i) for i in np.array(idxs).flatten()] if len(idxs) > 0 else [int(np.argmax(scores))]

    best_idx = max(kept, key=lambda idx: scores[idx])
    bx, by, bw_px, bh_px = boxes[best_idx]
    return {
        "faceDetected": True,
        "faceCount": len(kept),
        "boundingBox": {"x": bx, "y": by, "width": bw_px, "height": bh_px},
        "detectionScore": round(float(scores[best_idx]), 4),
    }


def run_facial_landmarks(
    registry: OnnxModelRegistry,
    face_bgr: np.ndarray,
    configuration: int = 68,
) -> Dict[str, object]:
    sess = registry.get_session("facial_landmarks")
    inp = _prep_rgb_tensor(face_bgr, 224)
    out = sess.run(None, {"input": inp})[0][0]  # (68, 3)

    pts_68 = [
        (round(float(np.clip(x, 0.0, 1.0)), 4), round(float(np.clip(y, 0.0, 1.0)), 4), round(float(1.0 / (1.0 + np.exp(-v))), 4))
        for x, y, v in out
    ]
    pts = convert_68_to_56(pts_68) if configuration == 56 else pts_68
    return {
        "configuration": configuration,
        "expected": configuration,
        "detected": len(pts),
        "points": pts,
    }


def _age_group(age: float) -> str:
    if age < 3:
        return "0-2"
    if age < 8:
        return "3-7"
    if age < 13:
        return "8-12"
    if age < 18:
        return "13-17"
    if age < 22:
        return "18-21"
    if age < 26:
        return "22-25"
    if age < 31:
        return "26-30"
    if age < 36:
        return "31-35"
    if age < 41:
        return "36-40"
    if age < 46:
        return "41-45"
    if age < 51:
        return "46-50"
    if age < 61:
        return "51-60"
    return "61+"


def run_age_estimation(registry: OnnxModelRegistry, aligned_face_bgr: np.ndarray) -> Dict[str, object]:
    sess = registry.get_session("age_estimation")
    inp = _prep_rgb_tensor(aligned_face_bgr, 224)
    inp_flip = _prep_rgb_tensor(cv2.flip(aligned_face_bgr, 1), 224)
    t0 = time.perf_counter()
    raw_1 = sess.run(None, {"input": inp})[0][0]
    raw_2 = sess.run(None, {"input": inp_flip})[0][0]
    latency_ms = (time.perf_counter() - t0) * 1000.0

    def _to_age(val) -> float:
        return float(np.clip(val if np.ndim(val) == 0 else (1.0 + np.sum(1.0 / (1.0 + np.exp(-val)))), 1.0, 100.0))

    est_age = 0.5 * (_to_age(raw_1) + _to_age(raw_2))
    margin = registry.get_calibrated_margin()
    return {
        "estimatedAge": round(est_age, 2),
        "predictionInterval": {"lower": round(max(1.0, est_age - margin), 2), "upper": round(min(100.0, est_age + margin), 2)},
        "uncertainty": round(margin, 2),
        "ageGroup": _age_group(est_age),
        "modelVersion": registry.get_version("age_estimation"),
        "inferenceLatencyMs": round(latency_ms, 2),
    }


_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_MIVOLO_NO_BODY = np.transpose((np.zeros((384, 384, 3), dtype=np.float32) - _IMAGENET_MEAN) / _IMAGENET_STD, (2, 0, 1))


def _prep_mivolo_letterbox(img_bgr: np.ndarray, size: int = 384) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    scale = min(size / max(h, 1), size / max(w, 1))
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    norm = (rgb - _IMAGENET_MEAN) / _IMAGENET_STD
    return np.transpose(norm, (2, 0, 1))


def run_mivolo_age_estimation(
    registry: OnnxModelRegistry,
    face_bgr: np.ndarray,
    body_bgr: Optional[np.ndarray] = None,
    flip_tta: bool = True,
) -> float:
    """Run MiVOLO v2 ONNX age estimator on an aligned face crop (+ optional full-frame body context)."""
    sess = registry.get_session("mivolo_v2")
    f1 = _prep_mivolo_letterbox(face_bgr, 384)
    b1 = _prep_mivolo_letterbox(body_bgr, 384) if body_bgr is not None else _MIVOLO_NO_BODY
    p1 = float(sess.run(None, {"faces_bodies": np.concatenate([f1, b1], axis=0)[None, ...]})[0][0][0])
    if not flip_tta:
        return float(np.clip(p1, 0.1, 100.0))

    f2 = _prep_mivolo_letterbox(cv2.flip(face_bgr, 1), 384)
    b2 = _prep_mivolo_letterbox(cv2.flip(body_bgr, 1), 384) if body_bgr is not None else _MIVOLO_NO_BODY
    p2 = float(sess.run(None, {"faces_bodies": np.concatenate([f2, b2], axis=0)[None, ...]})[0][0][0])
    return float(np.clip(0.5 * (p1 + p2), 0.1, 100.0))


def run_insightface_age_estimation(registry: OnnxModelRegistry, face_bgr: np.ndarray) -> float:
    """Run InsightFace genderage.onnx (96x96 RGB [0..255]) with horizontal-flip TTA."""
    sess = registry.get_session("insightface_genderage")
    in_name = sess.get_inputs()[0].name

    def _pred(bgr: np.ndarray) -> float:
        rgb = cv2.cvtColor(cv2.resize(bgr, (96, 96)), cv2.COLOR_BGR2RGB).astype(np.float32)
        inp = np.transpose(rgb, (2, 0, 1))[None, ...]
        out = sess.run(None, {in_name: inp})[0][0]
        return float(np.clip(out[2] * 100.0, 1.0, 100.0))

    return 0.5 * (_pred(face_bgr) + _pred(cv2.flip(face_bgr, 1)))


def run_passive_liveness(registry: OnnxModelRegistry, face_bgr: np.ndarray) -> Dict[str, object]:
    sess = registry.get_session("passive_liveness")
    inp = _prep_rgb_tensor(face_bgr, 224)
    logits = sess.run(None, {"input": inp})[0][0]
    exp_l = np.exp(logits - np.max(logits))
    probs = exp_l / np.sum(exp_l)
    spoof_prob = float(probs[1])
    return {
        "isGenuine": spoof_prob < 0.5,
        "spoofProbability": round(spoof_prob, 4),
        "attackCategory": "PRESENTATION_ATTACK" if spoof_prob >= 0.5 else "NONE",
        "modelVersion": registry.get_version("passive_liveness"),
    }

