import json
import numpy as np
import torch

from age_estimation.models import CustomResNet18Age, LightweightAgeCNN, OrdinalResNet18Age
from app.routers.health import health
from evaluation.metrics import age_metrics, calibrate_conformal_margin
from face_detection.model import CustomFaceDetectorCNN
from face_quality.assessor import assess_face_quality
from facial_landmarks.model import CustomLandmarkCNN, convert_68_to_56
from video_processing.aggregator import aggregate_video_age_predictions


def test_custom_architectures_forward_pass():
    x_det = torch.randn(2, 3, 320, 320)
    assert CustomFaceDetectorCNN()(x_det).shape == (2, 5, 20, 20)

    x_224 = torch.randn(2, 3, 224, 224)
    assert CustomLandmarkCNN(68)(x_224).shape == (2, 68, 3)
    assert LightweightAgeCNN()(x_224).shape == (2,)
    assert CustomResNet18Age()(x_224).shape == (2,)
    logits = OrdinalResNet18Age(max_age=100)(x_224)
    assert logits.shape == (2, 99)
    assert OrdinalResNet18Age.logits_to_expected_age(logits).shape == (2,)


def test_68_to_56_landmark_mapping():
    pts_68 = [(float(i), float(i), 1.0) for i in range(68)]
    pts_56 = convert_68_to_56(pts_68)
    assert len(pts_56) == 56


def test_quality_assessment_no_face():
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    res = assess_face_quality(img, face_box=None, face_count=0)
    assert res["qualityPassed"] is False
    assert "KEEP_FACE_INSIDE_FRAME" in res["feedback"]


def test_metrics_and_conformal_calibration():
    y_true = np.array([15.0, 17.0, 20.0, 25.0, 30.0])
    y_pred = np.array([16.0, 19.0, 21.0, 24.0, 28.0])
    m = age_metrics(y_true, y_pred, adult_threshold=18.0)
    assert m["mae"] > 0
    margin = calibrate_conformal_margin(y_true, y_pred, alpha=0.2)
    assert margin >= 1.0


def test_fastapi_health_endpoint():
    resp = health()
    assert resp.status_code == 200
    body = json.loads(resp.body)
    assert body["status"] == "UP"
    assert "age_estimation" in body["models"]


def test_video_age_aggregator():
    res = aggregate_video_age_predictions([25.0, 27.0, 26.0, 24.0, 26.0], [100.0, 120.0, 110.0, 90.0, 105.0], 3.0, "1.0.0")
    assert res["estimatedAge"] == 26.0
    assert res["inconsistentPredictions"] is False
