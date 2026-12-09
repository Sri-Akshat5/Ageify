from typing import Optional
from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.core.config import model_registry
from app.core.image_utils import decode_base64_image, model_not_ready_response
from app.schemas.verification import AgeAggregateRequest, ImageRequest
from face_quality.assessor import assess_face_quality
from inference.runtime import (
    ModelNotReadyError,
    run_age_estimation,
    run_face_detection,
    run_facial_landmarks,
)
from video_processing.aggregator import aggregate_video_age_predictions

router = APIRouter(prefix="/internal/v1", tags=["Internal AI"])


@router.post("/face/detect")
def detect_face(req: Optional[ImageRequest] = None) -> JSONResponse:
    try:
        model_registry.get_session("face_detection")
        if req is None:
            return JSONResponse(status_code=400, content={"errorCode": "INVALID_REQUEST", "message": "imageBase64 required"})
        return JSONResponse(status_code=200, content=run_face_detection(model_registry, decode_base64_image(req.imageBase64)))
    except ModelNotReadyError as e:
        return model_not_ready_response(e.model_name)


@router.post("/face/landmarks")
def detect_landmarks(req: Optional[ImageRequest] = None) -> JSONResponse:
    try:
        model_registry.get_session("facial_landmarks")
        if req is None:
            return JSONResponse(status_code=400, content={"errorCode": "INVALID_REQUEST", "message": "imageBase64 required"})
        return JSONResponse(status_code=200, content=run_facial_landmarks(model_registry, decode_base64_image(req.imageBase64), req.landmarkConfiguration))
    except ModelNotReadyError as e:
        return model_not_ready_response(e.model_name)


@router.post("/face/quality")
def evaluate_quality(req: ImageRequest) -> JSONResponse:
    img = decode_base64_image(req.imageBase64)
    h, w = img.shape[:2]
    if model_registry.statuses()["face_detection"] == "READY":
        det = run_face_detection(model_registry, img)
        return JSONResponse(status_code=200, content=assess_face_quality(img, det["boundingBox"], det["faceCount"]))
    return JSONResponse(status_code=200, content=assess_face_quality(img, {"x": 0, "y": 0, "width": w, "height": h}, 1))


@router.post("/age/estimate")
def estimate_age(req: Optional[ImageRequest] = None) -> JSONResponse:
    try:
        model_registry.get_session("age_estimation")
        if req is None:
            return JSONResponse(status_code=400, content={"errorCode": "INVALID_REQUEST", "message": "imageBase64 required"})
        return JSONResponse(status_code=200, content=run_age_estimation(model_registry, decode_base64_image(req.imageBase64)))
    except ModelNotReadyError as e:
        return model_not_ready_response(e.model_name)


@router.post("/age/aggregate")
def aggregate_age(req: AgeAggregateRequest) -> JSONResponse:
    return JSONResponse(
        status_code=200,
        content=aggregate_video_age_predictions(
            req.frameAges,
            req.frameSharpness,
            model_registry.get_calibrated_margin(),
            model_registry.get_version("age_estimation"),
        ),
    )
