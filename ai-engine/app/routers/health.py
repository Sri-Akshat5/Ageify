from fastapi import APIRouter
from fastapi.responses import JSONResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.core.config import AI_DEVICE, model_registry

router = APIRouter(tags=["Health & Metrics"])


@router.get("/internal/v1/health")
def health() -> JSONResponse:
    statuses = model_registry.statuses()
    return JSONResponse(
        status_code=200,
        content={
            "service": "ageify-ai-engine",
            "status": "UP",
            "allModelsReady": all(s == "READY" for s in statuses.values()),
            "models": statuses,
            "device": AI_DEVICE,
        },
    )


@router.post("/internal/v1/models/reload")
def reload_models() -> JSONResponse:
    return JSONResponse(status_code=200, content={"models": model_registry.reload()})


@router.get("/metrics")
def metrics() -> PlainTextResponse:
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)

