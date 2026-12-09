import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.core.config import STATIC_DIR
from app.routers import health, internal, verification

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def create_app() -> FastAPI:
    application = FastAPI(
        title="Ageify AI Engine",
        version="0.3.0",
        description="Open-source in-house PyTorch/ONNX age estimation and face liveness service.",
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(health.router)
    application.include_router(verification.router)
    application.include_router(internal.router)

    if STATIC_DIR.exists() and STATIC_DIR.is_dir():
        application.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")

    return application


app = create_app()
