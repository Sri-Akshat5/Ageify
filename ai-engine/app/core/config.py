import os
from pathlib import Path
from inference.runtime import OnnxModelRegistry

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_WEIGHTS_DIR = BASE_DIR / "weights"

WEIGHTS_DIR = Path(os.getenv("AI_WEIGHTS_DIR", str(DEFAULT_WEIGHTS_DIR)))
STATIC_DIR = Path(os.getenv("STATIC_DIR", "/app/static"))
AI_DEVICE = os.getenv("AI_DEVICE", "cpu")

model_registry = OnnxModelRegistry(weights_dir=WEIGHTS_DIR)

