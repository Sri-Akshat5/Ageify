import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Tuple

import torch

from training.dataset_validator import file_sha256


def export_to_onnx_and_register(
    model: torch.nn.Module,
    checkpoint_path: Path,
    onnx_output_path: Path,
    input_shape: Tuple[int, ...],
    model_name: str,
    model_type: str,
    model_version: str,
    architecture: str,
    dataset_versions: Dict[str, str],
    dataset_licenses: Dict[str, str],
    metrics: Dict[str, float],
) -> Path:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    onnx_output_path.parent.mkdir(parents=True, exist_ok=True)
    dummy_input = torch.randn(*input_shape)
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_output_path),
        export_params=True,
        opset_version=18,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )

    checksum = file_sha256(onnx_output_path)
    manifest = {
        "modelName": model_name,
        "modelType": model_type,
        "modelVersion": model_version,
        "architecture": architecture,
        "trainedAt": datetime.now(timezone.utc).isoformat(),
        "datasetVersions": dataset_versions,
        "datasetLicenses": dataset_licenses,
        "metrics": metrics,
        "checksumSha256": checksum,
        "artifactPath": str(onnx_output_path),
        "status": "EVALUATION",
    }
    manifest_path = onnx_output_path.with_suffix(".manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest_path

