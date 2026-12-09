"""Download Ageify ONNX model pack from Hugging Face (Sri-akshat5/Ageify)."""

from pathlib import Path


def main() -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit("Install huggingface_hub first: pip install huggingface_hub") from exc

    weights_dir = Path(__file__).resolve().parent.parent / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading Sri-akshat5/Ageify into {weights_dir} ...")
    snapshot_download("Sri-akshat5/Ageify", local_dir=str(weights_dir))
    print("Done.")


if __name__ == "__main__":
    main()
