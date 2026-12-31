"""Download optional upstream models to a local installation and verify before use."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import subprocess
import tempfile
import argparse

MODELS = {
    "face_detection_yunet_2023mar.onnx": (
        "https://huggingface.co/opencv/face_detection_yunet/resolve/3cc26e7f1014a5ee5d74a42acee58bafc9d0a310/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    "depth_anything_v2_vits.onnx": (
        "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx/model.onnx",
        "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c",
    ),
    "isnet-general-use.onnx": (
        "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx",
        "60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a",
    ),
}
ROOT = Path(__file__).resolve().parent / "models"


def install(name):
    url, digest = MODELS[name]
    ROOT.mkdir(exist_ok=True)
    target = ROOT / name
    if target.is_file():
        print(f"Model already present: {name}", flush=True)
        return
    print(f"Downloading {name}...", flush=True)
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        part = Path(tmp) / "download"
        subprocess.run(
            [
                "curl",
                "-q",
                "-fsSL",
                "--proto",
                "=https",
                "--max-time",
                "600",
                "--retry",
                "2",
                "-o",
                str(part),
                url,
            ],
            check=True,
        )
        with part.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Checksum failed for {name}")
        part.replace(target)
    print(f"Installed {name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", choices=tuple(MODELS))
    args = parser.parse_args()
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(install, dict.fromkeys(args.names)))
