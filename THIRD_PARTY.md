# Dependencies, data and credits

Kestrel's original code is [MIT licensed](LICENSE). External packages, services, models and photographs retain their own terms. This distribution contains source, a small macOS launcher and example JPEGs. It excludes third-party executables, trained weights, datasets and user libraries.

## Optional models

Both download boxes are selected by default. Clear either before first start to skip it. [The downloader](setup_models.py) fetches the files over HTTPS and checks SHA-256 before installing. Previously installed models remain available. Without a model, Kestrel uses approximate saliency or depth, or applies global portrait corrections without face masks.

| Component | Use and terms |
| --- | --- |
| [IS-Net](https://github.com/xuebinqin/DIS) | Subject masks. The upstream project lists Apache-2.0 for code. The [rembg conversion](https://github.com/danielgatis/rembg/releases/tag/v0.0.0) is a separate download. [Permission for the pretrained weights](https://github.com/xuebinqin/DIS/issues/150) is unclear. This project is intended for personal, non-commercial photography. Check upstream terms before using these weights, especially commercially or in a redistribution. Skip this download if you cannot establish permission. |
| [Depth Anything V2 Small](https://huggingface.co/onnx-community/depth-anything-v2-small) | Relative depth. The Small ONNX model card lists Apache-2.0. Other sizes have different terms. |
| [OpenCV YuNet](https://huggingface.co/opencv/face_detection_yunet) | Face boxes for portrait metering, with no identity matching. The model card lists MIT. |

## Software and services

[requirements.txt](requirements.txt) pins the Python environment. FastAPI and HTTPX use MIT, Uvicorn and NumPy use BSD-style licenses, Pillow uses MIT-CMU, OpenCV uses Apache-2.0, and ONNX Runtime uses MIT. [rawpy](https://github.com/letmaik/rawpy) is MIT and its binary distribution has [LibRaw terms](https://github.com/letmaik/rawpy/blob/main/LICENSE.LibRaw). Installed wheels can include additional components and notices. Review those licenses before redistributing a bundled runtime.

Optional tools are installed separately. Follow the official instructions for [Claude Code](https://code.claude.com/docs/en/setup), [Codex](https://developers.openai.com/codex/cli/), [Antigravity CLI](https://antigravity.google/docs/getting-started/?tab=cli) or [Ollama](https://ollama.com/download/mac). Sign in with the CLI or start Ollama and run `ollama pull gemma4:latest`. Exact model availability depends on your installation and account. Provider terms, permissions and rates apply. The app runs on loopback for a single trusted user. Do not expose it as a network service.

## Photographs

The example pairs in `docs/` are resized, metadata-stripped JPEG exports of original Nikon Z6 II wildlife RAW photographs taken by the author at Ranganthittu Bird Sanctuary and developed in Kestrel.
