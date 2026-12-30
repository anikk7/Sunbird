# Kestrel

A local photo editor for Mac. Pick the best frames from a burst, develop RAWs with editable masks, and export full-resolution JPEGs. Works without an AI account.

| Before (RAW) | After (Kestrel) |
| --- | --- |
| ![Spot-billed Pelican RAW before](docs/pelican-before.jpg) | ![Spot-billed Pelican edited in Kestrel](docs/pelican-after.jpg) |
| ![Grey Heron RAW before](docs/heron-before.jpg) | ![Grey Heron edited in Kestrel](docs/heron-after.jpg) |
| ![Pied Kingfisher RAW before](docs/kingfisher-before.jpg) | ![Pied Kingfisher edited in Kestrel](docs/kingfisher-after.jpg) |

Nikon Z6 II RAWs developed in Kestrel · [Dependencies and model terms](THIRD_PARTY.md)

## Start on macOS

1. Install [Python 3.12–3.14 for macOS](https://www.python.org/downloads/macos/) with Tk (Python 3.15 is not supported yet while `onnxruntime` adds 3.15 wheels). Tested on Apple silicon. If you use the python.org installer, run its **Install Certificates.command** once.
2. [Download the project ZIP](https://github.com/anikk7/kestrel/archive/refs/heads/main.zip) and extract it to a writable folder.
3. Launch Kestrel either from Terminal (`python3.12 launcher.py` — or `python3.13` / `python3.14` — inside the project folder) or by expanding **Kestrel.app.zip** and opening **Kestrel**. Because the app bundle is unsigned, macOS Gatekeeper may block a first double-click — open **System Settings → Privacy & Security → Open Anyway** (and if macOS isolates the downloaded app, **Kestrel** will simply ask you once to select the folder containing `launcher.py`).
4. Click **Start Kestrel**. The first run installs the pinned packages and, by default, about 278 MB of local models. Review [model terms](THIRD_PARTY.md) before starting.
5. Keep that window open. The editor opens at [127.0.0.1:8765](http://127.0.0.1:8765). Use **Stop server** when finished.

## Try a shoot

Choose Nikon (NEF/NRW), Canon (CR2/CR3), Sony (ARW) or Mixed. DNG, JPEG, PNG and TIFF are always included. RAW compatibility depends on the camera and LibRaw. Change the filter in **Setup**, then rescan.

**Import & Cull** → scan a folder or card, analyze, check the picks and import. **Library** → batch edit or double-click a photo. **Develop** → choose a look, adjust masks and export to **Edited**. Originals stay in place. The examples above are never imported automatically.

**Auto** estimates the scene. Override it for birds, animals and pets, human portraits or landscapes. People and landscapes keep the full frame. Review focus and framing before export.

## Privacy and AI

Settings, cached previews and edits live in `~/.kestrel`. The default library is `~/Pictures/Kestrel`. A fresh profile starts empty. Existing profiles keep their library.

AI providers start off. **Setup** checks Claude Code, Codex, Antigravity and Ollama. **Settings** lets you test them and assign a Judge, Architect and Reviewer. Cloud roles send previews and instructions, and may cost money. Provider **Auto** can try multiple services. Use local models and keep cloud roles off for private photos.

[MIT license](LICENSE) for Kestrel code · [Dependencies and credits](THIRD_PARTY.md) · Run tests with `.kestrel-runtime/bin/python -m unittest discover -s tests`
