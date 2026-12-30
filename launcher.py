"""Kestrel desktop launcher. Standard library only, separate from the server environment."""

import hashlib
import os
from pathlib import Path
import platform
import queue
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser

ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".kestrel-runtime"
PY = ENV / "bin/python"
REQ = ROOT / "requirements.txt"
STAMP = ENV / "installed"
LOG = Path.home() / ".kestrel" / "launcher.log"
WATCH_CMD = Path.home() / ".kestrel" / "server-log.command"
PORT = int(os.environ.get("PORT", "8765"))
URL = f"http://127.0.0.1:{PORT}"


def open_terminal_log():
    """Open a macOS Terminal window streaming ~/.kestrel/launcher.log live."""
    if sys.platform != "darwin":
        return
    LOG.parent.mkdir(exist_ok=True)
    if not LOG.exists():
        LOG.write_text("")
    WATCH_CMD.write_text(
        "#!/bin/zsh\n"
        "clear\n"
        f"echo 'Kestrel FastAPI server log ({LOG})'\n"
        "echo '------------------------------------------------------------------'\n"
        f"tail -n +1 -F '{LOG}'\n"
    )
    WATCH_CMD.chmod(0o755)
    subprocess.Popen(["open", "-a", "Terminal", str(WATCH_CMD)])


def prepare(models, status, isnet=True):
    """Only sync when requirements change or the user moves the folder."""
    if not ((3, 12) <= sys.version_info[:2] <= (3, 14)):
        found = f"{sys.version_info.major}.{sys.version_info.minor}"
        extra = " (onnxruntime has no 3.15 wheels yet)" if sys.version_info[:2] >= (3, 15) else ""
        raise RuntimeError(
            f"Kestrel requires Python 3.12–3.14 (found {found}){extra}. "
            "Install Python 3.12–3.14 from python.org."
        )
    if sys.platform == "darwin" and platform.machine() != "arm64":
        raise RuntimeError(
            f"Kestrel requires Apple silicon (arm64), but Python ran as {platform.machine()}. "
            "Re-launch with: arch -arm64 python3.12 launcher.py"
        )
    LOG.parent.mkdir(exist_ok=True)
    fingerprint = hashlib.sha256(
        REQ.read_bytes() + str(ROOT).encode() + sys.version.encode() + platform.machine().encode()
    ).hexdigest()
    with LOG.open("w") as output:

        def run(*cmd):
            res = subprocess.run(cmd, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
            if res.returncode != 0:
                output.flush()
                lines = [ln.strip() for ln in LOG.read_text(errors="replace").splitlines() if ln.strip()]
                err = next((ln for ln in reversed(lines) if ln.startswith("ERROR:")), lines[-1] if lines else f"exit {res.returncode}")
                raise RuntimeError(err)

        if not (PY.exists() and STAMP.exists() and STAMP.read_text() == fingerprint):
            status("Preparing the private Python environment…")
            run(sys.executable, "-m", "venv", "--clear", str(ENV))
            status("Installing dependencies from PyPI…")
            run(
                str(PY),
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--only-binary=:all:",
                "-r",
                str(REQ),
            )
            run(str(PY), "-m", "pip", "check")
            STAMP.write_text(fingerprint)
        if models or isnet:
            status("Checking and downloading local models…")
            names = ["face_detection_yunet_2023mar.onnx", "depth_anything_v2_vits.onnx"] if models else []
            if isnet:
                names.append("isnet-general-use.onnx")
            run(str(PY), "setup_models.py", *names)


def start():
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", PORT))
        except OSError as exc:
            raise RuntimeError(f"Port {PORT} is in use. Close the previous server first.") from exc
    with LOG.open("a") as log:
        log.write(f"\n=== Starting Kestrel FastAPI server at {URL} ===\n")
        log.flush()
        proc = subprocess.Popen(
            [
                str(PY),
                "-m",
                "uvicorn",
                "kestrel.server:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(PORT),
            ],
            cwd=ROOT,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
            stdout=log,
            stderr=log,
        )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for _ in range(240):
        if proc.poll() is not None:
            raise RuntimeError("Server exited during startup.")
        try:
            with opener.open(URL, timeout=0.4) as response:
                if b"<title>Kestrel" in response.read(2048):
                    return proc
        except OSError:
            pass
        time.sleep(0.25)
    proc.terminate()
    raise RuntimeError("Server did not respond in time.")


def main():
    import tkinter as tk
    from tkinter import messagebox, ttk

    root = tk.Tk()
    root.title("Kestrel")
    root.resizable(False, False)
    panel = ttk.Frame(root, padding=26)
    panel.pack()
    ttk.Label(panel, text="Kestrel", font=("Helvetica", 26, "bold")).pack(anchor="w")
    ttk.Label(panel, text="Import  /  Select  /  Develop", font=("Helvetica", 13)).pack(
        anchor="w", pady=(2, 18)
    )
    models = tk.BooleanVar(value=True)
    option = ttk.Checkbutton(panel, text="Install face and depth models if missing (100 MB)", variable=models)
    option.pack(anchor="w")
    isnet = tk.BooleanVar(value=True)
    subject = ttk.Checkbutton(panel, text="Add IS-Net for wildlife masks (178 MB, see terms)", variable=isnet)
    subject.pack(anchor="w")
    show_log = tk.BooleanVar(value=True)
    log_chk = ttk.Checkbutton(panel, text="Show live FastAPI server log in Terminal", variable=show_log)
    log_chk.pack(anchor="w")
    ttk.Label(
        panel,
        text="First start installs Python packages. Optional models come from\nGitHub and Hugging Face. See third-party terms before use.",
    ).pack(anchor="w", pady=8)
    links = ttk.Frame(panel)
    links.pack(anchor="w")
    ttk.Button(
        links,
        text="Third-party terms",
        command=lambda: subprocess.Popen(["open", "-t", str(ROOT / "THIRD_PARTY.md")]),
    ).pack(side="left")
    ttk.Button(
        links,
        text="Open Terminal log",
        command=open_terminal_log,
    ).pack(side="left", padx=(8, 0))
    status = tk.StringVar(value="Ready to start on this Mac")
    ttk.Label(panel, textvariable=status, wraplength=410).pack(anchor="w", pady=16)
    row = ttk.Frame(panel)
    row.pack(fill="x")
    pending = queue.Queue()
    process = None
    busy = False

    def worker(install, wildlife):
        try:
            prepare(install, pending.put, wildlife)
            pending.put("Starting the local server…")
            pending.put(start())
        except Exception as exc:
            pending.put(exc)

    def launch():
        nonlocal busy
        if busy:
            return
        if process and process.poll() is None:
            webbrowser.open(URL)
            return
        busy = True
        option.configure(state="disabled")
        subject.configure(state="disabled")
        log_chk.configure(state="disabled")
        button.configure(state="disabled")
        if show_log.get():
            LOG.parent.mkdir(exist_ok=True)
            LOG.write_text("Preparing Kestrel…\n")
            open_terminal_log()
        threading.Thread(target=worker, args=(models.get(), isnet.get()), daemon=True).start()

    def stop():
        nonlocal process
        if busy:
            return
        if process and process.poll() is None:
            if not messagebox.askyesno(
                "Stop Kestrel?", "Wait for any edits and exports to finish first. Stop the server now?"
            ):
                return
            process.terminate()
            with LOG.open("a") as log:
                log.write("\n=== Kestrel server stopped ===\n")
            status.set("Stopping server…")
            button.configure(state="disabled")
        else:
            root.destroy()

    def poll():
        nonlocal process, busy
        while not pending.empty():
            msg = pending.get()
            if isinstance(msg, str):
                status.set(msg)
                continue
            busy = False
            button.configure(state="normal")
            if isinstance(msg, Exception):
                option.configure(state="normal")
                status.set(f"{str(msg)[:160]} See {LOG}. If model download failed, uncheck models and retry.")
            else:
                process = msg
                status.set("Running at " + URL + "  ·  Keep this window open")
                button.configure(text="Open editor")
                webbrowser.open(URL)
        if process and process.poll() is not None:
            status.set("Server stopped." if process.returncode in (0, -15) else f"Server exited. See {LOG}")
            process = None
            button.configure(state="normal", text="Start Kestrel")
            option.configure(state="normal")
        subject.configure(state="disabled" if busy or process else "normal")
        log_chk.configure(state="disabled" if busy or process else "normal")
        close.configure(state="disabled" if busy else "normal", text="Stop server" if process else "Quit")
        root.after(200, poll)

    close = ttk.Button(row, text="Quit", command=stop)
    close.pack(side="left")
    button = ttk.Button(row, text="Start Kestrel", command=launch)
    button.pack(side="right")
    root.protocol("WM_DELETE_WINDOW", stop)
    root.bind("<Return>", lambda event: button.invoke())
    root.after(200, poll)
    root.mainloop()


if __name__ == "__main__":
    main()
