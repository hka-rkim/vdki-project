"""Use a running ComfyUI server, or start one for the duration of a `with` block."""

import contextlib
import subprocess
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path


def is_running(address: str) -> bool:
    try:
        with urllib.request.urlopen(f"http://{address}/system_stats", timeout=2):
            return True
    except OSError:
        return False


@contextlib.contextmanager
def comfy_server(
    comfy_dir: str | Path = "~/ComfyUI", address: str = "127.0.0.1:8188", startup_timeout: float = 180
) -> Iterator[str]:
    """Yield the server address. Starts ComfyUI if nothing is listening and stops it again afterwards;
    an already running server (e.g. one you watch in the browser) is reused and left running."""
    if is_running(address):
        print(f"using running ComfyUI at {address}", flush=True)
        yield address
        return

    comfy_dir = Path(comfy_dir).expanduser()
    host, port = address.split(":")
    log = (comfy_dir / "comfyui.log").open("w")
    print(f"starting ComfyUI from {comfy_dir} (log: {log.name})", flush=True)
    proc = subprocess.Popen(
        [str(comfy_dir / ".venv/bin/python"), "main.py", "--listen", host, "--port", port],
        cwd=comfy_dir,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    try:
        deadline = time.time() + startup_timeout
        while not is_running(address):
            if proc.poll() is not None:
                raise RuntimeError(f"ComfyUI exited during startup, see {log.name}")
            if time.time() > deadline:
                raise TimeoutError(f"ComfyUI did not start within {startup_timeout}s, see {log.name}")
            time.sleep(1)
        yield address
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()
        print("ComfyUI stopped", flush=True)
