"""Start AstroGate Insight Portal in Google Colab or a local Python session."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

PORT = int(os.environ.get("PORT", "8000"))
ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)


def wait_for_health(path: str = "/api/portal/health", timeout: int = 90) -> bool:
    deadline = time.time() + timeout
    url = f"http://127.0.0.1:{PORT}{path}"
    token = os.environ.get("COLAB_API_TOKEN", "")
    while time.time() < deadline:
        try:
            req = Request(url, headers={"X-Colab-API-Token": token} if token else {})
            with urlopen(req, timeout=3) as resp:
                if 200 <= resp.status < 300:
                    return True
        except Exception:
            time.sleep(1.5)
    return False


def main() -> None:
    cfg_path = ROOT / "scanner_config.json"
    token = os.environ.get("COLAB_API_TOKEN", "")
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            token = token or str(cfg.get("COLAB_API_TOKEN") or "")
        except Exception:
            pass
    env = os.environ.copy()
    if token:
        env["COLAB_API_TOKEN"] = token
    env["SCANNER_CONFIG_PATH"] = str(cfg_path)
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "portal_app:APP", "--host", "0.0.0.0", "--port", str(PORT), "--proxy-headers"],
        cwd=str(ROOT),
        env=env,
    )
    ok = wait_for_health()
    print("AstroGate Insight Portal")
    print("Local:", f"http://127.0.0.1:{PORT}/portal")
    if token:
        print("Public dashboard token:", token)
    print("Health:", "OK" if ok else "bekleniyor veya scanner ilk taramada")
    try:
        from google.colab import output  # type: ignore
        print("Colab pencere açılıyor...")
        try:
            output.serve_kernel_port_as_window(PORT, path="/portal")
        except TypeError:
            output.serve_kernel_port_as_window(PORT)
        print("Alternatif iframe:")
        try:
            output.serve_kernel_port_as_iframe(PORT, path="/portal", height=900)
        except TypeError:
            output.serve_kernel_port_as_iframe(PORT)
    except Exception:
        print("Colab dışı ortam: tarayıcıdan local URL'yi açın.")
    try:
        proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        proc.wait(timeout=10)


if __name__ == "__main__":
    main()
