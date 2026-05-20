"""Start AstroGate Insight Portal as a background process in Google Colab."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
PORT = int(os.environ.get("PORT", "8000"))
LOG_PATH = Path(os.environ.get("ASTROGATE_LOG_PATH", "/content/astrogate_portal.log"))
PID_PATH = Path(os.environ.get("ASTROGATE_PID_PATH", "/content/astrogate_portal.pid"))


def read_config_token() -> str:
    cfg_path = ROOT / "scanner_config.json"
    token = os.environ.get("COLAB_API_TOKEN", "").strip()
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            token = token or str(cfg.get("COLAB_API_TOKEN") or "").strip()
        except Exception:
            pass
    return token


def stop_previous() -> None:
    if not PID_PATH.exists():
        return
    try:
        pid = int(PID_PATH.read_text().strip())
        os.kill(pid, signal.SIGTERM)
        time.sleep(1.0)
    except Exception:
        pass
    try:
        PID_PATH.unlink(missing_ok=True)
    except Exception:
        pass


def wait_for_health(token: str, timeout: int = 120) -> bool:
    deadline = time.time() + timeout
    url = f"http://127.0.0.1:{PORT}/api/portal/health"
    headers = {"X-Colab-API-Token": token} if token else {}
    while time.time() < deadline:
        try:
            req = Request(url, headers=headers)
            with urlopen(req, timeout=5) as resp:
                if 200 <= resp.status < 300:
                    return True
        except Exception:
            time.sleep(1.5)
    return False


def main() -> int:
    os.chdir(ROOT)
    stop_previous()
    token = read_config_token()
    env = os.environ.copy()
    if token:
        env["COLAB_API_TOKEN"] = token
    env["SCANNER_CONFIG_PATH"] = str(ROOT / "scanner_config.json")
    env["PORT"] = str(PORT)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    log = LOG_PATH.open("a", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "portal_app:APP", "--host", "0.0.0.0", "--port", str(PORT), "--proxy-headers"],
        cwd=str(ROOT),
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        text=True,
    )
    PID_PATH.write_text(str(proc.pid), encoding="utf-8")
    ok = wait_for_health(token)
    print(json.dumps({
        "ok": ok,
        "pid": proc.pid,
        "port": PORT,
        "portal": f"http://127.0.0.1:{PORT}/portal",
        "health": f"http://127.0.0.1:{PORT}/api/portal/health",
        "log": str(LOG_PATH),
        "token_required": bool(token),
        "token": token,
    }, ensure_ascii=False, indent=2))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
