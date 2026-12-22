#!/usr/bin/env python3
"""SAGE-EDGE Autonomous Master Launcher (Independent of any IDE).

Single-command entry point that:
1. Bootstraps / re-executes inside the project `.venv` automatically.
2. Verifies dependencies and model artifacts (trains & builds if missing).
3. Optionally runs smoke tests / pytest acceptance suite (--run-tests).
4. Picks a free port, launches the Mission Control server autonomously,
   waits for /api/health, prints Local & LAN URLs, and opens the browser.
5. Shuts down cleanly on Ctrl+C with zero orphaned processes.

Usage:
    python run_sage_edge.py                 # Normal standalone launch + open browser
    python run_sage_edge.py --lan           # Bind 0.0.0.0 & print LAN URL for judges/Pi
    python run_sage_edge.py --run-tests     # Run full verification before launching
    python run_sage_edge.py --rebuild       # Retrain & rebuild all 10 compressed models
    python run_sage_edge.py --no-browser    # Headless mode (e.g. SSH / Raspberry Pi)
    python run_sage_edge.py --port 8085     # Custom port
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser

PROJECT_ROOT = Path(__file__).resolve().parent


def _venv_python() -> Path:
    if os.name == "nt":
        return PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
    return PROJECT_ROOT / ".venv" / "bin" / "python"


def _ensure_venv_and_reexec(allow_setup: bool) -> None:
    """Re-execute inside .venv if launched with system Python."""
    vpy = _venv_python()
    current = Path(sys.executable).resolve()

    if vpy.exists() and current != vpy.resolve():
        cmd = [str(vpy), str(Path(__file__).resolve()), *sys.argv[1:]]
        raise SystemExit(subprocess.call(cmd, cwd=str(PROJECT_ROOT)))

    if not vpy.exists() and allow_setup:
        print("[SAGE-EDGE] Creating virtual environment in .venv ...")
        subprocess.check_call([sys.executable, "-m", "venv", str(PROJECT_ROOT / ".venv")], cwd=str(PROJECT_ROOT))
        vpy = _venv_python()
        req = PROJECT_ROOT / "requirements.txt"
        if req.exists():
            print("[SAGE-EDGE] Installing dependencies from requirements.txt ...")
            subprocess.check_call([str(vpy), "-m", "pip", "install", "-r", str(req)], cwd=str(PROJECT_ROOT))
        cmd = [str(vpy), str(Path(__file__).resolve()), *sys.argv[1:]]
        raise SystemExit(subprocess.call(cmd, cwd=str(PROJECT_ROOT)))


def _check_required_packages() -> list[str]:
    missing: list[str] = []
    for mod in ("numpy", "sklearn", "psutil", "fastapi", "uvicorn"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    return missing


def _find_free_port(host: str, preferred: int, max_tries: int = 12) -> int:
    for port in range(preferred, preferred + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"No free port found in range {preferred}-{preferred + max_tries - 1}")


def _get_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return str(s.getsockname()[0])
    except OSError:
        return "127.0.0.1"


def _wait_for_health(url: str, timeout_s: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(0.25)
    return False


def _print_banner(local_url: str, lan_url: str | None) -> None:
    line = "=" * 72
    print(f"\n{line}")
    print("  SAGE-EDGE | AICUXORA 2027 DEFENSE PS-01 | AUTONOMOUS RUNTIME")
    print("  Self-Adaptive, Energy-Aware Edge AI Framework")
    print(line)
    print(f"  Project Root : {PROJECT_ROOT}")
    print(f"  Python       : {sys.executable}")
    print(f"  Local URL    : {local_url}")
    if lan_url:
        print(f"  LAN URL      : {lan_url}  (share with judges / other devices)")
    print("  Mode         : Standalone (no IDE required)")
    print("  Stop Server  : Press Ctrl+C in this window")
    print(f"{line}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="SAGE-EDGE Standalone Master Launcher")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Preferred bind port (default: 8080)")
    parser.add_argument("--lan", action="store_true", help="Bind 0.0.0.0 and print LAN URL")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    parser.add_argument("--setup", action="store_true", help="Auto-create .venv and install requirements")
    parser.add_argument("--rebuild", action="store_true", help="Force retrain & rebuild all 10 models")
    parser.add_argument("--run-tests", action="store_true", help="Run smoke test & pytest before launch")
    parser.add_argument("--smoke-only", action="store_true", help="Run environment/artifact check and exit")
    args = parser.parse_args()

    _ensure_venv_and_reexec(allow_setup=args.setup)

    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    missing = _check_required_packages()
    if missing:
        print(f"[SAGE-EDGE] Missing packages: {missing}")
        print("[SAGE-EDGE] Run: python run_sage_edge.py --setup")
        print("            or:  pip install -r requirements.txt")
        raise SystemExit(1)

    manifest_path = PROJECT_ROOT / "artifacts" / "candidate_manifest.json"
    if args.rebuild or not manifest_path.exists():
        print("[SAGE-EDGE] Building model artifacts & benchmark manifest ...")
        subprocess.check_call(
            [sys.executable, str(PROJECT_ROOT / "scripts" / "train_and_build.py")],
            cwd=str(PROJECT_ROOT),
        )

    if args.run_tests or args.smoke_only:
        print("[SAGE-EDGE] Running smoke test ...")
        subprocess.check_call(
            [sys.executable, str(PROJECT_ROOT / "scripts" / "run_smoke_test.py")],
            cwd=str(PROJECT_ROOT),
        )
        print("[SAGE-EDGE] Running pytest acceptance & contract suite ...")
        subprocess.check_call(
            [sys.executable, "-m", "pytest", "tests/", "-v"],
            cwd=str(PROJECT_ROOT),
        )
        if args.smoke_only:
            print("[SAGE-EDGE] Autonomous self-check complete.")
            return

    bind_host = "0.0.0.0" if args.lan else args.host
    port = _find_free_port(bind_host, args.port)
    if port != args.port:
        print(f"[SAGE-EDGE] Port {args.port} busy; automatically switched to port {port}.")

    local_url = f"http://127.0.0.1:{port}"
    health_url = f"{local_url}/api/health"
    lan_url = f"http://{_get_lan_ip()}:{port}" if bind_host == "0.0.0.0" else None

    _print_banner(local_url, lan_url)

    def _open_when_ready() -> None:
        if _wait_for_health(health_url, timeout_s=15.0):
            print(f"[SAGE-EDGE] HEALTH OK — Mission Control live at {local_url}")
            if not args.no_browser:
                try:
                    webbrowser.open(local_url, new=2)
                except Exception:
                    pass
        else:
            print("[SAGE-EDGE] Warning: /api/health did not respond within 15s.")

    threading.Thread(target=_open_when_ready, name="sage-edge-opener", daemon=True).start()

    import uvicorn
    from dashboard.server import app

    try:
        uvicorn.run(app, host=bind_host, port=port, log_level="info")
    except KeyboardInterrupt:
        print("\n[SAGE-EDGE] Shutdown requested. Exiting cleanly.")


if __name__ == "__main__":
    main()
