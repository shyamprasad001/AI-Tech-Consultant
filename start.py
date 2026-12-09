"""Single-command local startup script launching Task 1, Task 2, and Task 3 HTTP services."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from dotenv import load_dotenv
import httpx

ROOT_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True, slots=True)
class ServiceSpec:
    """Process definition for a capstone microservice."""

    key: str
    label: str
    app_target: str
    app_dir: Path
    host: str
    port: int


def _build_services(env: dict[str, str]) -> dict[str, ServiceSpec]:
    t1_host = env.get("TASK1_HOST", "127.0.0.1")
    t1_port = int(env.get("TASK1_PORT", "8001"))
    t2_host = env.get("TASK2_HOST", "127.0.0.1")
    t2_port = int(env.get("TASK2_PORT", "8002"))
    t3_host = env.get("TASK3_HOST", "127.0.0.1")
    t3_port = int(env.get("TASK3_PORT", "8003"))
    ui_host = env.get("UI_HOST", "127.0.0.1")
    ui_port = int(env.get("UI_PORT", "8000"))

    return {
        "task1": ServiceSpec(
            key="task1",
            label="Task 1 — Knowledge Brain",
            app_target="app.main:app",
            app_dir=ROOT_DIR / "task1-knowledge-brain",
            host=t1_host,
            port=t1_port,
        ),
        "task2": ServiceSpec(
            key="task2",
            label="Task 2 — Inbox Agent",
            app_target="inbox_agent.app:app",
            app_dir=ROOT_DIR / "task2-inbox-agent",
            host=t2_host,
            port=t2_port,
        ),
        "task3": ServiceSpec(
            key="task3",
            label="Task 3 — Meeting-to-Scope",
            app_target="app.api:app",
            app_dir=ROOT_DIR / "task3-meeting-to-scope",
            host=t3_host,
            port=t3_port,
        ),
        "ui": ServiceSpec(
            key="ui",
            label="BusinessLabs Web UI",
            app_target="ui.app:app",
            app_dir=ROOT_DIR,
            host=ui_host,
            port=ui_port,
        ),
    }


def _wait_for_health(specs: list[ServiceSpec], procs: dict[str, subprocess.Popen], timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    ready: set[str] = set()

    with httpx.Client(timeout=2.0) as client:
        while len(ready) < len(specs) and time.monotonic() < deadline:
            for spec in specs:
                if spec.key in ready:
                    continue
                proc = procs[spec.key]
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"{spec.label} exited prematurely with code {proc.returncode}"
                    )
                url = f"http://{spec.host}:{spec.port}/health"
                try:
                    resp = client.get(url)
                    if resp.status_code == 200:
                        ready.add(spec.key)
                except httpx.HTTPError:
                    pass
            if len(ready) < len(specs):
                time.sleep(0.25)

    missing = [s.label for s in specs if s.key not in ready]
    if missing:
        raise TimeoutError(f"Timed out waiting for health checks: {', '.join(missing)}")


def _terminate_all(procs: dict[str, subprocess.Popen]) -> None:
    for proc in procs.values():
        if proc.poll() is None:
            proc.terminate()
    deadline = time.monotonic() + 5.0
    for proc in procs.values():
        remaining = max(0.1, deadline - time.monotonic())
        if proc.poll() is None:
            try:
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                proc.kill()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Start BusinessLabs Task 1, Task 2, Task 3, and Web UI services together.",
    )
    parser.add_argument(
        "--service",
        choices=["all", "task1", "task2", "task3", "ui"],
        default="all",
        help="Start all services including the Web UI (default) or a single service.",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable uvicorn auto-reload for local development.",
    )
    parser.add_argument(
        "--startup-timeout",
        type=float,
        default=20.0,
        help="Seconds to wait for /health readiness across services.",
    )
    parser.add_argument(
        "--exit-after-health",
        action="store_true",
        help="Verify all started services respond 200 on /health and exit cleanly.",
    )
    args = parser.parse_args(argv)

    env_path = ROOT_DIR / ".env"
    if env_path.exists():
        load_dotenv(env_path)

    child_env = os.environ.copy()
    specs_map = _build_services(child_env)
    selected_keys = ["task1", "task2", "task3", "ui"] if args.service == "all" else [args.service]
    selected_specs = [specs_map[k] for k in selected_keys]

    # Ensure Task 2, Task 3, and UI target the configured HTTP service endpoints
    t1 = specs_map["task1"]
    t2 = specs_map["task2"]
    t3 = specs_map["task3"]
    child_env.setdefault("TASK1_BASE_URL", f"http://{t1.host}:{t1.port}")
    child_env.setdefault("TASK2_BASE_URL", f"http://{t2.host}:{t2.port}")
    child_env.setdefault("TASK3_BASE_URL", f"http://{t3.host}:{t3.port}")

    procs: dict[str, subprocess.Popen] = {}
    try:
        for spec in selected_specs:
            cmd = [
                sys.executable,
                "-m",
                "uvicorn",
                spec.app_target,
                "--app-dir",
                str(spec.app_dir),
                "--host",
                spec.host,
                "--port",
                str(spec.port),
            ]
            if args.reload:
                cmd.append("--reload")
            procs[spec.key] = subprocess.Popen(cmd, env=child_env, cwd=str(ROOT_DIR))

        _wait_for_health(selected_specs, procs, timeout_s=args.startup_timeout)
        for spec in selected_specs:
            suffix = "" if spec.key == "ui" else "/docs"
            print(f"[READY] {spec.label}: http://{spec.host}:{spec.port}{suffix}")

        if args.exit_after_health:
            return 0

        print("All selected services are running. Press Ctrl+C to stop.")
        while True:
            for spec in selected_specs:
                code = procs[spec.key].poll()
                if code is not None:
                    print(f"[EXIT] {spec.label} stopped with exit code {code}", file=sys.stderr)
                    return code or 1
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nStopping services...")
        return 0
    finally:
        _terminate_all(procs)


if __name__ == "__main__":
    if hasattr(signal, "SIGINT"):
        signal.signal(signal.SIGINT, signal.default_int_handler)
    raise SystemExit(main())
