"""Start the LongMem demo components or run a local preflight without opening services."""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "frontend-web"
VITE = WEB_DIR / "node_modules" / "vite" / "bin" / "vite.js"
HOST = "127.0.0.1"
PORT_SCAN_LIMIT = 100
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Service:
    """Describe a local process and its readiness probe."""

    label: str
    address: str
    health_url: str
    command: list[str]
    cwd: Path
    env: dict[str, str] | None = None
    api_health: bool = False


class LaunchError(RuntimeError):
    """An expected startup problem whose message is safe to show."""


def port_number(raw: str) -> int:
    """Parse a valid TCP listener port."""
    value = int(raw)
    if not 1 <= value <= 65535:
        raise argparse.ArgumentTypeError("端口必须在 1 到 65535 之间")
    return value


def positive_seconds(raw: str) -> float:
    """Parse a finite, positive readiness timeout."""
    value = float(raw)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("超时必须是大于零的有限秒数")
    return value


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse launcher mode, preferred ports, and readiness settings."""
    parser = argparse.ArgumentParser(description="LongMem 本地演示启动器")
    parser.add_argument("--mode", choices=("web", "api", "streamlit"), default="web",
                        help="web 同时启动 API 和 Vite，api 只启动 API，streamlit 启动备用界面")
    parser.add_argument("--api-port", type=port_number, default=8000, help="API 首选端口")
    parser.add_argument("--web-port", type=port_number, default=5173, help="Vite 首选端口")
    parser.add_argument("--streamlit-port", type=port_number, default=8501, help="Streamlit 首选端口")
    parser.add_argument("--timeout", type=positive_seconds, default=180, help="每个服务的健康检查超时秒数")
    parser.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    parser.add_argument("--check-only", action="store_true", help="输出体检报告，不启动服务，退出码为 0")
    return parser.parse_args(argv)


def find_available_port(preferred: int, occupied: set[int]) -> int:
    """Find the first bindable loopback port at or above the requested port."""
    for port in range(preferred, min(preferred + PORT_SCAN_LIMIT, 65536)):
        if port in occupied:
            continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            if os.name == "nt":
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            try:
                probe.bind((HOST, port))
            except OSError:
                continue
            return port
    raise LaunchError(f"从端口 {preferred} 开始的探测范围内没有可用端口")


def check_configuration() -> tuple[bool, set[str]]:
    """Read and validate local settings without loading services or printing config values."""
    try:
        import yaml
        from dotenv import dotenv_values

        llm = yaml.safe_load((ROOT / "config" / "llm.yaml").read_text(encoding="utf-8"))
        memory = yaml.safe_load((ROOT / "config" / "memory.yaml").read_text(encoding="utf-8"))
        providers = llm["providers"]
        active = providers[llm["active"]]
        address = urlsplit(active["base_url"])
        if (address.scheme not in {"http", "https"} or not address.hostname or address.username is not None
                or address.password is not None or address.query or address.fragment):
            raise ValueError("invalid provider address")
        if not isinstance(active["model"], str) or not active["model"].strip():
            raise ValueError("missing provider model")
        if active.get("protocol", "openai_compatible") not in {"anthropic", "openai_compatible"}:
            raise ValueError("invalid provider protocol")
        names = {provider.get("api_key_env", "") for provider in providers.values()}
        if any(not isinstance(name, str) or (name and not re.fullmatch(r"[A-Za-z_]\w*", name)) for name in names):
            raise ValueError("invalid credential environment variable name")
        if not isinstance(memory["retrieval"]["weights"], dict) or not isinstance(memory["forgetting"], dict):
            raise ValueError("invalid memory configuration")
        key_env = active.get("api_key_env", "")
        values = dotenv_values(ROOT / ".env") if key_env and key_env not in os.environ else {}
    except ImportError:
        LOGGER.warning("配置检查缺少 PyYAML 或 python-dotenv")
        return False, set()
    except (KeyError, AttributeError, TypeError, OSError, ValueError, yaml.YAMLError):
        LOGGER.warning("配置检查失败，请检查 config/llm.yaml、config/memory.yaml 和 .env")
        return False, set()

    LOGGER.info("LLM 与记忆配置可读")
    if not key_env:
        LOGGER.info("当前 LLM 供应商无需 API 密钥")
        return True, names - {""}
    credential = (os.environ.get(key_env, values.get(key_env) or "")).strip()
    if not credential or credential.casefold().startswith(("your_", "replace_", "placeholder")):
        LOGGER.warning("当前 LLM 供应商缺少 API 密钥，请检查环境变量或项目 .env")
        return False, names - {""}
    LOGGER.info("已配置当前 LLM 供应商的 API 密钥")
    return True, names - {""}


def preflight(options: argparse.Namespace) -> tuple[bool, list[Service]]:
    """Print the prerequisites and compute the service commands for this invocation."""
    LOGGER.info("LongMem 本地体检 (%s)", options.mode)
    LOGGER.info("Python %s", sys.version.split()[0])
    python_ok = sys.version_info >= (3, 12)
    required = {"chromadb", "dotenv", "httpx", "networkx", "numpy", "sentence_transformers", "yaml"}
    required.update({"streamlit"} if options.mode == "streamlit" else {"fastapi", "uvicorn"})
    missing = sorted(module for module in required if importlib.util.find_spec(module) is None)
    if not python_ok:
        LOGGER.warning("项目要求 Python 3.12 或以上版本")
    if missing:
        LOGGER.warning("缺少 Python 依赖 %s", ", ".join(missing))
    else:
        LOGGER.info("Python 依赖已找到")

    configuration_ok, credential_names = check_configuration()
    ready = python_ok and not missing and configuration_ok
    services: list[Service] = []
    ports: set[int] = set()

    def address(label: str, preferred: int) -> tuple[int, str]:
        """Reserve a distinct port in this launch plan and show the selected address."""
        port = find_available_port(preferred, ports)
        ports.add(port)
        url = f"http://{HOST}:{port}"
        suffix = f"（首选 {preferred} 不可用）" if port != preferred else ""
        LOGGER.info("%s %s%s", label, url, suffix)
        return port, url

    try:
        if options.mode == "streamlit":
            port, url = address("Streamlit", options.streamlit_port)
            services.append(Service("Streamlit", url, f"{url}/_stcore/health", [
                sys.executable, "-B", "-m", "streamlit", "run", "frontend/app.py",
                "--server.headless", "true", "--server.address", HOST, "--server.port", str(port),
            ], ROOT))
        else:
            port, api_url = address("API", options.api_port)
            services.append(Service("API", f"{api_url}/docs", f"{api_url}/api/health", [
                sys.executable, "-B", "-m", "uvicorn", "src.api.app:app", "--host", HOST, "--port", str(port),
            ], ROOT, api_health=True))
            if options.mode == "web":
                port, url = address("Web", options.web_port)
                node = shutil.which("node")
                if node is None or not VITE.is_file():
                    LOGGER.warning("缺少 Node.js 或 Vite，请检查 frontend-web 依赖")
                    ready = False
                else:
                    LOGGER.info("Node.js 与 Vite 已找到")
                    env = {name: value for name, value in os.environ.items() if name not in credential_names}
                    env["VITE_PROXY_TARGET"] = api_url
                    services.append(Service("Web", url, f"{url}/api/health", [
                        node, str(VITE), "--host", HOST, "--port", str(port), "--strictPort",
                    ], WEB_DIR, env=env, api_health=True))
    except LaunchError as error:
        LOGGER.warning("%s", error)
        ready = False
    LOGGER.info("体检结果 %s", "可启动" if ready else "存在待处理项")
    return ready, services


def wait_until_healthy(
    service: Service, children: list[subprocess.Popen], stopping: Callable[[], bool], timeout: float,
) -> None:
    """Wait for the local endpoint while checking for shutdown and child failures."""
    opener = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + timeout
    while not stopping() and time.monotonic() < deadline:
        for child in children:
            if child.poll() is not None:
                raise LaunchError(f"{service.label} 尚未就绪，服务进程已退出（退出码 {child.returncode}）")
        try:
            remaining = max(0.05, deadline - time.monotonic())
            with opener.open(service.health_url, timeout=min(1.0, remaining)) as response:
                if response.status == 200:
                    if not service.api_health or json.load(response).get("status") == "ok":
                        return
        except (OSError, HTTPException, ValueError, AttributeError):
            # A child can accept TCP before the application and proxy are ready.
            pass
        time.sleep(min(0.25, max(0, deadline - time.monotonic())))
    if not stopping():
        raise LaunchError(f"{service.label} 健康检查超时（{timeout:g} 秒）")


def stop_children(children: list[subprocess.Popen]) -> None:
    """Signal process groups, then force-stop surviving child trees and reap direct children."""
    windows = os.name == "nt"
    for child in reversed(children):
        try:
            if windows:
                if child.poll() is None:
                    child.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                os.killpg(child.pid, signal.SIGTERM)
        except OSError:
            # Windows may have no attached console and exited groups can disappear at any time.
            LOGGER.debug("无法发送退出信号给进程 %s", child.pid)

    deadline = time.monotonic() + 5
    for child in reversed(children):
        try:
            child.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            LOGGER.warning("进程 %s 未及时退出，正在清理子进程", child.pid)

    for child in reversed(children):
        try:
            if windows:
                if child.poll() is None:
                    subprocess.run(["taskkill.exe", "/PID", str(child.pid), "/T", "/F"],
                                   check=False, capture_output=True, timeout=5)
            else:
                os.killpg(child.pid, signal.SIGKILL)
        except (OSError, subprocess.TimeoutExpired):
            LOGGER.debug("进程组 %s 已不可用或清理命令未能完成", child.pid)
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)


def launch(services: list[Service], options: argparse.Namespace) -> int:
    """Start the selected services, open the UI when ready, and always clean up."""
    received = 0

    def request_stop(signum: int, frame: object) -> None:
        """Record the signal so cleanup runs outside the handler."""
        nonlocal received
        received = signum

    def stopping() -> bool:
        """Check whether a shutdown signal arrived."""
        return received != 0

    signals = [signal.SIGINT, signal.SIGTERM]
    if os.name == "nt":
        signals.append(signal.SIGBREAK)
    previous = {kind: signal.signal(kind, request_stop) for kind in signals}
    children: list[subprocess.Popen] = []
    try:
        for service in services:
            if stopping():
                break
            try:
                child = subprocess.Popen(
                    service.command, cwd=service.cwd, env=service.env,
                    creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
                    start_new_session=os.name != "nt",
                )
            except OSError as error:
                raise LaunchError(f"{service.label} 无法启动（{type(error).__name__}）") from None
            children.append(child)
            wait_until_healthy(service, children, stopping, options.timeout)
            if not stopping():
                LOGGER.info("%s 已就绪 %s", service.label, service.address)

        if not stopping() and not options.no_browser:
            try:
                if not webbrowser.open(services[-1].address):
                    LOGGER.warning("浏览器未自动打开，请使用上方地址")
            except webbrowser.Error:
                LOGGER.warning("浏览器未自动打开，请使用上方地址")
        while not stopping():
            time.sleep(0.25)
            for service, child in zip(services, children):
                if child.poll() is not None:
                    raise LaunchError(f"{service.label} 进程已退出（退出码 {child.returncode}）")
    except LaunchError as error:
        LOGGER.error("%s", error)
        return 1
    finally:
        try:
            stop_children(children)
        finally:
            for kind, handler in previous.items():
                signal.signal(kind, handler)
    return 128 + received if received else 0


def main(argv: list[str] | None = None) -> int:
    """Run the preflight and start only when the requested mode is ready."""
    options = arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    ready, services = preflight(options)
    if options.check_only:
        return 0
    if not ready:
        return 1
    return launch(services, options)


if __name__ == "__main__":
    raise SystemExit(main())
