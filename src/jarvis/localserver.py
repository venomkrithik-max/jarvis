"""Start and stop llama.cpp's llama-server behind an API key kept in the macOS Keychain.

    jarvis local start [--cpu]   # loopback only; key from the Keychain (made on first start)
    jarvis local status
    jarvis local stop

- **The key never shows.** It's generated with `secrets`, saved as JARVIS_LOCAL_API_KEY in the
  Keychain, and handed to llama-server through its LLAMA_API_KEY environment variable, never
  on the command line (so not in `ps` output), never printed, never in .env, the pid file or
  the log. LocalProvider reads the same Keychain item and sends it as a Bearer header.
- **Checked after start:** a request without the key must be refused (401). If the server
  answers it anyway, Jarvis stops the server and says so.
- **This machine only:** `--host 127.0.0.1`, and the URL must be loopback.
- Stop only kills the pid Jarvis started, and only if that pid is still llama-server.
"""

from __future__ import annotations

import os
import secrets
import shutil
import signal
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlparse

import httpx

from jarvis.keychain import KeyStore
from jarvis.llm.local import _LOOPBACK, KEY_NAME

__all__ = ["KEY_NAME", "LocalServer", "LocalServerError", "ensure_key"]

DEFAULT_GGUF = "models/llm/Qwen3.5-4B-Q4_K_M.gguf"  # under JARVIS_DATA_DIR


class LocalServerError(RuntimeError):
    """A start/stop problem, in plain words. Never carries the key."""


def ensure_key(store: KeyStore) -> tuple[str, bool]:
    """(key, created): the saved local key, or a new random one saved to the store."""
    key = (store.get(KEY_NAME) or "").strip()
    if key:
        return key, False
    store.set(KEY_NAME, secrets.token_urlsafe(32))
    key = (store.get(KEY_NAME) or "").strip()
    if not key:
        raise LocalServerError("Couldn't save the local API key in the Keychain.")
    return key, True


def _spawn(argv: list[str], env: dict[str, str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("ab") as log:
        proc = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)  # fmt: skip
    return proc.pid


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _command_of(pid: int) -> str:
    out = subprocess.run(["/bin/ps", "-p", str(pid), "-o", "comm="], capture_output=True,
                         text=True, check=False)  # fmt: skip
    return out.stdout.strip()


def _terminate(pid: int) -> None:
    try:
        os.kill(pid, signal.SIGTERM)
        for _ in range(100):
            if not _alive(pid):
                return
            time.sleep(0.1)
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        return


class LocalServer:
    def __init__(
        self,
        *,
        model: Path,
        url: str,
        data_dir: Path,
        store: KeyStore,
        binary: str = "llama-server",
        ctx: int = 8192,
        cpu_only: bool = False,
        spawn: Callable[[list[str], dict[str, str], Path], int] = _spawn,
        alive: Callable[[int], bool] = _alive,
        command_of: Callable[[int], str] = _command_of,
        terminate: Callable[[int], None] = _terminate,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        timeout: float = 120.0,
    ) -> None:
        parsed = urlparse(url.strip())
        if parsed.hostname not in _LOOPBACK:
            raise LocalServerError(f"JARVIS_LOCAL_URL must be on this machine, got {url!r}.")
        self.host = "127.0.0.1" if parsed.hostname == "localhost" else parsed.hostname
        self.port = parsed.port or 8080
        self.base = f"http://{'[::1]' if self.host == '::1' else self.host}:{self.port}"
        self.model, self.store, self.binary = Path(model), store, binary
        self.ctx, self.cpu_only = ctx, cpu_only
        self.pid_file = Path(data_dir) / "llama-server.pid"
        self.log_file = Path(data_dir) / "llama-server.log"
        self._spawn, self._alive, self._command_of = spawn, alive, command_of
        self._terminate, self._sleep, self.timeout = terminate, sleep, timeout
        self._http = httpx.Client(timeout=5.0, transport=transport, trust_env=False)

    # ---- helpers ------------------------------------------------------------------------------

    def _pid(self) -> int | None:
        """The pid Jarvis started, if it's still a running llama-server; clears a stale file."""
        try:
            pid = int(self.pid_file.read_text().strip())
        except (FileNotFoundError, ValueError):
            return None
        if self._alive(pid) and "llama-server" in self._command_of(pid):
            return pid
        return None

    def _get(self, path: str, key: str | None = None) -> int | None:
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        try:
            return self._http.get(self.base + path, headers=headers).status_code
        except httpx.TransportError:
            return None

    def argv(self) -> list[str]:
        binary = shutil.which(self.binary) or self.binary
        args = [binary, "-m", str(self.model), "--host", self.host, "--port", str(self.port),
                "-c", str(self.ctx), "--jinja"]  # fmt: skip
        return args + (["-ngl", "0"] if self.cpu_only else [])

    # ---- commands -----------------------------------------------------------------------------

    def status(self) -> dict:
        pid = self._pid()
        if pid is None:
            return {"running": False, "url": self.base, "foreign": self._get("/health") == 200}
        return {"running": True, "pid": pid, "url": self.base,
                "key_required": self._get("/v1/models") == 401}  # fmt: skip

    def start(self) -> str:
        if (pid := self._pid()) is not None:
            return f"llama-server is already running (pid {pid}) at {self.base}."
        if not self.model.is_file():
            raise LocalServerError(
                f"Model file not found: {self.model}. Download a GGUF model there, or point "
                "JARVIS_LOCAL_GGUF at one."
            )
        if self._get("/health") is not None:
            raise LocalServerError(
                f"Something is already serving on {self.base} that Jarvis didn't start. Stop it "
                "first (it may be a llama-server running without an API key)."
            )
        key, created = ensure_key(self.store)
        env = {**os.environ, "LLAMA_API_KEY": key}
        pid = self._spawn(self.argv(), env, self.log_file)
        self.pid_file.parent.mkdir(parents=True, exist_ok=True)
        self.pid_file.write_text(f"{pid}\n")
        deadline = self.timeout
        while self._get("/health") != 200:
            if deadline <= 0 or not self._alive(pid):
                self._stop_pid(pid)
                raise LocalServerError(
                    f"llama-server didn't become ready within {int(self.timeout)} s. See "
                    f"{self.log_file}."
                )
            self._sleep(0.5)
            deadline -= 0.5
        if self._get("/v1/models") != 401 or self._get("/v1/models", key) != 200:
            self._stop_pid(pid)
            raise LocalServerError(
                "llama-server answered without the key (or refused the right one), so Jarvis "
                "stopped it again. Check that this llama-server supports LLAMA_API_KEY."
            )
        made = " A new API key was saved in the Keychain." if created else ""
        where = "CPU only" if self.cpu_only else "GPU (Metal)"
        return (f"llama-server started (pid {pid}) at {self.base}, {where}, key required "
                f"(from the Keychain).{made} Log: {self.log_file}")  # fmt: skip

    def _stop_pid(self, pid: int) -> None:
        self._terminate(pid)
        self.pid_file.unlink(missing_ok=True)

    def stop(self) -> str:
        try:
            pid = int(self.pid_file.read_text().strip())
        except (FileNotFoundError, ValueError):
            self.pid_file.unlink(missing_ok=True)
            return "llama-server is not running (no server started by Jarvis)."
        if not self._alive(pid):
            self.pid_file.unlink(missing_ok=True)
            return "llama-server is not running (cleared a stale pid file)."
        if "llama-server" not in self._command_of(pid):
            self.pid_file.unlink(missing_ok=True)
            return (
                f"pid {pid} is not llama-server any more; left it alone and cleared the pid file."
            )
        self._stop_pid(pid)
        return f"Stopped llama-server (pid {pid})."
