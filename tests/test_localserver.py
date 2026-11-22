"""`jarvis local start|stop|status`: llama-server behind an API key from the Keychain.

No real server is started: process spawning, liveness and HTTP are all fakes. The key must
never appear in argv, printed output, the log path or the pid file.
"""

import httpx
import pytest

from jarvis.keychain import MemoryKeyStore
from jarvis.localserver import KEY_NAME, LocalServer, LocalServerError, ensure_key


class World:
    """A fake llama-server: spawned processes, a pid table and the HTTP API."""

    def __init__(self, *, ready_after=2, enforce_key=True, comm="llama-server"):
        self.ready_after, self.enforce_key, self.comm = ready_after, enforce_key, comm
        self.procs: dict[int, dict] = {}
        self.spawned: list[tuple[list[str], dict]] = []
        self.foreign = False  # something not started by Jarvis already on the port
        self.polls = 0

    def spawn(self, argv, env, log_path):
        pid = 4242 + len(self.spawned)
        self.spawned.append((argv, env))
        self.procs[pid] = {"key": env.get("LLAMA_API_KEY")}
        return pid

    def alive(self, pid):
        return pid in self.procs

    def command_of(self, pid):
        return self.comm if pid in self.procs else ""

    def terminate(self, pid):
        self.procs.pop(pid, None)

    def handler(self, request):
        if not self.procs and not self.foreign:
            raise httpx.ConnectError("refused")
        if request.url.path == "/health":
            self.polls += 1
            ok = self.foreign or self.polls >= self.ready_after
            return httpx.Response(200 if ok else 503, json={"status": "ok" if ok else "loading"})
        key = next(iter(self.procs.values()))["key"] if self.procs else None
        auth = request.headers.get("authorization")
        if self.enforce_key and auth != f"Bearer {key}":
            return httpx.Response(401, json={"error": {"message": "Invalid API Key"}})
        return httpx.Response(200, json={"data": [{"id": "qwen"}]})


@pytest.fixture
def setup(tmp_path):
    def _make(world=None, store=None, model=True):
        world = world or World()
        store = store if store is not None else MemoryKeyStore()
        gguf = tmp_path / "model.gguf"
        if model:
            gguf.write_bytes(b"GGUF")
        server = LocalServer(
            model=gguf, url="http://127.0.0.1:8080/v1", data_dir=tmp_path / "data", store=store,
            spawn=world.spawn, alive=world.alive, command_of=world.command_of,
            terminate=world.terminate, transport=httpx.MockTransport(world.handler),
            sleep=lambda s: None, timeout=5,
        )  # fmt: skip
        return server, world, store

    return _make


def test_ensure_key_generates_once_and_reuses():
    store = MemoryKeyStore()
    key, created = ensure_key(store)
    assert created and len(key) >= 32 and store.get(KEY_NAME) == key
    assert ensure_key(store) == (key, False)


def test_start_passes_the_key_by_environment_never_argv(setup, tmp_path):
    server, world, store = setup()
    msg = server.start()
    key = store.get(KEY_NAME)
    [(argv, env)] = world.spawned
    assert env["LLAMA_API_KEY"] == key
    assert key not in " ".join(argv) and key not in msg
    assert argv[0].endswith("llama-server") and "--api-key" not in argv
    assert argv[argv.index("--host") + 1] == "127.0.0.1" and "8080" in argv
    assert str(tmp_path / "model.gguf") in argv
    pid_file = tmp_path / "data" / "llama-server.pid"
    assert pid_file.read_text().strip() == "4242" and key not in pid_file.read_text()
    assert "key required" in msg


def test_start_reuses_the_saved_key(setup):
    store = MemoryKeyStore({KEY_NAME: "k" * 40})
    server, world, _ = setup(store=store)
    server.start()
    assert world.spawned[0][1]["LLAMA_API_KEY"] == "k" * 40


def test_start_refuses_when_the_server_would_not_enforce_the_key(setup):
    server, world, _ = setup(world=World(enforce_key=False))
    with pytest.raises(LocalServerError, match="without the key"):
        server.start()
    assert world.procs == {}  # stopped again


def test_start_refuses_a_missing_model(setup):
    server, world, _ = setup(model=False)
    with pytest.raises(LocalServerError, match="Model file not found"):
        server.start()
    assert world.spawned == []


def test_start_refuses_when_something_else_holds_the_port(setup):
    world = World()
    world.foreign = True
    server, _, _ = setup(world=world)
    with pytest.raises(LocalServerError, match="already serving"):
        server.start()
    assert world.spawned == []


def test_start_twice_is_a_no_op(setup):
    server, world, _ = setup()
    server.start()
    assert "already running" in server.start()
    assert len(world.spawned) == 1


def test_start_gives_up_and_cleans_up_if_never_ready(setup):
    server, world, _ = setup(world=World(ready_after=10**9))
    with pytest.raises(LocalServerError, match="didn't become ready"):
        server.start()
    assert world.procs == {}
    assert not (server.pid_file).exists()


def test_stop_and_status(setup):
    server, world, _ = setup()
    assert server.status()["running"] is False
    server.start()
    st = server.status()
    assert st["running"] and st["pid"] == 4242 and st["key_required"] is True
    assert "Stopped" in server.stop()
    assert world.procs == {} and not server.pid_file.exists()
    assert "not running" in server.stop()


def test_stop_never_kills_a_pid_that_isnt_llama_server(setup):
    server, world, _ = setup()
    server.start()
    world.comm = "Safari"  # the pid was reused by another program
    assert "not llama-server" in server.stop()
    assert 4242 in world.procs and not server.pid_file.exists()


def test_stale_pid_file_is_cleared(setup):
    server, _, _ = setup()
    server.pid_file.parent.mkdir(parents=True, exist_ok=True)
    server.pid_file.write_text("999\n")
    assert server.status()["running"] is False
    assert "not running" in server.stop() and not server.pid_file.exists()


def test_only_loopback_urls(tmp_path):
    with pytest.raises(LocalServerError, match="this machine"):
        LocalServer(model=tmp_path / "m.gguf", url="http://192.168.1.2:8080/v1",
                    data_dir=tmp_path, store=MemoryKeyStore())  # fmt: skip


# ---- CLI --------------------------------------------------------------------------------------


def test_cli_local_status_when_nothing_runs(tmp_path, monkeypatch, capsys):
    from jarvis import cli

    monkeypatch.setenv("JARVIS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("JARVIS_LOCAL_URL", "http://127.0.0.1:59999/v1")  # nothing listens here
    assert cli.main(["local", "status"]) == 0
    assert "not running" in capsys.readouterr().out


def test_cli_local_start_without_a_model_explains(tmp_path, monkeypatch, capsys):
    from jarvis import cli

    monkeypatch.setenv("JARVIS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("JARVIS_LOCAL_URL", "http://127.0.0.1:59999/v1")
    assert cli.main(["local", "start"]) == 1
    out = capsys.readouterr().out
    assert "Model file not found" in out and "JARVIS_LOCAL_GGUF" in out


def test_key_status_lists_both_keys(monkeypatch, tmp_path, capsys):
    from jarvis import cli, keychain

    monkeypatch.setenv("JARVIS_DATA_DIR", str(tmp_path / "data"))
    keychain.default_store().set(KEY_NAME, "z" * 40)
    assert cli.main(["key", "status"]) == 0
    out = capsys.readouterr().out
    assert "GEMINI_API_KEY: not set" in out and f"{KEY_NAME}: set (Keychain)" in out
    assert "z" * 40 not in out


def test_local_key_in_dotenv_is_ignored(tmp_path, monkeypatch):
    from jarvis.config import load_env_file

    env = tmp_path / ".env"
    env.write_text(f"{KEY_NAME}=" + "y" * 40 + "\nJARVIS_LOCAL_MODEL=x\n")
    monkeypatch.delenv(KEY_NAME, raising=False)
    monkeypatch.delenv("JARVIS_LOCAL_MODEL", raising=False)
    ignored = load_env_file(env)
    assert KEY_NAME in ignored
    import os

    assert KEY_NAME not in os.environ and os.environ["JARVIS_LOCAL_MODEL"] == "x"
