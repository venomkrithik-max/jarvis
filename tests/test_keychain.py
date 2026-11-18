"""API keys in the macOS Keychain (step 1): never on a command line, never in .env."""

from __future__ import annotations

import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from jarvis import keychain
from jarvis.keychain import (
    KeychainError,
    MacKeychain,
    MemoryKeyStore,
    resolve_secret,
    validate_secret,
)

SECRET = "AIzaFAKE-key_0123456789abcdefghijkl"


# ---- validation -----------------------------------------------------------------------------


def test_validate_strips_whitespace_and_newline():
    assert validate_secret(f"  {SECRET}\n") == SECRET


@pytest.mark.parametrize("bad", ["", "   ", "short", 'has"quote' * 3, "has space in it 123456",
                                 "back\\slash-0123456789", "new\nline-0123456789abc"])  # fmt: skip
def test_validate_rejects_empty_short_and_unsafe(bad):
    with pytest.raises(ValueError):
        validate_secret(bad)


def test_validation_error_never_echoes_the_value():
    with pytest.raises(ValueError) as exc:
        validate_secret("bad value with spaces 0123456789")
    assert "0123456789" not in str(exc.value)


# ---- MacKeychain with a fake `security` -----------------------------------------------------


class FakeSecurity:
    """Records every call; behaves like /usr/bin/security for one item."""

    def __init__(self):
        self.calls: list[dict] = []
        self.items: dict[tuple[str, str], str] = {}

    def __call__(self, argv, *, input=None, capture_output=True, text=True, timeout=None,
                 check=False):  # fmt: skip
        self.calls.append({"argv": list(argv), "input": input})
        if argv[1:2] == ["-i"]:  # interactive: one add-generic-password command on stdin
            parts = input.strip().split(" ")
            svc, acct = parts[parts.index("-s") + 1], parts[parts.index("-a") + 1]
            value = input.split('-w "', 1)[1].split('"', 1)[0]
            self.items[(svc, acct)] = value
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        svc, acct = argv[argv.index("-s") + 1], argv[argv.index("-a") + 1]
        if argv[1] == "find-generic-password":
            if (svc, acct) in self.items:
                out = self.items[(svc, acct)] + "\n"
                return SimpleNamespace(returncode=0, stdout=out, stderr="")
            return SimpleNamespace(returncode=44, stdout="", stderr="could not be found")
        if argv[1] == "delete-generic-password":
            found = self.items.pop((svc, acct), None) is not None
            return SimpleNamespace(returncode=0 if found else 44, stdout="", stderr="")
        raise AssertionError(argv)


def test_set_passes_secret_on_stdin_never_in_argv():
    fake = FakeSecurity()
    MacKeychain(run=fake).set("GEMINI_API_KEY", SECRET)
    assert any(c["input"] and SECRET in c["input"] for c in fake.calls)
    for c in fake.calls:
        assert all(SECRET not in a for a in c["argv"]), c["argv"]


def test_set_get_delete_round_trip_with_fake():
    fake = FakeSecurity()
    kc = MacKeychain(run=fake)
    assert kc.get("GEMINI_API_KEY") is None
    kc.set("GEMINI_API_KEY", SECRET)
    assert kc.get("GEMINI_API_KEY") == SECRET
    assert kc.delete("GEMINI_API_KEY") is True
    assert kc.delete("GEMINI_API_KEY") is False
    assert kc.get("GEMINI_API_KEY") is None


def test_set_uses_jarvis_service_and_update_flag():
    fake = FakeSecurity()
    MacKeychain(run=fake).set("GEMINI_API_KEY", SECRET)
    cmd = next(c["input"] for c in fake.calls if c["input"])
    assert "add-generic-password" in cmd and " -U " in cmd and "-s jarvis " in cmd


def test_set_that_does_not_stick_is_an_error_without_the_secret():
    fake = FakeSecurity()

    def broken(argv, **kw):
        if argv[1:2] == ["-i"]:  # `security -i` exits 0 even when the command fails
            fake.calls.append({"argv": argv, "input": kw.get("input")})
            return SimpleNamespace(returncode=0, stdout="", stderr=f"failed: {SECRET}")
        return fake(argv, **kw)

    with pytest.raises(KeychainError) as exc:
        MacKeychain(run=broken).set("GEMINI_API_KEY", SECRET)
    assert SECRET not in str(exc.value)


def test_get_reports_other_failures():
    def locked(argv, **kw):
        return SimpleNamespace(returncode=36, stdout="", stderr="User interaction is not allowed.")

    with pytest.raises(KeychainError, match="interaction"):
        MacKeychain(run=locked).get("GEMINI_API_KEY")


def test_missing_security_binary_is_a_keychain_error():
    def missing(argv, **kw):
        raise FileNotFoundError(argv[0])

    with pytest.raises(KeychainError):
        MacKeychain(run=missing).get("GEMINI_API_KEY")


@pytest.mark.parametrize("name", ["", "bad name", 'q"uote', "a;b"])
def test_item_names_are_restricted(name):
    with pytest.raises(ValueError):
        MacKeychain(run=FakeSecurity()).get(name)


# ---- resolving a key ------------------------------------------------------------------------


def test_environment_wins_over_keychain():
    store = MemoryKeyStore({"GEMINI_API_KEY": "from-keychain-0123456789"})
    value, source = resolve_secret("GEMINI_API_KEY", store=store,
                                   environ={"GEMINI_API_KEY": "from-env-0123456789"})  # fmt: skip
    assert (value, source) == ("from-env-0123456789", "environment")


def test_keychain_is_used_when_env_is_unset_or_blank():
    store = MemoryKeyStore({"GEMINI_API_KEY": "from-keychain-0123456789"})
    for env in ({}, {"GEMINI_API_KEY": "  "}):
        assert resolve_secret("GEMINI_API_KEY", store=store, environ=env) == (
            "from-keychain-0123456789",
            "Keychain",
        )


def test_nothing_found():
    assert resolve_secret("GEMINI_API_KEY", store=MemoryKeyStore(), environ={}) == (None, None)


def test_a_broken_keychain_reads_as_not_set():
    class Broken(MemoryKeyStore):
        def get(self, name):
            raise KeychainError("locked")

    assert resolve_secret("GEMINI_API_KEY", store=Broken(), environ={}) == (None, None)


def test_tests_never_touch_the_real_keychain():
    assert isinstance(keychain.default_store(), MemoryKeyStore)


def test_default_store_off_macos_refuses_to_save(monkeypatch):
    monkeypatch.setattr(keychain.sys, "platform", "linux")
    store = keychain._platform_store()
    assert store.get("GEMINI_API_KEY") is None
    with pytest.raises(KeychainError, match="macOS"):
        store.set("GEMINI_API_KEY", SECRET)


# ---- the real `security` tool, on a throwaway keychain (never the login keychain) ------------


@pytest.mark.skipif(sys.platform != "darwin" or not shutil.which("security"),
                    reason="needs macOS security(1)")  # fmt: skip
def test_real_security_round_trip_on_temp_keychain(tmp_path):
    path = str(tmp_path / "jarvis-test.keychain-db")
    subprocess.run(["security", "create-keychain", "-p", "pw", path], check=True)
    try:
        subprocess.run(["security", "unlock-keychain", "-p", "pw", path], check=True)
        kc = MacKeychain(service="jarvis-test", keychain=path)
        assert kc.get("GEMINI_API_KEY") is None
        kc.set("GEMINI_API_KEY", SECRET)
        assert kc.get("GEMINI_API_KEY") == SECRET
        kc.set("GEMINI_API_KEY", SECRET + "x")  # update in place
        assert kc.get("GEMINI_API_KEY") == SECRET + "x"
        assert kc.delete("GEMINI_API_KEY") is True
        assert kc.get("GEMINI_API_KEY") is None
    finally:
        subprocess.run(["security", "delete-keychain", path], check=False)
