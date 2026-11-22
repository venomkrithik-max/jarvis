"""API keys in the macOS Keychain, never in a plain-text file.

- Store: a generic password in the login keychain, service "jarvis", account = the variable name
  (e.g. GEMINI_API_KEY). Managed with `jarvis key set|status|clear`.
- Through /usr/bin/security only (no new dependency). Saving sends the whole command, secret
  included, on stdin to `security -i`, so the key never appears in a process's arguments (`ps`).
  `security -i` exits 0 even when its command fails, so every save is read back and compared.
- Values are restricted to a safe character set: that rules out quoting problems on stdin, and
  real API keys fit it. Error messages never contain the value.
- Lookup order (resolve_secret): a variable exported in the shell (handy for one-off live tests),
  then the Keychain. A key in .env is never read (see config.load_env_file).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from collections.abc import Callable, Mapping
from typing import Protocol

SERVICE = "jarvis"
SECRET_NAMES = ("GEMINI_API_KEY", "JARVIS_LOCAL_API_KEY")
SECURITY = "/usr/bin/security"
NOT_FOUND = 44  # security(1) exit status for "item not found"

_SAFE_VALUE = re.compile(r"[A-Za-z0-9._~+/=:-]{16,512}")
_SAFE_NAME = re.compile(r"[A-Za-z0-9._-]{1,64}")


class KeychainError(RuntimeError):
    """The Keychain couldn't be read or written. Never carries the secret."""


class KeyStore(Protocol):
    def get(self, name: str) -> str | None: ...
    def set(self, name: str, value: str) -> None: ...
    def delete(self, name: str) -> bool: ...


def validate_secret(value: str) -> str:
    """Trimmed value, or ValueError (which never repeats the value)."""
    value = (value or "").strip()
    if not value:
        raise ValueError("No key given.")
    if not _SAFE_VALUE.fullmatch(value):
        raise ValueError(
            "That doesn't look like an API key "
            "(16-512 characters: letters, digits and . _ ~ + / = : -)."
        )
    return value


def _check_name(name: str) -> str:
    if not _SAFE_NAME.fullmatch(name or ""):
        raise ValueError(f"Invalid key name {name!r}.")
    return name


class MemoryKeyStore:
    """In-memory store for tests."""

    def __init__(self, items: Mapping[str, str] | None = None) -> None:
        self._items = dict(items or {})

    def get(self, name: str) -> str | None:
        return self._items.get(name)

    def set(self, name: str, value: str) -> None:
        self._items[name] = validate_secret(value)

    def delete(self, name: str) -> bool:
        return self._items.pop(name, None) is not None


class MacKeychain:
    def __init__(
        self,
        service: str = SERVICE,
        *,
        keychain: str | None = None,
        security: str = SECURITY,
        run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    ) -> None:
        if keychain is not None and '"' in keychain:
            raise ValueError("Keychain path can't contain quotes.")
        self.service = _check_name(service)
        self.keychain = keychain
        self.security = security
        self._run = run

    def _call(self, argv: list[str], stdin: str | None = None) -> subprocess.CompletedProcess:
        try:
            return self._run(argv, input=stdin, capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.SubprocessError) as exc:
            raise KeychainError(f"Couldn't run {self.security} ({type(exc).__name__}).") from None

    def _kc(self) -> list[str]:
        return [self.keychain] if self.keychain else []

    def get(self, name: str) -> str | None:
        argv = [self.security, "find-generic-password", "-s", self.service, "-a", _check_name(name),
                "-w", *self._kc()]  # fmt: skip
        r = self._call(argv)
        if r.returncode == 0:
            return r.stdout.rstrip("\n") or None
        if r.returncode == NOT_FOUND:
            return None
        detail = (r.stderr or "").strip().splitlines()[-1:] or [f"exit {r.returncode}"]
        raise KeychainError(f"Keychain read failed: {detail[0]}")

    def set(self, name: str, value: str) -> None:
        value = validate_secret(value)
        kc = f' "{self.keychain}"' if self.keychain else ""
        command = (f'add-generic-password -U -s {self.service} -a {_check_name(name)} '
                   f'-l "Jarvis {name}" -w "{value}"{kc}\n')  # fmt: skip
        self._call([self.security, "-i"], stdin=command)  # output may echo the command: dropped
        try:
            stored = self.get(name)
        except KeychainError:
            stored = None
        if stored != value:
            raise KeychainError("Couldn't save the key to the Keychain (is it locked?).")

    def delete(self, name: str) -> bool:
        argv = [self.security, "delete-generic-password", "-s", self.service, "-a",
                _check_name(name), *self._kc()]  # fmt: skip
        r = self._call(argv)
        if r.returncode == 0:
            return True
        if r.returncode == NOT_FOUND:
            return False
        raise KeychainError(f"Keychain delete failed (exit {r.returncode}).")


class UnsupportedKeyStore:
    """Anything but macOS: nothing stored; export the variable in your shell instead."""

    def get(self, name: str) -> str | None:
        return None

    def set(self, name: str, value: str) -> None:
        raise KeychainError("Saving keys needs the macOS Keychain. Export the variable instead.")

    def delete(self, name: str) -> bool:
        return False


def _platform_store() -> KeyStore:
    return MacKeychain() if sys.platform == "darwin" else UnsupportedKeyStore()


def default_store() -> KeyStore:
    """The store Jarvis uses. Tests replace this (tests/conftest.py)."""
    return _platform_store()


def resolve_secret(
    name: str, *, store: KeyStore | None = None, environ: Mapping[str, str] | None = None
) -> tuple[str, str] | tuple[None, None]:
    """(value, source) with source "environment" or "Keychain"; (None, None) when not set."""
    env = os.environ if environ is None else environ
    value = (env.get(name) or "").strip()
    if value:
        return value, "environment"
    try:
        value = ((store or default_store()).get(name) or "").strip()
    except KeychainError:
        return None, None
    return (value, "Keychain") if value else (None, None)
