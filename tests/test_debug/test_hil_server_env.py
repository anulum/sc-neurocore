# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — HIL server launcher environment and isolation tests

"""Verify that the HIL debugger daemon launches with a minimal environment.

Tests exercise the pure environment builder directly with explicit mappings
and launch a real child executable through :class:`HILServerDaemon` without
monkeypatching.
"""

from __future__ import annotations

import json
import os
import socket
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from sc_neurocore.debug import hil_server
from tools.host_limits import time_limit


def _reserve_loopback_port(host: str = "127.0.0.1") -> int:
    """Bind an ephemeral loopback port on ``host`` and return its port number.

    Parameters
    ----------
    host : str, default="127.0.0.1"
        Loopback IPv4 bind address to probe.

    Returns
    -------
    int
        Unused TCP port on ``host``.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def test_build_hil_server_env_strips_unrelated_secrets_and_ambient_vars() -> None:
    """Ambient secrets, PATH, and HOME are omitted from the child environment."""
    source = {
        "PATH": "/usr/local/bin:/usr/bin",
        "HOME": "/home/example",
        "AWS_SECRET_ACCESS_KEY": "top-secret-aws-key",
        "GITHUB_TOKEN": "ghp_secret_token",
        "OPENAI_API_KEY": "sk-secret",
        "SSH_AUTH_SOCK": "/tmp/agent.sock",
        "SYSTEMROOT": r"C:\Windows",
    }

    env = hil_server.build_hil_server_env(
        8123,
        source_env=source,
        platform="linux",
    )

    assert env == {"HIL_PORT": "8123"}
    assert "AWS_SECRET_ACCESS_KEY" not in env
    assert "GITHUB_TOKEN" not in env
    assert "OPENAI_API_KEY" not in env
    assert "PATH" not in env
    assert "HOME" not in env
    assert "SYSTEMROOT" not in env


def test_build_hil_server_env_forwards_only_declared_hil_keys() -> None:
    """Declared HIL access variables are forwarded while unrelated keys are dropped."""
    source = {
        "HIL_HOST": "0.0.0.0",
        "HIL_TOKEN": "ambient-token",
        "HIL_ALLOWED_ORIGINS": "https://viewer.example,https://lab.example",
        "UNRELATED_SECRET": "must-not-leak",
    }

    env = hil_server.build_hil_server_env(
        9090,
        source_env=source,
        platform="linux",
    )

    assert env == {
        "HIL_PORT": "9090",
        "HIL_HOST": "0.0.0.0",
        "HIL_TOKEN": "ambient-token",
        "HIL_ALLOWED_ORIGINS": "https://viewer.example,https://lab.example",
    }


def test_build_hil_server_env_prefers_explicit_arguments_over_source_env() -> None:
    """Explicit host, token, and origins override or suppress ambient values."""
    source = {
        "HIL_HOST": "0.0.0.0",
        "HIL_TOKEN": "ambient-token",
        "HIL_ALLOWED_ORIGINS": "https://ambient.example",
        "SECRET_COOKIE": "drop-me",
    }

    overridden = hil_server.build_hil_server_env(
        8082,
        host="127.0.0.1",
        token="explicit-token",
        allowed_origins=(" https://a.example ", "", "https://b.example"),
        source_env=source,
        platform="darwin",
    )
    assert overridden == {
        "HIL_PORT": "8082",
        "HIL_HOST": "127.0.0.1",
        "HIL_TOKEN": "explicit-token",
        "HIL_ALLOWED_ORIGINS": "https://a.example,https://b.example",
    }

    string_origins = hil_server.build_hil_server_env(
        8083,
        allowed_origins="https://single.example",
        source_env={},
        platform="linux",
    )
    assert string_origins == {
        "HIL_PORT": "8083",
        "HIL_ALLOWED_ORIGINS": "https://single.example",
    }

    cleared = hil_server.build_hil_server_env(
        8084,
        host="",
        token="",
        allowed_origins="",
        source_env=source,
        platform="linux",
    )
    assert cleared == {"HIL_PORT": "8084"}


def test_build_hil_server_env_keeps_systemroot_only_on_windows() -> None:
    """Windows child processes receive SYSTEMROOT while POSIX processes omit it."""
    win_upper = hil_server.build_hil_server_env(
        8081,
        source_env={"SYSTEMROOT": r"C:\Windows", "PATH": r"C:\Windows\System32", "SECRET": "x"},
        platform="win32",
    )
    assert win_upper == {"HIL_PORT": "8081", "SYSTEMROOT": r"C:\Windows"}

    win_mixed = hil_server.build_hil_server_env(
        8081,
        source_env={"SystemRoot": r"C:\Windows", "SECRET": "x"},
        platform="win32",
    )
    assert win_mixed == {"HIL_PORT": "8081", "SYSTEMROOT": r"C:\Windows"}

    win_absent = hil_server.build_hil_server_env(
        8081,
        source_env={"SECRET": "x"},
        platform="win32",
    )
    assert win_absent == {"HIL_PORT": "8081"}


@pytest.mark.parametrize("bad_port", [0, -1, 65536, True, False])
def test_build_hil_server_env_refuses_invalid_port(bad_port: int) -> None:
    """Ports outside TCP range 1..65535 or booleans are refused explicitly."""
    with pytest.raises(ValueError, match="TCP port"):
        hil_server.build_hil_server_env(bad_port, source_env={}, platform="linux")


def test_hil_build_command_compiles_entire_go_package() -> None:
    """Go build targets the package directory so main.go and access.go compile together."""
    assert hil_server.HIL_BUILD_COMMAND == ("go", "build", "-o", "hil_debugger", ".")


def test_build_hil_build_env_keeps_the_toolchain_allowlist_and_drops_everything_else() -> None:
    """The go build environment keeps toolchain, cache and proxy settings and drops secrets."""
    source = {
        "PATH": "/usr/local/go/bin:/usr/bin",
        "HOME": "/home/example",
        "GOFLAGS": "-mod=mod",
        "GOMODCACHE": "/cache/mod",
        "GOPRIVATE": "example.invalid/*",
        "HTTPS_PROXY": "http://proxy.invalid:3128",
        "no_proxy": "localhost,127.0.0.1",
        "XDG_CACHE_HOME": "/home/example/.cache",
        "AWS_SECRET_ACCESS_KEY": "top-secret-aws-key",
        "GITHUB_TOKEN": "ghp_secret_token",
        "HIL_TOKEN": "hil-secret",
        "SSH_AUTH_SOCK": "/tmp/agent.sock",
        "Path": "/wrong/case/on/linux",
    }

    env = hil_server.build_hil_build_env(source_env=source, platform="linux")

    assert env == {
        "PATH": "/usr/local/go/bin:/usr/bin",
        "HOME": "/home/example",
        "GOFLAGS": "-mod=mod",
        "GOMODCACHE": "/cache/mod",
        "GOPRIVATE": "example.invalid/*",
        "HTTPS_PROXY": "http://proxy.invalid:3128",
        "no_proxy": "localhost,127.0.0.1",
        "XDG_CACHE_HOME": "/home/example/.cache",
    }


def test_build_hil_build_env_matches_names_case_insensitively_only_on_windows() -> None:
    """Windows environment names match whatever their case; other platforms match exactly."""
    source = {
        "Path": r"C:\Go\bin;C:\Windows",
        "SystemRoot": r"C:\Windows",
        "LocalAppData": r"C:\Users\example\AppData\Local",
        "GoFlags": "-mod=mod",
        "Aws_Secret_Access_Key": "top-secret",
    }

    windows = hil_server.build_hil_build_env(source_env=source, platform="win32")
    linux = hil_server.build_hil_build_env(source_env=source, platform="linux")

    assert windows == {
        "Path": r"C:\Go\bin;C:\Windows",
        "SystemRoot": r"C:\Windows",
        "LocalAppData": r"C:\Users\example\AppData\Local",
        "GoFlags": "-mod=mod",
    }
    assert linux == {}


def _write_fake_go(directory: Path, build_record: Path) -> None:
    """Create a real ``go`` executable that records its arguments, directory and environment.

    Parameters
    ----------
    directory : Path
        Directory placed first on the child's ``PATH``.
    build_record : Path
        JSON file the fake toolchain writes when invoked.
    """
    go = directory / "go"
    go.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        f"with open({str(build_record)!r}, 'w', encoding='utf-8') as fh:\n"
        "    json.dump({'argv': sys.argv[1:], 'cwd': os.getcwd(), 'env': dict(os.environ)}, fh)\n",
        encoding="utf-8",
    )
    go.chmod(go.stat().st_mode | stat.S_IXUSR)


def test_hil_daemon_build_step_receives_only_the_toolchain_allowlist(tmp_path: Path) -> None:
    """A real daemon run with build=True gives go build only the allowlisted environment."""
    port = _reserve_loopback_port()
    go_dir = tmp_path / "package"
    tool_dir = tmp_path / "tools"
    go_dir.mkdir()
    tool_dir.mkdir()
    build_record = tmp_path / "build.json"
    (go_dir / "go.mod").touch()
    _write_probe_binary(go_dir, tmp_path / "server_env.json")
    _write_fake_go(tool_dir, build_record)
    # The child imports the same sc_neurocore as this test process.
    package_root = Path(hil_server.__file__).resolve().parents[2]
    script = (
        "import sys\n"
        "from pathlib import Path\n"
        "from sc_neurocore.debug import hil_server\n"
        f"daemon = hil_server.HILServerDaemon(port={port}, _go_dir=Path({str(go_dir)!r}))\n"
        "try:\n"
        "    started = daemon.start(build=True)\n"
        "finally:\n"
        "    daemon.stop()\n"
        "sys.exit(0 if started else 3)\n"
    )
    child_env = {
        "PATH": f"{tool_dir}{os.pathsep}{Path(sys.executable).parent}",
        "PYTHONPATH": str(package_root),
        "HOME": str(tmp_path),
        "GOFLAGS": "-mod=mod",
        "HTTPS_PROXY": "http://proxy.invalid:3128",
        "no_proxy": "localhost",
        "AWS_SECRET_ACCESS_KEY": "top-secret-aws-key",
        "GITHUB_TOKEN": "ghp_secret_token",
        "HIL_TOKEN": "hil-secret",
    }

    done = subprocess.run(
        [sys.executable, "-c", script],
        env=child_env,
        capture_output=True,
        text=True,
        timeout=time_limit(60),
        check=False,
    )

    assert done.returncode == 0, done.stdout + done.stderr
    record = json.loads(build_record.read_text(encoding="utf-8"))
    assert record["argv"] == ["build", "-o", "hil_debugger", "."]
    assert Path(record["cwd"]).resolve() == go_dir.resolve()
    build_env = record["env"]
    assert build_env["GOFLAGS"] == "-mod=mod"
    assert build_env["HTTPS_PROXY"] == "http://proxy.invalid:3128"
    assert build_env["no_proxy"] == "localhost"
    assert build_env["HOME"] == str(tmp_path)
    for name in ("AWS_SECRET_ACCESS_KEY", "GITHUB_TOKEN", "HIL_TOKEN", "PYTHONPATH"):
        assert name not in build_env


def _write_probe_binary(directory: Path, env_dump: Path) -> Path:
    """Create a real executable probe server that dumps its environment and answers /health.

    Parameters
    ----------
    directory : Path
        Directory in which ``hil_debugger`` will be written.
    env_dump : Path
        JSON file path written by the child process on startup.

    Returns
    -------
    Path
        Path to the executable ``hil_debugger`` script.
    """
    binary = directory / "hil_debugger"
    binary.write_text(
        f"#!{sys.executable}\n"
        "import http.server, json, os, signal, sys\n"
        f"with open({str(env_dump)!r}, 'w', encoding='utf-8') as fh:\n"
        "    json.dump(dict(os.environ), fh)\n"
        "class Handler(http.server.BaseHTTPRequestHandler):\n"
        "    hits = 0\n"
        "    def do_GET(self):\n"
        "        type(self).hits += 1\n"
        "        self.send_response(503 if type(self).hits == 1 else 200)\n"
        "        self.end_headers()\n"
        "    def log_message(self, format, *args):\n"
        "        pass\n"
        "bind_host = os.environ.get('HIL_HOST', '127.0.0.1')\n"
        "server = http.server.HTTPServer((bind_host, int(os.environ['HIL_PORT'])), Handler)\n"
        "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
        "server.serve_forever()\n",
        encoding="utf-8",
    )
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
    return binary


def test_hil_daemon_default_launch_drops_parent_environment(tmp_path: Path) -> None:
    """Launching HILServerDaemon with defaults passes HIL_PORT without leaking parent PATH/HOME."""
    port = _reserve_loopback_port()
    env_dump = tmp_path / "default_child_env.json"
    _write_probe_binary(tmp_path, env_dump)

    daemon = hil_server.HILServerDaemon(port=port, _go_dir=tmp_path)
    try:
        started = daemon.start(build=False)
        assert started is True
    finally:
        daemon.stop()
        daemon.stop()

    child_env = json.loads(env_dump.read_text(encoding="utf-8"))
    # CPython PEP 538 may inject LC_CTYPE=C.UTF-8 when locale variables are absent.
    observed = {k: v for k, v in child_env.items() if k != "LC_CTYPE"}
    assert observed["HIL_PORT"] == str(port)
    assert set(observed) <= {"HIL_PORT", "HIL_HOST", "HIL_TOKEN", "HIL_ALLOWED_ORIGINS"}
    assert "PATH" not in child_env
    assert "HOME" not in child_env


def test_hil_daemon_real_subprocess_receives_minimal_environment(tmp_path: Path) -> None:
    """A real child process launched by HILServerDaemon receives only configured HIL options."""
    port = _reserve_loopback_port()
    env_dump = tmp_path / "child_env.json"
    _write_probe_binary(tmp_path, env_dump)

    daemon = hil_server.HILServerDaemon(
        port=port,
        host="127.0.0.1",
        token="witness-token",
        allowed_origins=("http://localhost:5173",),
        _go_dir=tmp_path,
    )
    try:
        started = daemon.start(build=False)
        assert started is True
    finally:
        daemon.stop()
        daemon.stop()

    child_env = json.loads(env_dump.read_text(encoding="utf-8"))
    observed = {k: v for k, v in child_env.items() if k != "LC_CTYPE"}
    assert observed == {
        "HIL_PORT": str(port),
        "HIL_HOST": "127.0.0.1",
        "HIL_TOKEN": "witness-token",
        "HIL_ALLOWED_ORIGINS": "http://localhost:5173",
    }


def test_resolve_ready_probe_host_handles_wildcards_ipv6_and_explicit_addresses() -> None:
    """Readiness probe targets the configured address and maps wildcards to 127.0.0.1."""
    assert hil_server.resolve_ready_probe_host(None, source_env={}) == "127.0.0.1"
    assert (
        hil_server.resolve_ready_probe_host("", source_env={"HIL_HOST": "127.0.0.2"}) == "127.0.0.1"
    )
    assert hil_server.resolve_ready_probe_host("0.0.0.0", source_env={}) == "127.0.0.1"
    assert hil_server.resolve_ready_probe_host("::", source_env={}) == "127.0.0.1"
    assert hil_server.resolve_ready_probe_host("[::]", source_env={}) == "127.0.0.1"
    assert hil_server.resolve_ready_probe_host("0:0:0:0:0:0:0:0", source_env={}) == "127.0.0.1"
    assert hil_server.resolve_ready_probe_host("[0::0]", source_env={}) == "127.0.0.1"
    assert hil_server.resolve_ready_probe_host("hil.local", source_env={}) == "hil.local"
    assert hil_server.resolve_ready_probe_host("127.0.0.2", source_env={}) == "127.0.0.2"
    assert hil_server.resolve_ready_probe_host("[::1]", source_env={}) == "::1"
    assert (
        hil_server.resolve_ready_probe_host(None, source_env={"HIL_HOST": "192.0.2.10"})
        == "192.0.2.10"
    )


def test_hil_daemon_repr_omits_bearer_token(tmp_path: Path) -> None:
    """The dataclass repr of HILServerDaemon must not disclose the configured bearer token."""
    daemon = hil_server.HILServerDaemon(
        port=8081,
        host="127.0.0.1",
        token="super-secret-hil-token",
        _go_dir=tmp_path,
    )
    assert "super-secret-hil-token" not in repr(daemon)


def test_hil_daemon_readiness_probes_configured_non_localhost_bind_address(tmp_path: Path) -> None:
    """HILServerDaemon(host='127.0.0.2') probes 127.0.0.2 and reports ready without killing child."""
    port = _reserve_loopback_port("127.0.0.2")
    env_dump = tmp_path / "loopback_alias_env.json"
    _write_probe_binary(tmp_path, env_dump)

    daemon = hil_server.HILServerDaemon(port=port, host="127.0.0.2", _go_dir=tmp_path)
    try:
        started = daemon.start(build=False)
        assert started is True
        assert daemon.is_running is True
    finally:
        daemon.stop()
        daemon.stop()

    child_env = json.loads(env_dump.read_text(encoding="utf-8"))
    assert child_env["HIL_HOST"] == "127.0.0.2"
    assert child_env["HIL_PORT"] == str(port)
