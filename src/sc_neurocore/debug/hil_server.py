# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — HIL Debugger Server Daemon

"""Hardware-in-the-Loop server orchestrator.

Spawns and manages the standalone high-performance Go-based WebSocket
telemetry server for real-time SC debugging and visualisation. The build step
runs with an allowlisted toolchain environment and the compiled binary with a
minimal one, so ambient process secrets are inherited by neither.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import http.client
import ipaddress
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import time
from typing import Final

HIL_BUILD_COMMAND: Final[tuple[str, ...]] = ("go", "build", "-o", "hil_debugger", ".")

HIL_BUILD_ENV_ALLOWLIST: Final[tuple[str, ...]] = (
    # Process basics for the Go toolchain and the C compilers it may call.
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "TMPDIR",
    "TEMP",
    "TMP",
    "LANG",
    "LC_ALL",
    "TZ",
    # Windows system and profile directories.
    "SYSTEMROOT",
    "COMSPEC",
    "WINDIR",
    "USERPROFILE",
    "LOCALAPPDATA",
    "APPDATA",
    # Default cache and configuration roots used by the Go toolchain.
    "XDG_CACHE_HOME",
    "XDG_CONFIG_HOME",
    # Go toolchain, module and cgo settings.
    "GOPATH",
    "GOCACHE",
    "GOMODCACHE",
    "GOROOT",
    "GOTOOLCHAIN",
    "GOFLAGS",
    "GOENV",
    "GOTMPDIR",
    "GOPROXY",
    "GOSUMDB",
    "GOPRIVATE",
    "GONOPROXY",
    "GONOSUMDB",
    "GOINSECURE",
    "CGO_ENABLED",
    "CC",
    "CXX",
    # Proxies for module downloads; Go reads both spellings.
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
)


def build_hil_build_env(
    *,
    source_env: Mapping[str, str] | None = None,
    platform: str | None = None,
) -> dict[str, str]:
    """Build the allowlisted environment for the ``go build`` step.

    The Go toolchain needs its own settings, cache roots, the process basics
    and any configured proxies, but nothing else from the caller: unrelated
    variables, including credentials such as cloud keys or repository tokens,
    and the ``HIL_*`` access variables, are omitted. Proxy variables are
    forwarded as given because module downloads need them; they belong to the
    same operator who runs the build.

    Parameters
    ----------
    source_env : mapping of str to str, optional
        Source environment to select from. Defaults to ``os.environ``.
    platform : str, optional
        Platform identifier (for example ``"linux"`` or ``"win32"``). Names
        match case-insensitively on ``"win32"``, as Windows environment names
        do, and exactly elsewhere. Defaults to ``sys.platform``.

    Returns
    -------
    dict of str to str
        The allowlisted subset of ``source_env``, with names as given there.
    """
    source = os.environ if source_env is None else source_env
    target_platform = sys.platform if platform is None else platform
    if target_platform == "win32":
        wanted = {name.upper() for name in HIL_BUILD_ENV_ALLOWLIST}
        return {key: value for key, value in source.items() if key.upper() in wanted}
    exact = frozenset(HIL_BUILD_ENV_ALLOWLIST)
    return {key: value for key, value in source.items() if key in exact}


def build_hil_server_env(
    port: int,
    *,
    host: str | None = None,
    token: str | None = None,
    allowed_origins: Sequence[str] | str | None = None,
    source_env: Mapping[str, str] | None = None,
    platform: str | None = None,
) -> dict[str, str]:
    """Build the minimal environment passed to the HIL debugger child binary.

    Only the explicit ``HIL_*`` access variables (and ``SYSTEMROOT`` on
    Windows, which Go's runtime requires for networking and system DLL lookup)
    are included. Unrelated ambient variables and secrets in ``source_env`` are
    omitted; ``PATH`` is omitted because the binary is executed by absolute
    path.

    Parameters
    ----------
    port : int
        TCP port written to ``HIL_PORT`` (must be in ``1..65535``).
    host : str, optional
        Bind host override for ``HIL_HOST``. When omitted, a non-empty
        ``HIL_HOST`` in ``source_env`` is forwarded; an empty string suppresses
        it so the binary binds its loopback default.
    token : str, optional
        Bearer token override for ``HIL_TOKEN``. When omitted, a non-empty
        ``HIL_TOKEN`` in ``source_env`` is forwarded; an empty string
        suppresses it.
    allowed_origins : sequence of str or str, optional
        Browser origin allowlist for ``HIL_ALLOWED_ORIGINS``. Sequences are
        trimmed and comma-joined; when omitted, a non-empty
        ``HIL_ALLOWED_ORIGINS`` in ``source_env`` is forwarded.
    source_env : mapping of str to str, optional
        Source environment used for optional ``HIL_*`` variables and Windows
        ``SYSTEMROOT``. Defaults to ``os.environ``.
    platform : str, optional
        Platform identifier (for example ``"linux"`` or ``"win32"``). Defaults
        to ``sys.platform``.

    Returns
    -------
    dict of str to str
        Minimal child environment containing ``HIL_PORT`` and any explicitly
        selected ``HIL_*`` (and Windows ``SYSTEMROOT``) variables.

    Raises
    ------
    ValueError
        If ``port`` is a boolean or outside the TCP port range ``1..65535``.
    """
    if isinstance(port, bool) or not 1 <= port <= 65535:
        raise ValueError(f"HIL server TCP port must be in 1..65535, got {port!r}")

    source = os.environ if source_env is None else source_env
    target_platform = sys.platform if platform is None else platform
    env: dict[str, str] = {"HIL_PORT": str(port)}

    host_value = source.get("HIL_HOST", "") if host is None else host
    if host_value:
        env["HIL_HOST"] = host_value

    token_value = source.get("HIL_TOKEN", "") if token is None else token
    if token_value:
        env["HIL_TOKEN"] = token_value

    if allowed_origins is None:
        origins_value = source.get("HIL_ALLOWED_ORIGINS", "")
    elif isinstance(allowed_origins, str):
        origins_value = allowed_origins
    else:
        origins_value = ",".join(item.strip() for item in allowed_origins if item.strip())
    if origins_value:
        env["HIL_ALLOWED_ORIGINS"] = origins_value

    if target_platform == "win32":
        for key, value in source.items():
            if key.upper() == "SYSTEMROOT" and value:
                env["SYSTEMROOT"] = value
                break

    return env


def resolve_ready_probe_host(
    host: str | None = None,
    *,
    source_env: Mapping[str, str] | None = None,
) -> str:
    """Return the host address that ``HILServerDaemon`` probes for ``/health``.

    An empty host and every unspecified (wildcard) IP literal, in any spelling
    (``"0.0.0.0"``, ``"::"``, ``"[::]"``, ``"0:0:0:0:0:0:0:0"``), map to
    ``"127.0.0.1"``; an explicit address (such as ``"127.0.0.2"``, ``"::1"``,
    or a specific LAN address) is returned directly with optional IPv6 brackets
    removed.

    Parameters
    ----------
    host : str, optional
        Explicit bind host configured on :class:`HILServerDaemon`. When
        ``None``, ``HIL_HOST`` from ``source_env`` is consulted.
    source_env : mapping of str to str, optional
        Environment mapping consulted when ``host`` is ``None``. Defaults to
        ``os.environ``.

    Returns
    -------
    str
        Host string suitable for :class:`http.client.HTTPConnection`.
    """
    source = os.environ if source_env is None else source_env
    raw = source.get("HIL_HOST", "") if host is None else host
    cleaned = raw.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1].strip()
    if not cleaned or _is_unspecified_address(cleaned):
        return "127.0.0.1"
    return cleaned


def _is_unspecified_address(host: str) -> bool:
    """Return whether ``host`` is an IP literal that names every interface.

    Parameters
    ----------
    host : str
        Host text without IPv6 brackets.

    Returns
    -------
    bool
        True for ``0.0.0.0`` and ``::`` in any valid spelling; False for any
        other address and for a host name.
    """
    try:
        return ipaddress.ip_address(host).is_unspecified
    except ValueError:
        return False


@dataclass
class HILServerDaemon:
    """Manage the background execution of the Go HIL debugger service.

    Attributes
    ----------
    port : int
        TCP port on which the HIL debugger listens (default ``8081``).
    host : str or None
        Optional bind host override forwarded as ``HIL_HOST``. When ``None``,
        the binary binds ``127.0.0.1`` unless ``HIL_HOST`` is set in the
        environment.
    token : str or None
        Optional bearer token forwarded as ``HIL_TOKEN`` (omitted from
        ``repr``). Required by the Go binary whenever the bind host is not a
        loopback address.
    allowed_origins : tuple of str or str or None
        Optional extra browser origins forwarded as ``HIL_ALLOWED_ORIGINS``.
    """

    port: int = 8081
    host: str | None = None
    token: str | None = field(default=None, repr=False)
    allowed_origins: tuple[str, ...] | str | None = None
    _process: subprocess.Popen[bytes] | None = None
    _go_dir: Path = Path(__file__).parent.parent / "accel" / "go" / "services" / "hil_debugger"

    def __post_init__(self) -> None:
        """Locate the Go source directory or installed ``hil_debugger`` binary.

        Raises
        ------
        FileNotFoundError
            If neither the source directory nor an installed ``hil_debugger``
            script binary exists.
        """
        if self._go_dir.exists():
            return
        installed_bin = Path(sysconfig.get_path("scripts")) / "hil_debugger"
        if installed_bin.exists():
            self._go_dir = installed_bin.parent
            return
        raise FileNotFoundError(
            "HIL Debugger Go binary not found. "
            "Run: cd accel/go/services/hil_debugger && go build -o hil_debugger ."
        )

    def start(self, build: bool = True) -> bool:
        """Compile (optionally) and start the standalone HIL debugger service.

        The optional ``go build`` step receives only the allowlisted toolchain
        environment returned by :func:`build_hil_build_env`; the launched
        server binary receives only the minimal environment returned by
        :func:`build_hil_server_env`.

        Parameters
        ----------
        build : bool, default=True
            Whether to invoke ``go build`` inside the Go package directory
            before starting the binary.

        Returns
        -------
        bool
            ``True`` if the daemon is running and answered ``GET /health`` with
            HTTP 200; ``False`` if compilation failed, the binary is absent, or
            the server failed to become ready in time.
        """
        if self._process and self._process.poll() is None:
            return True

        if build and self._go_dir.is_dir():
            print("[HIL Daemon] Compiling high-performance Go telemetry server...")
            try:
                subprocess.run(
                    list(HIL_BUILD_COMMAND),
                    cwd=str(self._go_dir),
                    env=build_hil_build_env(),
                    check=True,
                    capture_output=True,
                )
            except subprocess.CalledProcessError as exc:
                print(f"[HIL Daemon] Build failed: {exc.stderr.decode()}")
                return False

        bin_path = self._go_dir / "hil_debugger"
        if not bin_path.exists():
            print(f"[HIL Daemon] Binary {bin_path} not found.")
            return False

        env = build_hil_server_env(
            self.port,
            host=self.host,
            token=self.token,
            allowed_origins=self.allowed_origins,
        )

        self._process = subprocess.Popen(
            [str(bin_path)],
            cwd=str(self._go_dir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        return self._wait_for_ready()

    def _wait_for_ready(self, timeout_sec: int = 5) -> bool:
        """Poll ``GET /health`` on the configured bind host until ready or timed out.

        Parameters
        ----------
        timeout_sec : int, default=5
            Maximum seconds to wait for HTTP 200 from ``/health``.

        Returns
        -------
        bool
            ``True`` once ``/health`` returns HTTP 200; ``False`` if the child
            exited early or timed out.
        """
        target_host = resolve_ready_probe_host(self.host)
        display_host = (
            f"[{target_host}]:{self.port}" if ":" in target_host else f"{target_host}:{self.port}"
        )
        start_time = time.time()
        assert self._process is not None, "_wait_for_ready called before start()"
        while time.time() - start_time < timeout_sec:
            if self._process.poll() is not None:
                err = (
                    self._process.stderr.read().decode()
                    if self._process.stderr
                    else "unknown crash"
                )
                print(f"[HIL Daemon] Server crashed: {err}")
                return False
            conn = http.client.HTTPConnection(target_host, self.port, timeout=0.5)
            try:
                conn.request("GET", "/health")
                response = conn.getresponse()
                if response.status == 200:
                    print(f"[HIL Daemon] Server ready on {display_host}.")
                    return True
            except (ConnectionError, TimeoutError, OSError):
                pass
            finally:
                conn.close()
            time.sleep(0.1)
        print("[HIL Daemon] Timeout waiting for readiness.")
        self.stop()
        return False

    def stop(self) -> None:
        """Gracefully terminate the background HIL debugger process."""
        if self._process and self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._process.kill()
            self._process = None
            print("[HIL Daemon] Server stopped.")

    @property
    def is_running(self) -> bool:
        """Return ``True`` while the background daemon process is alive.

        Returns
        -------
        bool
            ``True`` if a child process has been started and has not exited.
        """
        return self._process is not None and self._process.poll() is None
