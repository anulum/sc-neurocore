#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Accept an installed Studio through its own launcher

"""Launch an installed Studio the way a user does and accept what it serves.

A wheel can pass every packaging check and still hand a user an empty page: the
interface missing from the package, mounted where its assets do not resolve, or
served from a checkout that happened to sit beside the installation. This tool
takes the interpreter of an installation, checks that its ``sc_neurocore``
lives outside the source checkout, starts ``sc-neurocore studio`` through that
interpreter with no desktop browser, and then requires over HTTP:

* the root redirects to the interface's published path;
* the interface page loads, and every asset it names under that path is served;
* the model catalogue lists exactly the models the installed registry maps.

The server is stopped afterwards however the checks end. The exit status is 0
only when every check held; the report says which one failed and why.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict

if __name__ == "__main__":
    # Release workflows execute this file directly, outside a package.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.host_limits import time_limit
from tools.studio_installed_http import (
    UI_PATH as UI_PATH,
    AcceptanceFailure as AcceptanceFailure,
    Response as Response,
    asset_paths as asset_paths,
    check_served as check_served,
    fetch as fetch,
)

_LOCATE = (
    "import json, sc_neurocore\n"
    "from sc_neurocore.neurons.model_registry import MODEL_MODULES\n"
    "print(json.dumps({'package': sc_neurocore.__file__, 'catalogue': sorted(MODEL_MODULES)}))\n"
)


class Installation(TypedDict):
    """The installed package path and every class name in its registry."""

    package: str
    catalogue: list[str]


def installation_environment() -> dict[str, str]:
    """Set the environment for the interpreter and the server.

    Returns
    -------
    dict[str, str]
        A copy without the caller's Python import paths. Asking the browser
        controller to run the command true keeps the check headless.
    """
    kept = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    return {**kept, "BROWSER": "true"}


def locate_installation(
    python: str, *, checkout: Path, timeout: float | None = None
) -> Installation:
    """Find the registry through the interpreter of the installation under test.

    Parameters
    ----------
    python : str
        Interpreter used for the installed server.
    checkout : Path
        Source directory the interpreter must not import from.
    timeout : float | None, default=None
        Seconds to wait for the import. Defaults to a host-scaled limit.

    Returns
    -------
    Installation
        Installed package location and model names.

    Raises
    ------
    AcceptanceFailure
        When the package does not import, or imports from the checkout.
    """
    seconds = time_limit(120) if timeout is None else timeout
    with tempfile.TemporaryDirectory() as neutral:
        try:
            located = subprocess.run(
                [python, "-c", _LOCATE],
                capture_output=True,
                cwd=neutral,
                env=installation_environment(),
                text=True,
                timeout=seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise AcceptanceFailure(
                f"{python} did not import sc_neurocore within {seconds:g} s"
            ) from exc
        except OSError as exc:
            raise AcceptanceFailure(f"could not start {python} — {exc}") from exc
    if located.returncode != 0:
        raise AcceptanceFailure(f"sc_neurocore does not import — {located.stderr.strip()}")
    found: Installation = json.loads(located.stdout)
    package = Path(found["package"]).resolve()
    if package.is_relative_to(checkout.resolve()):
        raise AcceptanceFailure(
            f"sc_neurocore imports from the checkout ({package}), expected an installation"
        )
    return found


def wait_until_listening(origin: str, server: subprocess.Popen[str], *, timeout: float) -> None:
    """Wait for a successful reply to the health request.

    Parameters
    ----------
    origin : str
        Local URL of the Studio process.
    server : subprocess.Popen[str]
        Process to check between requests.
    timeout : float
        Seconds allowed for startup, including the health requests.

    Raises
    ------
    AcceptanceFailure
        When the server exits first or fails to answer within the startup limit.
    """
    url = f"{origin}/api/health"
    deadline = time.monotonic() + timeout
    interval = time_limit(2)
    while (remaining := deadline - time.monotonic()) > 0:
        if server.poll() is not None:
            raise AcceptanceFailure(
                f"the Studio exited with status {server.returncode} before listening"
            )
        try:
            if fetch(url, timeout=min(interval, remaining)).status == 200:
                return
        except AcceptanceFailure:
            # A connection refusal or incomplete reply during startup can be transient.
            pass
        time.sleep(min(0.5, max(0, deadline - time.monotonic())))
    raise AcceptanceFailure(f"GET {url} did not answer within {timeout:g} s")


def stop_server(server: subprocess.Popen[str], *, timeout: float) -> None:
    """Stop and reap the launched server, even if its parent blocked SIGTERM.

    Parameters
    ----------
    server : subprocess.Popen[str]
        The child launched for this check.
    timeout : float
        Seconds to allow for orderly shutdown before a forced stop.
    """
    server.terminate()
    try:
        server.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait(timeout=timeout)


def accept(
    python: str, *, port: int, checkout: Path, timeout: float | None = None
) -> dict[str, object]:
    """Launch the installed Studio through its CLI and run every check.

    Parameters
    ----------
    python : str
        Interpreter of the environment to check.
    port : int
        Unused loopback port for the launcher.
    checkout : Path
        Directory of the source tree.
    timeout : float | None, default=None
        Startup limit in seconds. By default, allow more time on a busy host.

    Returns
    -------
    dict[str, object]
        The installation's package path and what was served.

    Raises
    ------
    AcceptanceFailure
        When a check does not hold.
    """
    if not 1 <= port <= 65535:
        raise AcceptanceFailure("Studio port must be in the range 1..65535")
    origin = f"http://127.0.0.1:{port}"
    # An unrelated Studio on the selected port can already answer every check.
    try:
        with socket.create_server(("127.0.0.1", port)):
            found = locate_installation(python, checkout=checkout)
    except OSError as exc:
        raise AcceptanceFailure(f"cannot reserve {origin} for the installation — {exc}") from exc
    with tempfile.TemporaryDirectory() as neutral:
        server = subprocess.Popen(
            [python, "-m", "sc_neurocore.cli", "studio", "--port", str(port)],
            cwd=neutral,
            env=installation_environment(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        try:
            seconds = time_limit(120) if timeout is None else timeout
            wait_until_listening(origin, server, timeout=seconds)
            served = check_served(origin, catalogue=found["catalogue"])
        finally:
            stop_server(server, timeout=time_limit(30))
    return {"package": found["package"], **served}


def main(argv: Sequence[str] | None = None) -> int:
    """Run the acceptance and print its report as JSON.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Options to parse, or use the command line.

    Returns
    -------
    int
        Zero if all checks passed, one if the installation was refused.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    parser.add_argument("--python", required=True, help="interpreter of the installation to accept")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--checkout",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="source checkout the installation must not import from",
    )
    args = parser.parse_args(argv)
    try:
        report = accept(args.python, port=args.port, checkout=args.checkout)
    except AcceptanceFailure as failure:
        print(json.dumps({"accepted": False, "reason": str(failure)}))
        return 1
    print(json.dumps({"accepted": True, **report}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
