# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio operator commands

"""Launch Studio and manage its local operator deployment state."""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
from collections.abc import Iterable
from pathlib import Path
from types import FrameType
from typing import Literal, cast


def add_studio_commands(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Register Studio launch and operator commands.

    Parameters
    ----------
    subparsers : argparse._SubParsersAction[argparse.ArgumentParser]
        Top-level command registry.
    """
    launch = subparsers.add_parser(
        "studio",
        help="Launch the visual SNN design Studio",
        description="Start the local Studio application and open it in a browser.",
    )
    launch.add_argument("--port", type=int, default=8001, help="Studio port")
    launch.set_defaults(handler=run_studio)

    backup = subparsers.add_parser(
        "studio-backup-plan",
        help="Emit the Studio durable-state backup plan",
        description="Inspect configured durable state and emit a backup/restore manifest.",
    )
    backup.add_argument("--output", "-o", default=None, help="Optional JSON output path")
    backup.add_argument(
        "--include-local-paths",
        action="store_true",
        help="Include resolved local paths for an internal handoff",
    )
    backup.set_defaults(handler=run_studio_backup_plan)

    profile = subparsers.add_parser(
        "studio-deployment-profile",
        help="Emit a local, lab, or server deployment profile",
        description="Build a path-free Studio deployment package in JSON or env format.",
    )
    profile.add_argument("--studio-profile", choices=["local", "lab", "server"], default="local")
    profile.add_argument("--format", choices=["json", "env"], default="json")
    profile.add_argument("--output", "-o", default=None, help="Optional output path")
    profile.set_defaults(handler=run_studio_deployment_profile)

    preflight = subparsers.add_parser(
        "studio-preflight",
        help="Run the Studio release-readiness preflight",
        description="Evaluate Studio deployment posture and emit a path-free JSON report.",
    )
    preflight.add_argument("--output", "-o", default=None, help="Optional JSON output path")
    preflight.set_defaults(handler=run_studio_preflight)

    bootstrap = subparsers.add_parser(
        "studio-bootstrap-admin",
        help="Create the first Studio service-account identity",
        description="Create an initial service principal in a local Studio identity file.",
    )
    _add_identity_file_argument(bootstrap)
    bootstrap.add_argument("--principal-id", default="svc-studio-admin")
    bootstrap.add_argument("--role", dest="roles", action="append", default=None)
    bootstrap.add_argument("--token-bytes", type=int, default=32)
    bootstrap.add_argument("--expires-at-utc", default=None)
    bootstrap.add_argument("--allow-overwrite", action="store_true")
    bootstrap.set_defaults(handler=run_studio_bootstrap_admin)

    browser_user = subparsers.add_parser(
        "studio-add-browser-user",
        help="Add a persistent Studio browser-login user",
        description="Add a password-authenticated browser user to a Studio identity file.",
    )
    _add_identity_file_argument(browser_user)
    browser_user.add_argument("--principal-id", default="human-operator")
    browser_user.add_argument("--username", default=None)
    browser_user.add_argument("--role", dest="roles", action="append", default=None)
    browser_user.add_argument("--password-stdin", action="store_true")
    browser_user.add_argument("--expires-at-utc", default=None)
    browser_user.set_defaults(handler=run_studio_add_browser_user)


def _add_identity_file_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--identity-file",
        default=None,
        help="Studio identity JSON path",
    )


def _loopback_environment(port: int, default_origins: Iterable[str]) -> dict[str, str]:
    """Return the environment with this port's origins, or raise ValueError for no port."""
    if not 1 <= port <= 65535:
        raise ValueError("Studio port must be in the range 1..65535.")
    environment = dict(os.environ)
    if not environment.get("SC_NEUROCORE_STUDIO_CORS_ORIGINS", "").strip():
        environment["SC_NEUROCORE_STUDIO_CORS_ORIGINS"] = ",".join(
            (*default_origins, f"http://127.0.0.1:{port}", f"http://localhost:{port}")
        )
    return environment


def _require_loopback_origin(kind: str, port: int, admitted: Iterable[str]) -> None:
    """Raise ValueError when the origins of this kind leave out the Studio's own URL."""
    if f"http://127.0.0.1:{port}" not in admitted:
        raise ValueError(f"Studio {kind} origins must include the selected loopback URL.")


def run_studio(args: argparse.Namespace) -> int:
    """Launch the local Studio application.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed ``studio`` arguments.

    Returns
    -------
    int
        Zero after a clean shutdown, a SIGTERM's included, otherwise one for missing extras or
        invalid settings.

    Notes
    -----
    Uvicorn drains the server on SIGTERM, restores the handler it found and raises
    the signal again. Under Python's default action that ends the process before
    any exit handler runs, so the private scratch job root and the ledger's
    connections would be left behind. The handler installed here only asks the
    server to stop, so the repeated signal ends in a clean return. It is held
    only while the server runs: the handler found before is restored when the
    server returns or raises, or the default action when the one found was not
    installed from Python.

    A request that is still open after ``STUDIO_SHUTDOWN_GRACE_SECONDS``, such as a
    live event stream, is cancelled, so it cannot keep the server running.
    """
    try:
        import uvicorn
    except ImportError:
        print("Error: Studio requires FastAPI + Uvicorn.")
        print("Install with: uv pip install sc-neurocore[studio]")
        return 1

    import asyncio
    import webbrowser

    from sc_neurocore.studio.platform.settings import (
        DEFAULT_STUDIO_CORS_ORIGINS,
        STUDIO_SHUTDOWN_GRACE_SECONDS,
        build_default_studio_runtime_settings,
    )

    try:
        port = int(args.port)
        settings = build_default_studio_runtime_settings(
            _loopback_environment(port, DEFAULT_STUDIO_CORS_ORIGINS)
        )
        _require_loopback_origin("CORS", port, settings.cors_allowed_origins)
        _require_loopback_origin("WebSocket", port, settings.websocket_allowed_origins)
        settings.validate_bind_host("127.0.0.1")
        from sc_neurocore.studio import app as studio_app

        app = studio_app.create_app(settings)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: Studio could not start: {exc}")
        return 1
    from sc_neurocore.studio.api.frontend import (
        studio_entry,
        studio_frontend_candidates,
        studio_frontend_dir,
    )

    if not settings.enforce_route_policies or settings.allow_header_principal:
        print("UNPROTECTED local development: use the lab profile for identity-based access.")
    url, announcement = studio_entry(
        f"http://127.0.0.1:{port}",
        studio_frontend_dir(studio_frontend_candidates(studio_app.__file__)),
        api_docs_enabled=settings.deployment_profile == "development",
    )
    for line in announcement:
        print(line)

    async def _open_browser_once() -> None:
        """Open the entry after binding without blocking its HTTP event loop."""
        config.callback_notify = None
        await asyncio.to_thread(webbrowser.open, url)

    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
        timeout_graceful_shutdown=STUDIO_SHUTDOWN_GRACE_SECONDS,
        callback_notify=_open_browser_once,
    )
    server = uvicorn.Server(config)

    def _stop_on_sigterm(_number: int, _frame: FrameType | None) -> None:
        """Keep a clean return when Uvicorn restores and repeats SIGTERM after draining."""
        server.should_exit = True

    found = signal.signal(signal.SIGTERM, _stop_on_sigterm)
    try:
        server.run()
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_DFL if found is None else found)
    return 0


def run_studio_backup_plan(args: argparse.Namespace) -> int:
    """Emit the Studio durable-state backup and restore plan.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed ``studio-backup-plan`` arguments.

    Returns
    -------
    int
        Zero when required durable targets exist, otherwise one.
    """
    from sc_neurocore.studio.platform import build_studio_backup_plan

    try:
        plan = build_studio_backup_plan(include_local_paths=bool(args.include_local_paths))
    except ValueError as exc:
        print(f"Error: {exc}")
        return 1
    payload = json.dumps(plan.to_public_dict(), indent=2, sort_keys=True, allow_nan=False)
    _write_or_print(payload, args.output)
    return 0 if plan.missing_required_count == 0 else 1


def run_studio_bootstrap_admin(args: argparse.Namespace) -> int:
    """Create the first local Studio service-account identity file.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed ``studio-bootstrap-admin`` arguments.

    Returns
    -------
    int
        Zero on success, otherwise one for invalid input or I/O failure.
    """
    from sc_neurocore.studio.platform import (
        DEFAULT_STUDIO_ADMIN_ROLES,
        bootstrap_studio_admin_identity,
    )

    if args.identity_file is None:
        print(
            "Error: studio-bootstrap-admin requires --identity-file /path/to/studio-identities.json"
        )
        return 1
    roles = (
        tuple(str(role) for role in args.roles)
        if args.roles is not None
        else DEFAULT_STUDIO_ADMIN_ROLES
    )
    try:
        result = bootstrap_studio_admin_identity(
            Path(args.identity_file),
            principal_id=str(args.principal_id),
            roles=roles,
            token_bytes=int(args.token_bytes),
            expires_at_utc=args.expires_at_utc,
            overwrite=bool(args.allow_overwrite),
        )
    except (FileExistsError, OSError, ValueError) as exc:
        print(f"Error: {exc}")
        return 1
    output = result.to_public_dict()
    output["bearer_token"] = result.bearer_token
    output["environment"] = f"SC_NEUROCORE_STUDIO_IDENTITY_FILE={result.identity_file_path}"
    print(json.dumps(output, indent=2, sort_keys=True, allow_nan=False))
    print("Restart a running Studio API to apply CLI identity changes.", file=sys.stderr)
    return 0


def run_studio_deployment_profile(args: argparse.Namespace) -> int:
    """Emit a Studio deployment profile package.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed ``studio-deployment-profile`` arguments.

    Returns
    -------
    int
        Zero on success, otherwise one for an invalid profile.
    """
    from sc_neurocore.studio.platform import build_studio_deployment_profile_package

    try:
        profile = cast(Literal["local", "lab", "server"], args.studio_profile)
        package = build_studio_deployment_profile_package(profile)
    except ValueError as exc:
        print(f"Error: {exc}")
        return 1
    payload = (
        "\n".join(package.to_env_lines())
        if args.format == "env"
        else json.dumps(package.to_public_dict(), indent=2, sort_keys=True, allow_nan=False)
    )
    _write_or_print(payload, args.output)
    return 0


def run_studio_preflight(args: argparse.Namespace) -> int:
    """Run the Studio release-readiness preflight.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed ``studio-preflight`` arguments.

    Returns
    -------
    int
        Zero when the report passes, otherwise one.
    """
    from sc_neurocore.studio.platform import run_studio_preflight as build_report

    report = build_report()
    payload = json.dumps(report.to_public_dict(), indent=2, sort_keys=True, allow_nan=False)
    _write_or_print(payload, args.output)
    return 0 if report.passed else 1


def run_studio_add_browser_user(args: argparse.Namespace) -> int:
    """Add a persistent browser-login user to a Studio identity file.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed ``studio-add-browser-user`` arguments.

    Returns
    -------
    int
        Zero on success, otherwise one for invalid input or I/O failure.
    """
    from sc_neurocore.studio.platform import add_studio_browser_user_record

    if args.identity_file is None:
        print(
            "Error: studio-add-browser-user requires --identity-file "
            "/path/to/studio-identities.json"
        )
        return 1
    if args.username is None:
        print("Error: studio-add-browser-user requires --username <browser-user>")
        return 1
    if args.roles is None:
        print("Error: studio-add-browser-user requires at least one --role")
        return 1
    if not args.password_stdin:
        print("Error: studio-add-browser-user requires --password-stdin")
        return 1
    password = sys.stdin.readline().removesuffix("\n")
    try:
        record = add_studio_browser_user_record(
            Path(args.identity_file),
            username=str(args.username),
            principal_id=str(args.principal_id),
            roles=tuple(str(role) for role in args.roles),
            password=password,
            expires_at_utc=args.expires_at_utc,
        )
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}")
        return 1
    output = {
        "browser_user": record.to_public_dict(),
        "environment": (
            f"SC_NEUROCORE_STUDIO_IDENTITY_FILE={Path(args.identity_file).expanduser()}"
        ),
        "schema_version": "sc-neurocore.studio.identity.browser-user.add.v1",
    }
    print(json.dumps(output, indent=2, sort_keys=True, allow_nan=False))
    print("Restart a running Studio API to apply CLI identity changes.", file=sys.stderr)
    return 0


def _write_or_print(payload: str, output: str | None) -> None:
    if output is None:
        print(payload)
        return
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(f"{payload}\n", encoding="utf-8")
