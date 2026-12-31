# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio API security middleware

"""Enforce Studio HTTP and WebSocket identity and route policy."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.routing import APIRoute
from starlette.datastructures import MutableHeaders
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import JSONResponse
from starlette.routing import Match, Mount, Route
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from sc_neurocore.studio.api.runtime import StudioApiContext
from sc_neurocore.studio.platform import (
    AuditSinkError,
    Principal,
    StudioBrowserSessionManager,
    StudioIdentityAuthenticator,
    StudioIdentityResult,
)
from sc_neurocore.studio.platform.settings import (
    DEFAULT_STUDIO_HTTP_SECURITY_HEADERS,
    StudioRuntimeSettings,
)
from sc_neurocore.studio.platform.storage_requester import delegated


_MAX_WEBSOCKET_BEARER_TOKEN_LENGTH = 4096
_LOOPBACK_CLEARTEXT_WS_PREFIXES = (
    "ws://127.0.0.1",
    "ws://localhost",
    "ws://[::1]",
)


def _is_cleartext_loopback_ws_source(token: str) -> bool:
    lowered = token.strip().lower()
    for prefix in _LOOPBACK_CLEARTEXT_WS_PREFIXES:
        if (
            lowered == prefix
            or lowered.startswith(f"{prefix}:")
            or lowered.startswith(f"{prefix}/")
        ):
            return True
    return False


def harden_studio_csp_for_profile(policy: str, *, deployment_profile: str) -> str:
    """Strip cleartext loopback WebSocket ``connect-src`` entries in production.

    Parameters
    ----------
    policy : str
        Content-Security-Policy header string.
    deployment_profile : str
        Active Studio deployment profile (``"development"`` or ``"production"``).

    Returns
    -------
    str
        Original policy in development, or production-hardened CSP without
        cleartext loopback ``ws://`` endpoints in ``connect-src``.
    """
    if deployment_profile != "production":
        return policy
    hardened_directives: list[str] = []
    for raw_directive in policy.split(";"):
        directive = raw_directive.strip()
        if not directive:
            continue
        parts = directive.split()
        if parts[0].lower() == "connect-src":
            filtered = [
                source for source in parts[1:] if not _is_cleartext_loopback_ws_source(source)
            ]
            if not filtered:
                filtered = ["'self'"]
            hardened_directives.append(" ".join([parts[0], *filtered]))
        else:
            hardened_directives.append(directive)
    return "; ".join(hardened_directives)


def _is_safe_header_token(value: str) -> bool:
    return not any(char in value for char in ("\r", "\n", "\x00"))


def _effective_studio_security_headers(
    configured_headers: Mapping[str, str],
    *,
    deployment_profile: str,
) -> dict[str, str]:
    merged: dict[str, str] = {
        name.strip().lower(): value for name, value in DEFAULT_STUDIO_HTTP_SECURITY_HEADERS.items()
    }
    for name, value in configured_headers.items():
        if not _is_safe_header_token(name) or not _is_safe_header_token(value):
            continue
        merged[name.strip().lower()] = value
    merged["content-security-policy"] = harden_studio_csp_for_profile(
        merged["content-security-policy"], deployment_profile=deployment_profile
    )
    return merged


def _parse_studio_content_length(raw_value: str | None) -> tuple[int | None, bool]:
    """Parse an ASCII unsigned HTTP Content-Length header value.

    Returns ``(parsed_length, is_valid)``. Absent or empty values return
    ``(None, True)``; malformed or non-ASCII values return ``(None, False)``.
    """
    if raw_value is None:
        return None, True
    stripped = raw_value.strip()
    if not stripped:
        return None, True
    if not (stripped.isascii() and stripped.isdecimal()):
        return None, False
    return int(stripped), True


def _studio_request_id(candidate: str | None) -> str:
    if candidate is not None:
        cleaned = candidate.strip()
        if 0 < len(cleaned) <= 128 and all(
            char.isascii() and (char.isalnum() or char in "._:-") for char in cleaned
        ):
            return cleaned
    return str(uuid4())


def _studio_timestamp_utc() -> str:
    timestamp = datetime.now(timezone.utc).replace(microsecond=0)
    return timestamp.isoformat().replace("+00:00", "Z")


def _studio_principal_from_headers(headers: Mapping[str, str]) -> Principal | None:
    principal_id = headers.get("x-studio-principal")
    # "local" names unowned workspaces, never a principal (security reading 2026-12-02).
    if (
        principal_id is None
        or not principal_id.strip()
        or principal_id.strip().casefold() == "local"
    ):
        return None
    raw_roles = headers.get("x-studio-roles", "")
    roles = frozenset(role.strip() for role in raw_roles.split(",") if role.strip())
    return Principal(principal_id=principal_id.strip(), roles=roles)


def _studio_identity_from_headers(
    headers: Mapping[str, str],
    *,
    authenticator: StudioIdentityAuthenticator | None,
    session_manager: StudioBrowserSessionManager,
    allow_header_principal: bool,
) -> StudioIdentityResult:
    authorization = headers.get("authorization")
    if authorization is not None and authorization.strip():
        if authenticator is None:
            session_result = session_manager.authenticate_authorization_header(authorization)
            return StudioIdentityResult(
                principal=session_result.principal,
                failure_reason=session_result.failure_reason or "invalid_identity_token",
            )
        identity_result = authenticator.authenticate_authorization_header(authorization)
        if identity_result.principal is not None:
            return identity_result
        session_result = session_manager.authenticate_authorization_header(authorization)
        if session_result.principal is not None:
            return StudioIdentityResult(
                principal=session_result.principal,
                failure_reason=session_result.failure_reason,
            )
        return identity_result
    if allow_header_principal:
        return StudioIdentityResult(principal=_studio_principal_from_headers(headers))
    return StudioIdentityResult(principal=None)


def _studio_websocket_authorization_from_headers(headers: Mapping[str, str]) -> str | None:
    authorization = headers.get("authorization")
    if authorization is not None and authorization.strip():
        if not _is_safe_header_token(authorization):
            return None
        return authorization
    protocols = headers.get("sec-websocket-protocol", "")
    for raw_protocol in protocols.split(","):
        protocol = raw_protocol.strip()
        if protocol.startswith("studio-bearer."):
            token = protocol.removeprefix("studio-bearer.")
            if 0 < len(token) <= _MAX_WEBSOCKET_BEARER_TOKEN_LENGTH and all(
                33 <= ord(char) <= 126 for char in token
            ):
                return f"Bearer {token}"
    return None


def _studio_identity_from_websocket_headers(
    headers: Mapping[str, str],
    *,
    authenticator: StudioIdentityAuthenticator | None,
    session_manager: StudioBrowserSessionManager,
    allow_header_principal: bool,
) -> StudioIdentityResult:
    authorization = _studio_websocket_authorization_from_headers(headers)
    if authorization is not None:
        return _studio_identity_from_headers(
            {"authorization": authorization},
            authenticator=authenticator,
            session_manager=session_manager,
            allow_header_principal=False,
        )
    if (headers.get("authorization") or "").strip():
        # The header holds a control character. It is refused here and not read again below.
        return StudioIdentityResult(principal=None, failure_reason="invalid_identity_token")
    return _studio_identity_from_headers(
        headers,
        authenticator=authenticator,
        session_manager=session_manager,
        allow_header_principal=allow_header_principal,
    )


def _studio_websocket_accept_subprotocol(headers: Mapping[str, str]) -> str | None:
    protocols = {
        raw_protocol.strip()
        for raw_protocol in headers.get("sec-websocket-protocol", "").split(",")
        if raw_protocol.strip()
    }
    return "studio-auth" if "studio-auth" in protocols else None


def _iter_leaf_routes(routes: Iterable[Any]) -> Iterator[Route | Mount]:
    """Yield HTTP routes and mounts, descending into included sub-routers.

    Starlette 1.3 stopped flattening ``include_router`` routes onto ``app.routes``
    and instead wraps each included router in an ``_IncludedRouter`` whose leaf
    routes are reachable via ``original_router.routes``. Older Starlette flattened
    them, so iterating ``app.routes`` directly sufficed. Walk both shapes so route
    policy classification cannot silently fall back to ``unclassified_route`` on a
    newer Starlette.
    """
    for route in routes:
        if isinstance(route, (Route, Mount)):
            yield route
        original_router = getattr(route, "original_router", None)
        if original_router is not None and hasattr(original_router, "routes"):
            yield from _iter_leaf_routes(original_router.routes)
        elif not isinstance(route, Route) and getattr(route, "routes", None):
            yield from _iter_leaf_routes(route.routes)


def _studio_route_signature(app: FastAPI, request: Request) -> tuple[str, str] | None:
    for route in _iter_leaf_routes(app.routes):
        match, _ = route.matches(request.scope)
        if match is Match.FULL:
            return request.method, route.path
    return None


def _studio_mutation_refusal(
    app: FastAPI, request: Request, *, allowed_origins: tuple[str, ...]
) -> JSONResponse | None:
    """Require an explicit caller origin and the declared JSON route media type."""
    if request.method not in {"POST", "PUT", "PATCH", "DELETE"}:
        return None
    origin = request.headers.get("origin")
    if (origin is not None and origin not in allowed_origins) or (
        origin is None and request.headers.get("sec-fetch-site") not in {"same-origin", "none"}
    ):
        return JSONResponse({"detail": "request_origin_refused"}, status_code=403)
    for route in _iter_leaf_routes(app.routes):
        match, _ = route.matches(request.scope)
        if match is not Match.FULL:
            continue
        if isinstance(route, APIRoute) and route.body_field is not None:
            media_type = getattr(route.body_field.field_info, "media_type", None)
            supplied_type = request.headers.get("content-type", "").partition(";")[0].strip()
            if media_type == "application/json" and supplied_type.lower() != media_type:
                return JSONResponse({"detail": "json_content_type_required"}, status_code=415)
        break
    return None


def _studio_request_body_limit(app: ASGIApp, *, max_bytes: int) -> ASGIApp:
    """Bound received HTTP body bytes before routing or parsing their content."""

    async def bounded_body(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await app(scope, receive, send)
            return
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > max_bytes:
                response = JSONResponse(
                    {"detail": "Studio request body exceeds configured limit."},
                    status_code=413,
                )
                await response(scope, receive, send)
                return
            body.extend(chunk)
            if not message.get("more_body", False):
                break
        delivered = False

        async def receive_body() -> Message:
            nonlocal delivered
            if delivered:
                return await receive()
            delivered = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await app(scope, receive_body, send)

    return bounded_body


def _studio_response_headers(app: ASGIApp, *, settings: StudioRuntimeSettings) -> ASGIApp:
    """Correlate each HTTP response, including a host refusal or a CORS preflight."""
    defaults = _effective_studio_security_headers(
        settings.http_security_headers, deployment_profile=settings.deployment_profile
    )

    async def with_headers(scope: Scope, receive: Receive, send: Send) -> None:
        """Give the audit and the response the same request identifier."""
        if scope["type"] != "http":
            await app(scope, receive, send)
            return
        request = Request(scope)
        request_id = _studio_request_id(request.headers.get(settings.request_id_header))
        request.state.studio_request_id = request_id

        async def send_response(message: Message) -> None:
            """Respect headers already specified by the route and pass body chunks through."""
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for name, value in defaults.items():
                    headers.setdefault(name, value)
                headers.setdefault(settings.request_id_header, request_id)
            await send(message)

        await app(scope, receive, send_response)

    return with_headers


def install_studio_security_middleware(
    app: FastAPI,
    context: StudioApiContext,
) -> None:
    """Install host, origin, size and identity checks with common response headers.

    Parameters
    ----------
    app : FastAPI
        FastAPI application receiving the middleware.
    context : StudioApiContext
        Shared runtime state used for policy and identity decisions.
    """
    settings = context.settings
    studio_browser_session_manager = context.studio_browser_session_manager
    studio_decisions = context.studio_decisions
    studio_route_policies = context.studio_route_policies
    app.add_middleware(_studio_request_body_limit, max_bytes=settings.max_request_body_bytes)

    @app.middleware("http")
    async def check_studio_request(request: Request, call_next: Callable[[Request], Any]) -> Any:
        """Check the size and route policy of requests that reach Studio."""
        request_id: str = request.state.studio_request_id
        request.state.studio_principal = None
        mutation_refusal = _studio_mutation_refusal(
            app, request, allowed_origins=settings.cors_allowed_origins
        )
        declared_length, length_valid = _parse_studio_content_length(
            request.headers.get("content-length")
        )
        if not length_valid:
            response = JSONResponse({"detail": "invalid_content_length"}, status_code=400)
        elif declared_length is not None and declared_length > settings.max_request_body_bytes:
            response = JSONResponse(
                {"detail": "Studio request body exceeds configured limit."},
                status_code=413,
            )
        elif mutation_refusal is not None:
            response = mutation_refusal
        elif settings.enforce_route_policies:
            route_signature = _studio_route_signature(app, request)
            # A route with no registered policy is refused like an unmatched
            # one: looking its policy up would raise, and a lookup failure must
            # never be the thing that decides whether a request is served.
            if route_signature is None or studio_route_policies.missing_policies(
                (route_signature,)
            ):
                response = JSONResponse({"detail": "unclassified_route"}, status_code=403)
            else:
                method, path_template = route_signature
                policy = studio_route_policies.policy_for(method, path_template)
                identity_result = _studio_identity_from_headers(
                    request.headers,
                    authenticator=context.studio_identity_authenticator,
                    session_manager=studio_browser_session_manager,
                    allow_header_principal=settings.allow_header_principal,
                )
                try:
                    decision = await studio_decisions.authorize(
                        policy,
                        principal=identity_result.principal,
                        route=path_template,
                        request_id=request_id,
                        identity_failure_reason=identity_result.failure_reason,
                    )
                    if decision.allowed:
                        request.state.studio_principal = identity_result.principal
                        with delegated(
                            identity_result.principal,
                            method=method,
                            route=path_template,
                            request_id=request_id,
                        ):
                            response = await call_next(request)
                    else:
                        response = JSONResponse(
                            {"detail": decision.reason},
                            status_code=decision.status_code,
                        )
                except AuditSinkError:
                    response = JSONResponse(
                        {"detail": "audit_append_failed"},
                        status_code=503,
                    )
        else:
            response = await call_next(request)
        return response

    # The last layer runs first. Check the host before CORS and let CORS
    # answer preflights before Studio reads a body or asks who sent it.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_allowed_origins),
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Retry-After", settings.request_id_header],
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(settings.allowed_hosts))
    app.add_middleware(_studio_response_headers, settings=settings)
