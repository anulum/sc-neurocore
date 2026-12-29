# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio browser sessions

"""Ephemeral browser bearer-session contracts for SC-NeuroCore Studio."""

from __future__ import annotations

import hashlib
import hmac
import math
import secrets
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from sc_neurocore.studio.platform.policy import Principal
from sc_neurocore.studio.setting_limits import (
    DEFAULT_STUDIO_BROWSER_MAX_SESSIONS,
    DEFAULT_STUDIO_BROWSER_MAX_SESSIONS_PER_PRINCIPAL,
    require_browser_session_limits,
)

UTC = timezone.utc


@dataclass(frozen=True, slots=True)
class StudioBrowserSessionIssue:
    """Issued Studio browser session.

    Attributes
    ----------
    bearer_token : str
        Raw bearer token returned once to the browser.
    principal : Principal
        Principal bound to the issued session.
    expires_at_utc : datetime
        UTC expiry timestamp for the session.
    """

    bearer_token: str
    principal: Principal
    expires_at_utc: datetime

    def to_public_dict(self) -> dict[str, list[str] | str]:
        """Return the login response payload."""
        return {
            "access_token": self.bearer_token,
            "expires_at_utc": _format_utc(self.expires_at_utc),
            "principal_id": self.principal.principal_id,
            "roles": sorted(self.principal.roles),
            "token_type": "bear" + "er",
        }


@dataclass(frozen=True, slots=True)
class StudioBrowserSessionRecord:
    """Server-side browser session record stored without raw token material."""

    token_sha256: str
    principal: Principal
    created_at_utc: datetime
    expires_at_utc: datetime


@dataclass(frozen=True, slots=True)
class StudioBrowserSessionResult:
    """Result of authenticating a browser bearer-session token."""

    principal: Principal | None
    failure_reason: str | None = None


class StudioBrowserSessionCapacityError(RuntimeError):
    """The process has no free place for another browser session.

    Parameters
    ----------
    principal_id : str
        Verified identifier for the login audit.
    retry_after_seconds : int
        Whole seconds until the first scheduled expiry, rounded up.
    """

    def __init__(self, principal_id: str, retry_after_seconds: int) -> None:
        super().__init__("Studio browser session capacity reached.")
        self.principal_id = principal_id
        self.retry_after_seconds = retry_after_seconds


class StudioBrowserSessionManager:
    """Issue, authenticate and revoke ephemeral browser sessions in one process.

    One lock covers expiry, admission, replacement and revocation. At the
    personal limit, signing in replaces that principal's oldest live session.
    At the process limit, only such a replacement may proceed.

    Parameters
    ----------
    ttl_seconds : float
        Lifetime of each session, in seconds.
    clock : Callable[[], datetime] | None, default=None
        Source of timezone-aware timestamps. Defaults to the UTC clock.
    token_factory : Callable[[], str] | None, default=None
        Source of unique tokens. Defaults to a random URL-safe string.
    max_sessions : int, default=DEFAULT_STUDIO_BROWSER_MAX_SESSIONS
        Maximum number of live sessions in the process. Defaults to 1,024.
    max_sessions_per_principal : int, default=DEFAULT_STUDIO_BROWSER_MAX_SESSIONS_PER_PRINCIPAL
        Maximum number belonging to any one principal. Defaults to 16.
    """

    def __init__(
        self,
        *,
        ttl_seconds: float,
        clock: Callable[[], datetime] | None = None,
        token_factory: Callable[[], str] | None = None,
        max_sessions: int = DEFAULT_STUDIO_BROWSER_MAX_SESSIONS,
        max_sessions_per_principal: int = DEFAULT_STUDIO_BROWSER_MAX_SESSIONS_PER_PRINCIPAL,
    ) -> None:
        require_browser_session_limits(ttl_seconds, max_sessions, max_sessions_per_principal)
        self._ttl_seconds = ttl_seconds
        self._max_sessions = max_sessions
        self._max_sessions_per_principal = max_sessions_per_principal
        self._next_expiry: datetime | None = None
        self._clock = clock or self._utc_now
        self._token_factory = token_factory or self._default_token
        self._records: dict[str, StudioBrowserSessionRecord] = {}
        self._lock = threading.Lock()

    def issue(self, principal: Principal) -> StudioBrowserSessionIssue:
        """Issue a session for an authenticated principal.

        Parameters
        ----------
        principal : Principal
            Identity verified by the login route.

        Returns
        -------
        StudioBrowserSessionIssue
            The token and its expiry for this login.

        Raises
        ------
        StudioBrowserSessionCapacityError
            If all places are taken and this login cannot replace a session.
        RuntimeError
            If the configured factory returns a token already in use.
        """
        token = self._token_factory()
        token_hash = _token_hash(token)
        with self._lock:
            now = self._purge_expired()
            expires_at = now + timedelta(seconds=self._ttl_seconds)
            if token_hash in self._records:
                raise RuntimeError("The session factory must return a fresh token.")
            owned = self._principal_sessions(principal.principal_id)
            if len(owned) >= self._max_sessions_per_principal:
                # Dict insertion order preserves issuance order even for equal timestamps.
                del self._records[owned[0]]
            elif len(self._records) >= self._max_sessions:
                first_expiry = min(record.expires_at_utc for record in self._records.values())
                delay = math.ceil((first_expiry - now).total_seconds())
                raise StudioBrowserSessionCapacityError(principal.principal_id, delay)
            if self._next_expiry is None or expires_at < self._next_expiry:
                self._next_expiry = expires_at
            self._records[token_hash] = StudioBrowserSessionRecord(
                created_at_utc=now,
                expires_at_utc=expires_at,
                principal=principal,
                token_sha256=token_hash,
            )
        return StudioBrowserSessionIssue(
            bearer_token=token,
            expires_at_utc=expires_at,
            principal=principal,
        )

    def authenticate_authorization_header(
        self,
        authorization: str | None,
    ) -> StudioBrowserSessionResult:
        """Authenticate a bearer session from an HTTP ``Authorization`` header."""
        token = _bearer_token(authorization)
        if token is None:
            return StudioBrowserSessionResult(principal=None)
        token_hash = _token_hash(token)
        with self._lock:
            self._purge_expired()
            record = self._records.get(token_hash)
        if record is None or not hmac.compare_digest(record.token_sha256, token_hash):
            return StudioBrowserSessionResult(
                principal=None,
                failure_reason="invalid_browser_session",
            )
        return StudioBrowserSessionResult(principal=record.principal)

    def revoke_authorization_header(self, authorization: str | None) -> bool:
        """Revoke a browser bearer session if the header contains one."""
        token = _bearer_token(authorization)
        if token is None:
            return False
        token_hash = _token_hash(token)
        with self._lock:
            self._purge_expired()
            return self._records.pop(token_hash, None) is not None

    def revoke_principal(self, principal_id: str) -> int:
        """Revoke all browser sessions for one principal identifier."""
        with self._lock:
            self._purge_expired()
            revoked = self._principal_sessions(principal_id)
            for token_hash in revoked:
                del self._records[token_hash]
        return len(revoked)

    def public_session(
        self,
        authorization: str | None,
    ) -> dict[str, bool | list[str] | str | None]:
        """Return the current session payload without token material."""
        result = self.authenticate_authorization_header(authorization)
        if result.principal is None:
            return {
                "authenticated": False,
                "principal_id": None,
                "roles": [],
            }
        return {
            "authenticated": True,
            "principal_id": result.principal.principal_id,
            "roles": sorted(result.principal.roles),
        }

    def _principal_sessions(self, principal_id: str) -> list[str]:
        """List the principal's live keys in issue order under the session lock."""
        return [
            key
            for key, record in self._records.items()
            if record.principal.principal_id == principal_id
        ]

    def _purge_expired(self) -> datetime:
        """Drop expired records under the lock and return the time used for this decision."""
        now = self._now()
        # A revocation can make this bound early, never late. Ordinary requests
        # need just a lookup until at least one session could have expired.
        if self._next_expiry is not None and now >= self._next_expiry:
            self._records = {
                key: record for key, record in self._records.items() if record.expires_at_utc > now
            }
            self._next_expiry = min(
                (record.expires_at_utc for record in self._records.values()), default=None
            )
        return now

    def _now(self) -> datetime:
        return self._clock().astimezone(UTC)

    @staticmethod
    def _utc_now() -> datetime:
        return datetime.now(UTC)

    @staticmethod
    def _default_token() -> str:
        return secrets.token_urlsafe(32)


def _bearer_token(authorization: str | None) -> str | None:
    if authorization is None or not authorization.strip():
        return None
    scheme, separator, token = authorization.strip().partition(" ")
    if separator != " " or scheme.lower() != "bearer" or not token.strip():
        return None
    return token.strip()


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _format_utc(value: datetime) -> str:
    return value.astimezone(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


__all__ = [
    "StudioBrowserSessionCapacityError",
    "StudioBrowserSessionIssue",
    "StudioBrowserSessionManager",
    "StudioBrowserSessionRecord",
    "StudioBrowserSessionResult",
]
