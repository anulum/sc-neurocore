# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio identity store

"""Persistent service-account identity contracts for SC-NeuroCore Studio."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

from sc_neurocore.studio.platform.identity_io import (
    identity_store_mutation,
    private_identity_path,
    read_identity_text,
)
from sc_neurocore.studio.platform.identity_passwords import (
    DEFAULT_BROWSER_USER_PASSWORD_ITERATIONS,
    _parse_password_verifier,
    make_browser_user_password_verifier,
    verify_browser_user_password,
)
from sc_neurocore.studio.platform.identity_refusals import (
    StudioIdentityConflict,
    StudioIdentityRefused,
)
from sc_neurocore.studio.platform.policy import Principal

IDENTITY_SCHEMA_VERSION = "sc-neurocore.studio.identity.v1"
UTC = timezone.utc
_ADMIN_ROLE = "studio.admin"


class StudioIdentityLifecycleError(StudioIdentityRefused):
    """Raised when an identity mutation would break lifecycle invariants."""


class StoredExpiry(Enum):
    """Say that an update leaves the expiry of an account as it is stored.

    ``None`` already has a meaning of its own: the account never expires.
    """

    KEEP = "keep"


@dataclass(frozen=True, slots=True)
class StudioIdentityRecord:
    """Persistent Studio service-account identity.

    Attributes
    ----------
    principal_id : str
        Stable service-account identifier recorded in policy audit events.
    roles : frozenset[str]
        Role names granted to the service account.
    token_sha256 : str
        Lowercase SHA-256 hex digest of the bearer token. Raw tokens are never
        stored in the identity file.
    expires_at_utc : datetime | None, default=None
        Optional UTC expiry instant. Expired records fail authentication.
    active : bool, default=True
        Whether the identity is currently allowed to authenticate.
    """

    principal_id: str
    roles: frozenset[str]
    token_sha256: str
    expires_at_utc: datetime | None = None
    active: bool = True

    def to_public_record(self) -> "StudioIdentityPublicRecord":
        """Return a token-free operator representation of this identity."""
        expiry = (
            None
            if self.expires_at_utc is None
            else self.expires_at_utc.isoformat().replace("+00:00", "Z")
        )
        return StudioIdentityPublicRecord(
            active=self.active,
            expires_at_utc=expiry,
            principal_id=self.principal_id,
            roles=tuple(sorted(self.roles)),
        )


@dataclass(frozen=True, slots=True)
class StudioIdentityPublicRecord:
    """Path-free and token-free service-account record for operators.

    Attributes
    ----------
    principal_id : str
        Stable service-account identifier.
    roles : tuple[str, ...]
        Roles granted to the service account.
    expires_at_utc : str | None
        Optional UTC expiry instant formatted as an ISO timestamp.
    active : bool
        Whether the service account can authenticate.
    """

    principal_id: str
    roles: tuple[str, ...]
    expires_at_utc: str | None
    active: bool

    def to_public_dict(self) -> dict[str, bool | list[str] | str | None]:
        """Return an API payload without token hashes or local paths."""
        return {
            "active": self.active,
            "expires_at_utc": self.expires_at_utc,
            "principal_id": self.principal_id,
            "roles": list(self.roles),
        }


@dataclass(frozen=True, slots=True)
class StudioBrowserUserRecord:
    """Persistent browser-login identity for Studio operators.

    Attributes
    ----------
    username : str
        Stable browser-login username.
    principal_id : str
        Principal identifier recorded in audit events after login.
    roles : frozenset[str]
        Role names granted to the browser user.
    password_pbkdf2_sha256 : str
        Encoded PBKDF2-HMAC-SHA256 password verifier.
    expires_at_utc : datetime | None, default=None
        Optional UTC expiry instant. Expired users cannot log in.
    active : bool, default=True
        Whether the user can currently authenticate.
    """

    username: str
    principal_id: str
    roles: frozenset[str]
    password_pbkdf2_sha256: str
    expires_at_utc: datetime | None = None
    active: bool = True

    def to_public_record(self) -> "StudioBrowserUserPublicRecord":
        """Return a password-free operator representation of this user."""
        expiry = (
            None
            if self.expires_at_utc is None
            else self.expires_at_utc.isoformat().replace("+00:00", "Z")
        )
        return StudioBrowserUserPublicRecord(
            active=self.active,
            expires_at_utc=expiry,
            principal_id=self.principal_id,
            roles=tuple(sorted(self.roles)),
            username=self.username,
        )


@dataclass(frozen=True, slots=True)
class StudioBrowserUserPublicRecord:
    """Path-free and password-free browser-user record for operators."""

    username: str
    principal_id: str
    roles: tuple[str, ...]
    expires_at_utc: str | None
    active: bool

    def to_public_dict(self) -> dict[str, bool | list[str] | str | None]:
        """Return an API payload without password verifier material."""
        return {
            "active": self.active,
            "expires_at_utc": self.expires_at_utc,
            "principal_id": self.principal_id,
            "roles": list(self.roles),
            "username": self.username,
        }


@dataclass(frozen=True, slots=True)
class StudioIdentityStore:
    """Validated Studio identity store loaded from a local JSON file."""

    service_accounts: tuple[StudioIdentityRecord, ...]
    browser_users: tuple[StudioBrowserUserRecord, ...] = ()

    def public_records(self) -> tuple[StudioIdentityPublicRecord, ...]:
        """Return token-free service-account records for admin APIs."""
        return tuple(record.to_public_record() for record in self.service_accounts)

    def public_browser_users(self) -> tuple[StudioBrowserUserPublicRecord, ...]:
        """Return password-free browser-user records for admin APIs."""
        return tuple(record.to_public_record() for record in self.browser_users)


@dataclass(frozen=True, slots=True)
class StudioIdentityResult:
    """Result of authenticating one Studio authorization header."""

    principal: Principal | None
    failure_reason: str | None = None


class StudioIdentityAuthenticator:
    """Authenticate Studio bearer tokens against a validated identity store."""

    def __init__(
        self,
        identity_store: StudioIdentityStore,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._identity_store = identity_store
        self._clock = clock or self._utc_now
        self._dummy_password_verifier = make_browser_user_password_verifier(
            secrets.token_urlsafe(32)
        )
        self._browser_password_iterations = max(
            [
                DEFAULT_BROWSER_USER_PASSWORD_ITERATIONS,
                *(
                    parsed[0]
                    for record in identity_store.browser_users
                    if (parsed := _parse_password_verifier(record.password_pbkdf2_sha256))
                    is not None
                ),
            ]
        )

    def authenticate_authorization_header(self, authorization: str | None) -> StudioIdentityResult:
        """Authenticate an HTTP ``Authorization`` header.

        Parameters
        ----------
        authorization : str | None
            Raw HTTP authorization header value. Missing values return a neutral
            result so callers can fall back to development-preview identities.

        Returns
        -------
        StudioIdentityResult
            Authenticated principal or a stable failure reason for policy
            auditing.
        """
        if authorization is None or not authorization.strip():
            return StudioIdentityResult(principal=None)
        scheme, separator, token = authorization.strip().partition(" ")
        if separator != " " or scheme.lower() != "bearer" or not token.strip():
            return StudioIdentityResult(principal=None, failure_reason="invalid_identity_token")
        token_hash = hashlib.sha256(token.strip().encode("utf-8")).hexdigest()
        for record in self._identity_store.service_accounts:
            if not hmac.compare_digest(record.token_sha256, token_hash):
                continue
            if not record.active:
                return StudioIdentityResult(
                    principal=None, failure_reason="disabled_identity_token"
                )
            if record.principal_id.strip().casefold() == "local":
                # The id names unowned workspaces; an identity file written before the
                # reservation cannot bring it back as a principal.
                return StudioIdentityResult(
                    principal=None, failure_reason="reserved_identity_principal"
                )
            if record.expires_at_utc is not None and self._utc_now_value() >= record.expires_at_utc:
                return StudioIdentityResult(principal=None, failure_reason="expired_identity_token")
            return StudioIdentityResult(
                principal=Principal(principal_id=record.principal_id, roles=record.roles)
            )
        return StudioIdentityResult(principal=None, failure_reason="invalid_identity_token")

    def authenticate_browser_user(self, username: str, password: str) -> StudioIdentityResult:
        """Authenticate one browser user with username and password.

        Parameters
        ----------
        username : str
            Browser-login username.
        password : str
            Raw password supplied by the browser login form.

        Returns
        -------
        StudioIdentityResult
            Authenticated principal or a stable failure reason for audit rows.
        """
        clean_username = username.strip()
        for record in self._identity_store.browser_users:
            if not hmac.compare_digest(
                record.username.encode("utf-8"), clean_username.encode("utf-8")
            ):
                continue
            password_matches = verify_browser_user_password(
                password,
                record.password_pbkdf2_sha256,
                minimum_iterations=self._browser_password_iterations,
            )
            if (
                not password_matches
                or not record.active
                or record.principal_id.strip().casefold() == "local"
                or (
                    record.expires_at_utc is not None
                    and self._utc_now_value() >= record.expires_at_utc
                )
            ):
                return StudioIdentityResult(
                    principal=None,
                    failure_reason="invalid_browser_login",
                )
            return StudioIdentityResult(
                principal=Principal(principal_id=record.principal_id, roles=record.roles)
            )
        verify_browser_user_password(
            password,
            self._dummy_password_verifier,
            minimum_iterations=self._browser_password_iterations,
        )
        return StudioIdentityResult(principal=None, failure_reason="invalid_browser_login")

    def _utc_now_value(self) -> datetime:
        return self._clock().astimezone(UTC)

    @staticmethod
    def _utc_now() -> datetime:
        return datetime.now(UTC)


def load_studio_identity_store(path: Path) -> StudioIdentityStore:
    """Load and validate a Studio identity store from JSON.

    Parameters
    ----------
    path : Path
        JSON file containing ``sc-neurocore.studio.identity.v1`` service
        account records.

    Returns
    -------
    StudioIdentityStore
        Validated immutable service-account records.

    Raises
    ------
    StudioIdentityRefused
        If the file cannot be read, is no JSON object of a supported version, or its accounts are no
        lists.

    Notes
    -----
    A called function raises ``ValueError`` if the file cannot be parsed into the supported identity
    schema.
    """
    try:
        payload = json.loads(read_identity_text(path))
    except OSError as exc:
        raise StudioIdentityRefused("Studio identity file cannot be read.") from exc
    except json.JSONDecodeError as exc:
        raise StudioIdentityRefused("Studio identity file must be valid JSON.") from exc
    if not isinstance(payload, dict):
        raise StudioIdentityRefused("Studio identity schema must be a JSON object.")
    if payload.get("schema_version") != IDENTITY_SCHEMA_VERSION:
        raise StudioIdentityRefused("Studio identity schema version is not supported.")
    raw_accounts = payload.get("service_accounts")
    if not isinstance(raw_accounts, list):
        raise StudioIdentityRefused("Studio identity service_accounts must be a list.")
    records = tuple(_parse_identity_record(index, item) for index, item in enumerate(raw_accounts))
    raw_browser_users = payload.get("browser_users", [])
    if not isinstance(raw_browser_users, list):
        raise StudioIdentityRefused("Studio identity browser_users must be a list.")
    browser_users = tuple(
        _parse_browser_user_record(index, item) for index, item in enumerate(raw_browser_users)
    )
    return StudioIdentityStore(service_accounts=records, browser_users=browser_users)


def list_studio_identity_public_records(path: Path) -> tuple[StudioIdentityPublicRecord, ...]:
    """Load token-free Studio service-account records from an identity file.

    Parameters
    ----------
    path : Path
        Persistent identity JSON file.

    Returns
    -------
    tuple[StudioIdentityPublicRecord, ...]
        Public service-account records sorted by principal identifier.
    """
    return tuple(
        sorted(
            load_studio_identity_store(path).public_records(),
            key=lambda record: record.principal_id,
        )
    )


def list_studio_browser_user_public_records(
    path: Path,
) -> tuple[StudioBrowserUserPublicRecord, ...]:
    """Load password-free Studio browser-user records from an identity file.

    Parameters
    ----------
    path : Path
        Persistent identity JSON file.

    Returns
    -------
    tuple[StudioBrowserUserPublicRecord, ...]
        Public browser-user records sorted by username.
    """
    return tuple(
        sorted(
            load_studio_identity_store(path).public_browser_users(),
            key=lambda record: record.username,
        )
    )


def update_studio_identity_record(
    path: Path,
    *,
    principal_id: str,
    roles: Sequence[str],
    active: bool,
    expires_at_utc: str | None | StoredExpiry = StoredExpiry.KEEP,
) -> StudioIdentityPublicRecord:
    """Atomically update mutable service-account metadata.

    The raw bearer-token SHA-256 digest is preserved and never returned.

    Parameters
    ----------
    path : Path
        Persistent identity JSON file.
    principal_id : str
        Existing service-account identifier to update.
    roles : Sequence[str]
        Replacement role set. The set must be non-empty.
    active : bool
        Replacement active flag.
    expires_at_utc : str | None | StoredExpiry, default=StoredExpiry.KEEP
        Replacement UTC expiry timestamp, or ``None`` for an account that never
        expires. Left out, the stored expiry stays.

    Returns
    -------
    StudioIdentityPublicRecord
        Updated token-free service-account record.

    Raises
    ------
    KeyError
        If ``principal_id`` is not present in the store.

    Notes
    -----
    A called function raises ``ValueError`` if replacement metadata is malformed.
    """
    with identity_store_mutation(path) as path:
        store = load_studio_identity_store(path)
        clean_principal_id = _parse_principal_id(principal_id)
        clean_roles = frozenset(_parse_roles(roles))
        replacement = (
            expires_at_utc
            if isinstance(expires_at_utc, StoredExpiry)
            else _parse_expiry(expires_at_utc)
        )
        updated: StudioIdentityRecord | None = None
        records: list[StudioIdentityRecord] = []
        for record in store.service_accounts:
            if record.principal_id == clean_principal_id:
                updated = StudioIdentityRecord(
                    active=active,
                    expires_at_utc=(
                        record.expires_at_utc
                        if isinstance(replacement, StoredExpiry)
                        else replacement
                    ),
                    principal_id=record.principal_id,
                    roles=clean_roles,
                    token_sha256=record.token_sha256,
                )
                records.append(updated)
            else:
                records.append(record)
        if updated is None:
            raise KeyError(clean_principal_id)
        _require_active_admin_principal(
            service_accounts=tuple(records),
            browser_users=store.browser_users,
        )
        _write_identity_store(
            path, service_accounts=tuple(records), browser_users=store.browser_users
        )
        return updated.to_public_record()


def update_studio_browser_user_record(
    path: Path,
    *,
    username: str,
    roles: Sequence[str],
    active: bool,
    expires_at_utc: str | None | StoredExpiry = StoredExpiry.KEEP,
) -> StudioBrowserUserPublicRecord:
    """Atomically update mutable browser-user metadata.

    The stored PBKDF2-HMAC-SHA256 password verifier is preserved and never
    returned.

    Parameters
    ----------
    path : Path
        Persistent identity JSON file.
    username : str
        Existing browser-login username to update.
    roles : Sequence[str]
        Replacement role set. The set must be non-empty.
    active : bool
        Replacement active flag.
    expires_at_utc : str | None | StoredExpiry, default=StoredExpiry.KEEP
        Replacement UTC expiry timestamp, or ``None`` for an account that never
        expires. Left out, the stored expiry stays.

    Returns
    -------
    StudioBrowserUserPublicRecord
        Updated password-free browser-user record.

    Raises
    ------
    KeyError
        If ``username`` is not present in the store.

    Notes
    -----
    A called function raises ``ValueError`` if replacement metadata is malformed.
    """
    with identity_store_mutation(path) as path:
        store = load_studio_identity_store(path)
        clean_username = _parse_username(username)
        clean_roles = frozenset(_parse_roles(roles))
        replacement = (
            expires_at_utc
            if isinstance(expires_at_utc, StoredExpiry)
            else _parse_expiry(expires_at_utc)
        )
        updated: StudioBrowserUserRecord | None = None
        records: list[StudioBrowserUserRecord] = []
        for record in store.browser_users:
            if record.username == clean_username:
                updated = StudioBrowserUserRecord(
                    active=active,
                    expires_at_utc=(
                        record.expires_at_utc
                        if isinstance(replacement, StoredExpiry)
                        else replacement
                    ),
                    password_pbkdf2_sha256=record.password_pbkdf2_sha256,
                    principal_id=record.principal_id,
                    roles=clean_roles,
                    username=record.username,
                )
                records.append(updated)
            else:
                records.append(record)
        if updated is None:
            raise KeyError(clean_username)
        _require_active_admin_principal(
            service_accounts=store.service_accounts,
            browser_users=tuple(records),
        )
        _write_identity_store(
            path,
            service_accounts=store.service_accounts,
            browser_users=tuple(records),
        )
        return updated.to_public_record()


def rotate_studio_browser_user_password(
    path: Path,
    *,
    username: str,
    password: str,
) -> StudioBrowserUserPublicRecord:
    """Atomically rotate one browser user's password verifier.

    Parameters
    ----------
    path : Path
        Persistent identity JSON file.
    username : str
        Existing browser-login username to update.
    password : str
        New raw password supplied through an authenticated admin request.

    Returns
    -------
    StudioBrowserUserPublicRecord
        Password-free browser-user record after verifier rotation.

    Raises
    ------
    KeyError
        If ``username`` is not present in the store.
    StudioIdentityRefused
        If the password has fewer than 12 characters.

    Notes
    -----
    A called function raises ``ValueError`` if the username or replacement password is malformed.
    """
    with identity_store_mutation(path) as path:
        if len(password) < 12:
            raise StudioIdentityRefused(
                "Studio browser-user password must contain at least 12 characters."
            )
        store = load_studio_identity_store(path)
        clean_username = _parse_username(username)
        updated: StudioBrowserUserRecord | None = None
        records: list[StudioBrowserUserRecord] = []
        for record in store.browser_users:
            if record.username == clean_username:
                updated = StudioBrowserUserRecord(
                    active=record.active,
                    expires_at_utc=record.expires_at_utc,
                    password_pbkdf2_sha256=make_browser_user_password_verifier(password),
                    principal_id=record.principal_id,
                    roles=record.roles,
                    username=record.username,
                )
                records.append(updated)
            else:
                records.append(record)
        if updated is None:
            raise KeyError(clean_username)
        _write_identity_store(
            path,
            service_accounts=store.service_accounts,
            browser_users=tuple(records),
        )
        return updated.to_public_record()


def add_studio_browser_user_record(
    path: Path,
    *,
    username: str,
    principal_id: str,
    roles: Sequence[str],
    password: str,
    active: bool = True,
    expires_at_utc: str | None = None,
) -> StudioBrowserUserPublicRecord:
    """Atomically add one persistent browser-login user to an identity file.

    Parameters
    ----------
    path : Path
        Persistent identity JSON file.
    username : str
        Unique browser-login username.
    principal_id : str
        Stable principal identifier recorded in policy audit events.
    roles : Sequence[str]
        Non-empty role set granted after login.
    password : str
        Raw password read from an operator-controlled secret channel.
    active : bool, default=True
        Whether the new browser user can authenticate immediately.
    expires_at_utc : str | None, default=None
        Optional UTC expiry timestamp.

    Returns
    -------
    StudioBrowserUserPublicRecord
        Password-free representation of the new browser user.

    Raises
    ------
    StudioIdentityRefused
        If the password has fewer than 12 characters.
    StudioIdentityConflict
        If the user exists, or the principal belongs to a service account.

    Notes
    -----
    A called function raises ``ValueError`` if the new user metadata is malformed or conflicts with
    an existing browser username.
    """
    with identity_store_mutation(path) as path:
        if len(password) < 12:
            raise StudioIdentityRefused(
                "Studio browser-user password must contain at least 12 characters."
            )
        store = load_studio_identity_store(path)
        clean_username = _parse_username(username)
        if any(record.username == clean_username for record in store.browser_users):
            raise StudioIdentityConflict("Studio browser user username already exists.")
        if any(record.principal_id == principal_id.strip() for record in store.service_accounts):
            raise StudioIdentityConflict(
                "Studio browser principal must be distinct from a service account."
            )
        record = StudioBrowserUserRecord(
            active=active,
            expires_at_utc=_parse_expiry(expires_at_utc),
            password_pbkdf2_sha256=make_browser_user_password_verifier(password),
            principal_id=_refuse_reserved_principal(_parse_principal_id(principal_id)),
            roles=frozenset(_parse_roles(roles)),
            username=clean_username,
        )
        _write_identity_store(
            path,
            service_accounts=store.service_accounts,
            browser_users=(*store.browser_users, record),
        )
        return record.to_public_record()


def _parse_identity_record(index: int, item: object) -> StudioIdentityRecord:
    if not isinstance(item, dict):
        raise StudioIdentityRefused(f"Studio identity service account {index} must be an object.")
    principal_id = item.get("principal_id")
    if not isinstance(principal_id, str) or not principal_id.strip():
        raise StudioIdentityRefused("Studio identity principal_id must be a non-empty string.")
    raw_roles = item.get("roles")
    if not isinstance(raw_roles, list) or not raw_roles:
        raise StudioIdentityRefused("Studio identity roles must be a non-empty list.")
    roles = frozenset(_parse_role(role) for role in raw_roles)
    token_sha256 = item.get("token_sha256")
    if not isinstance(token_sha256, str) or not _is_sha256_hex(token_sha256):
        raise StudioIdentityRefused("Studio identity token_sha256 must be a SHA-256 hex digest.")
    raw_active = item.get("active", True)
    if not isinstance(raw_active, bool):
        raise StudioIdentityRefused("Studio identity active flag must be boolean.")
    expires_at_utc = _parse_expiry(item.get("expires_at_utc"))
    return StudioIdentityRecord(
        principal_id=principal_id.strip(),
        roles=roles,
        token_sha256=token_sha256.lower(),
        expires_at_utc=expires_at_utc,
        active=raw_active,
    )


def _parse_browser_user_record(index: int, item: object) -> StudioBrowserUserRecord:
    if not isinstance(item, dict):
        raise StudioIdentityRefused(f"Studio identity browser user {index} must be an object.")
    username = item.get("username")
    if not isinstance(username, str) or not username.strip():
        raise StudioIdentityRefused("Studio browser user username must be a non-empty string.")
    principal_id = item.get("principal_id")
    if not isinstance(principal_id, str) or not principal_id.strip():
        raise StudioIdentityRefused("Studio browser user principal_id must be a non-empty string.")
    raw_roles = item.get("roles")
    if not isinstance(raw_roles, list) or not raw_roles:
        raise StudioIdentityRefused("Studio browser user roles must be a non-empty list.")
    roles = frozenset(_parse_role(role) for role in raw_roles)
    password_verifier = item.get("password_pbkdf2_sha256")
    if (
        not isinstance(password_verifier, str)
        or _parse_password_verifier(password_verifier) is None
    ):
        raise StudioIdentityRefused("Studio browser user password verifier is invalid.")
    raw_active = item.get("active", True)
    if not isinstance(raw_active, bool):
        raise StudioIdentityRefused("Studio browser user active flag must be boolean.")
    expires_at_utc = _parse_expiry(item.get("expires_at_utc"))
    return StudioBrowserUserRecord(
        active=raw_active,
        expires_at_utc=expires_at_utc,
        password_pbkdf2_sha256=password_verifier,
        principal_id=principal_id.strip(),
        roles=roles,
        username=username.strip(),
    )


def _parse_principal_id(principal_id: str) -> str:
    cleaned = principal_id.strip()
    if not cleaned:
        raise StudioIdentityRefused("Studio identity principal_id must be a non-empty string.")
    return cleaned


def _refuse_reserved_principal(principal_id: str) -> str:
    """Refuse the principal id that names unowned workspaces.

    Parameters
    ----------
    principal_id : str
        A cleaned principal id.

    Returns
    -------
    str
        The same id, when it is not reserved.

    Raises
    ------
    StudioIdentityRefused
        When the id is ``local`` in any letter case, the owner Studio records for a
        workspace without one.
    """
    if principal_id.casefold() == "local":
        raise StudioIdentityRefused(
            "Studio principal_id 'local' is reserved for workspaces without an owner."
        )
    return principal_id


def _parse_username(username: str) -> str:
    cleaned = username.strip()
    if not cleaned:
        raise StudioIdentityRefused("Studio browser user username must be a non-empty string.")
    if any(character.isspace() for character in cleaned):
        raise StudioIdentityRefused("Studio browser user username must not contain whitespace.")
    return cleaned


def _parse_roles(roles: Sequence[str]) -> tuple[str, ...]:
    if not roles:
        raise StudioIdentityRefused("Studio identity roles must be a non-empty list.")
    cleaned: list[str] = []
    for role in roles:
        parsed = _parse_role(role)
        if parsed not in cleaned:
            cleaned.append(parsed)
    return tuple(cleaned)


def _parse_role(role: object) -> str:
    if not isinstance(role, str) or not role.strip():
        raise StudioIdentityRefused("Studio identity roles must be non-empty strings.")
    return role.strip()


def _parse_expiry(value: object) -> datetime | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise StudioIdentityRefused("Studio identity expires_at_utc must be a UTC timestamp.")
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = f"{normalized[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise StudioIdentityRefused(
            "Studio identity expires_at_utc must be an ISO timestamp."
        ) from exc
    if parsed.tzinfo is None:
        raise StudioIdentityRefused("Studio identity expires_at_utc must include a timezone.")
    try:
        return parsed.astimezone(UTC)
    except OverflowError as exc:
        raise StudioIdentityRefused(
            "Studio identity expires_at_utc must be within the supported UTC date range."
        ) from exc


def _is_sha256_hex(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdefABCDEF" for character in value)


def _write_identity_store(
    path: Path,
    *,
    service_accounts: tuple[StudioIdentityRecord, ...],
    browser_users: tuple[StudioBrowserUserRecord, ...],
) -> None:
    payload = {
        "browser_users": [_browser_user_to_json(record) for record in browser_users],
        "schema_version": IDENTITY_SCHEMA_VERSION,
        "service_accounts": [_record_to_json(record) for record in service_accounts],
    }
    _write_identity_text(
        path, json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


def _write_identity_text(path: Path, text: str) -> None:
    """Replace the identity store with ``text`` in one rename, readable by its owner only."""
    parent = path.parent
    if parent.exists() and not parent.is_dir():
        raise ValueError("Studio identity parent path must be a directory.")
    parent.mkdir(parents=True, exist_ok=True)
    fd, raw_tmp_path = tempfile.mkstemp(
        dir=parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        text=True,
    )
    tmp_path = Path(raw_tmp_path)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as tmp_file:
            tmp_file.write(text)
        # The store holds credential hashes: it is written for its owner only,
        # whatever mode an earlier copy had.
        tmp_path.chmod(0o600)
        tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def restore_studio_identity_text(path: Path, text: str) -> None:
    """Put back an earlier copy of the identity store, exactly as it was read.

    Used to undo a mutation whose outcome could not be audited, so a change is
    never kept without its record. The caller holds the store's writer lock;
    the copy replaces the store in one rename, readable by its owner only, as
    every other write does.

    Parameters
    ----------
    path : Path
        The identity store.
    text : str
        The store's full text as read before the mutation.
    """
    _write_identity_text(private_identity_path(path), text)


def _require_active_admin_principal(
    *,
    service_accounts: tuple[StudioIdentityRecord, ...],
    browser_users: tuple[StudioBrowserUserRecord, ...],
    now: datetime | None = None,
) -> None:
    clock = datetime.now(UTC) if now is None else now.astimezone(UTC)
    if any(_active_admin_service_account(record, now=clock) for record in service_accounts):
        return
    if any(_active_admin_browser_user(record, now=clock) for record in browser_users):
        return
    raise StudioIdentityLifecycleError(
        "Studio identity updates must leave at least one active unexpired studio.admin principal."
    )


def _active_admin_service_account(record: StudioIdentityRecord, *, now: datetime) -> bool:
    if not record.active or _ADMIN_ROLE not in record.roles:
        return False
    return record.expires_at_utc is None or now < record.expires_at_utc


def _active_admin_browser_user(record: StudioBrowserUserRecord, *, now: datetime) -> bool:
    if not record.active or _ADMIN_ROLE not in record.roles:
        return False
    return record.expires_at_utc is None or now < record.expires_at_utc


def _record_to_json(record: StudioIdentityRecord) -> dict[str, bool | list[str] | str | None]:
    expiry = (
        None
        if record.expires_at_utc is None
        else record.expires_at_utc.isoformat().replace("+00:00", "Z")
    )
    return {
        "active": record.active,
        "expires_at_utc": expiry,
        "principal_id": record.principal_id,
        "roles": sorted(record.roles),
        "token_sha256": record.token_sha256,
    }


def _browser_user_to_json(
    record: StudioBrowserUserRecord,
) -> dict[str, bool | list[str] | str | None]:
    expiry = (
        None
        if record.expires_at_utc is None
        else record.expires_at_utc.isoformat().replace("+00:00", "Z")
    )
    return {
        "active": record.active,
        "expires_at_utc": expiry,
        "password_pbkdf2_sha256": record.password_pbkdf2_sha256,
        "principal_id": record.principal_id,
        "roles": sorted(record.roles),
        "username": record.username,
    }


__all__ = [
    "restore_studio_identity_text",
    "DEFAULT_BROWSER_USER_PASSWORD_ITERATIONS",
    "IDENTITY_SCHEMA_VERSION",
    "StoredExpiry",
    "StudioBrowserUserPublicRecord",
    "StudioBrowserUserRecord",
    "StudioIdentityAuthenticator",
    "StudioIdentityLifecycleError",
    "StudioIdentityPublicRecord",
    "StudioIdentityRecord",
    "StudioIdentityResult",
    "StudioIdentityStore",
    "add_studio_browser_user_record",
    "list_studio_browser_user_public_records",
    "list_studio_identity_public_records",
    "load_studio_identity_store",
    "make_browser_user_password_verifier",
    "rotate_studio_browser_user_password",
    "update_studio_browser_user_record",
    "update_studio_identity_record",
    "verify_browser_user_password",
]
