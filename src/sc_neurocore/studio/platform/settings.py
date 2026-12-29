# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio runtime settings

"""Runtime settings for SC-NeuroCore Studio."""

from __future__ import annotations

import ipaddress
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal

from sc_neurocore.studio.benchmark_databank import (
    DEFAULT_DATABANK_MAX_BYTES,
    DEFAULT_DATABANK_MAX_RECORDS,
)
from sc_neurocore.studio.platform.analysis_limits import (
    DEFAULT_STUDIO_MAX_SYNC_ANALYSIS_SIMULATIONS,
    DEFAULT_STUDIO_MAX_SYNC_ANALYSIS_STEPS_PER_SIMULATION,
    DEFAULT_STUDIO_MAX_SYNC_ANALYSIS_TOTAL_STEPS,
)
from sc_neurocore.studio.platform.evidence_limits import (
    DEFAULT_EVIDENCE_MAX_INPUT_BYTES,
    parse_evidence_input_limit,
    validate_evidence_input_limit,
)
from sc_neurocore.studio.platform.jobs import (
    DEFAULT_STUDIO_JOB_MAX_ARTIFACT_BYTES as DEFAULT_STUDIO_JOB_MAX_ARTIFACT_BYTES,
)
from sc_neurocore.studio.platform.jobs_ledger_connections import DEFAULT_BUSY_TIMEOUT_MS
from sc_neurocore.studio.platform.jobs_reaper import (
    DEFAULT_KILL_GRACE_SECONDS,
    DEFAULT_TERMINATE_GRACE_SECONDS,
)
from sc_neurocore.studio.platform.recording_limits import (
    RecordingLimits,
    recording_limits_from_environment,
)
from sc_neurocore.studio.platform.storage_configuration import (
    StorageBoundaryConfiguration,
    parse_storage_boundary,
)
from sc_neurocore.studio.platform.storage_launcher_client_settings import (
    LauncherClientSettings,
    parse_launcher_client,
)
from sc_neurocore.studio.platform.storage_mode import StudioStorageMode, parse_storage_mode
from sc_neurocore.studio.setting_limits import (
    DEFAULT_STUDIO_BROWSER_MAX_SESSIONS,
    DEFAULT_STUDIO_BROWSER_MAX_SESSIONS_PER_PRINCIPAL,
    require_address_space,
    require_browser_session_limits,
    require_duration,
)

StudioDeploymentProfile = Literal["development", "production"]

DEFAULT_STUDIO_CORS_ORIGINS: tuple[str, ...] = (
    "http://127.0.0.1:8001",
    "http://localhost:8001",
    "http://127.0.0.1:5173",
    "http://localhost:5173",
)

DEFAULT_STUDIO_WEBSOCKET_ALLOWED_ORIGINS = DEFAULT_STUDIO_CORS_ORIGINS

DEFAULT_STUDIO_ALLOWED_HOSTS: tuple[str, ...] = (
    "127.0.0.1",
    "localhost",
)

DEFAULT_STUDIO_MAX_REQUEST_BODY_BYTES = 1_048_576
DEFAULT_STUDIO_AUDIT_RETAINED_FILES = 5
DEFAULT_STUDIO_JOB_TIMEOUT_SECONDS = 300.0
# What an open request gets when the Studio stops. A live event stream does not end by itself.
STUDIO_SHUTDOWN_GRACE_SECONDS = 5
#: How long a request goes on waiting for a job beyond the job's own limit: the two graces in
#: which its worker is stopped, and one wait for the writer lock of the ledger before the job
#: is recorded as running and one before it is recorded as ended.
DEFAULT_STUDIO_JOB_END_SECONDS = (
    DEFAULT_TERMINATE_GRACE_SECONDS
    + DEFAULT_KILL_GRACE_SECONDS
    + 2 * DEFAULT_BUSY_TIMEOUT_MS / 1000.0
)
#: Share of a job's time its FPGA tools may take. The rest starts the worker and writes the
#: result, so a tool that is too slow ends with a refusal and not with the whole job.
STUDIO_EDA_SHARE_OF_JOB_TIME = 0.9
DEFAULT_STUDIO_EDA_PROCESS_CPU_SECONDS = 120.0
DEFAULT_STUDIO_EDA_PROCESS_MEMORY_BYTES = 2 * 1024 * 1024 * 1024
DEFAULT_STUDIO_BROWSER_SESSION_TTL_SECONDS = 12 * 60 * 60.0
DEFAULT_STUDIO_BROWSER_LOGIN_MAX_FAILURES = 5
DEFAULT_STUDIO_BROWSER_LOGIN_FAILURE_WINDOW_SECONDS = 5 * 60.0
DEFAULT_STUDIO_BROWSER_LOGIN_COOLDOWN_SECONDS = 15 * 60.0

DEFAULT_STUDIO_HTTP_SECURITY_HEADERS: Mapping[str, str] = MappingProxyType(
    {
        "x-content-type-options": "nosniff",
        "referrer-policy": "no-referrer",
        "x-frame-options": "DENY",
        "content-security-policy": (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "worker-src 'self' blob:; img-src 'self' data: blob:; font-src 'self'; connect-src 'self' "
            "ws://127.0.0.1:* ws://localhost:*; object-src 'none'; "
            "base-uri 'self'; frame-ancestors 'none'; form-action 'self'"
        ),
    }
)


def _default_studio_http_security_headers() -> Mapping[str, str]:
    """Return immutable default HTTP security headers for Studio responses."""
    return DEFAULT_STUDIO_HTTP_SECURITY_HEADERS


@dataclass(frozen=True, slots=True)
class StudioRuntimeSettings:
    """Runtime settings consumed by the Studio FastAPI application."""

    deployment_profile: StudioDeploymentProfile = "development"
    cors_allowed_origins: tuple[str, ...] = DEFAULT_STUDIO_CORS_ORIGINS
    websocket_allowed_origins: tuple[str, ...] = DEFAULT_STUDIO_WEBSOCKET_ALLOWED_ORIGINS
    allowed_hosts: tuple[str, ...] = DEFAULT_STUDIO_ALLOWED_HOSTS
    http_security_headers: Mapping[str, str] = field(
        default_factory=_default_studio_http_security_headers
    )
    request_id_header: str = "x-request-id"
    max_request_body_bytes: int = DEFAULT_STUDIO_MAX_REQUEST_BODY_BYTES
    benchmark_databank_path: str | None = None
    benchmark_max_bytes: int = DEFAULT_DATABANK_MAX_BYTES
    benchmark_max_records: int = DEFAULT_DATABANK_MAX_RECORDS
    enforce_route_policies: bool = False
    identity_file_path: str | None = None
    allow_header_principal: bool = True
    job_root_path: str | None = None
    job_default_timeout_seconds: float = DEFAULT_STUDIO_JOB_TIMEOUT_SECONDS
    job_max_artifact_bytes: int = DEFAULT_STUDIO_JOB_MAX_ARTIFACT_BYTES
    evidence_max_input_bytes: int = DEFAULT_EVIDENCE_MAX_INPUT_BYTES
    eda_process_cpu_seconds: float | None = DEFAULT_STUDIO_EDA_PROCESS_CPU_SECONDS
    eda_process_memory_bytes: int | None = DEFAULT_STUDIO_EDA_PROCESS_MEMORY_BYTES
    max_sync_analysis_steps_per_simulation: int = (
        DEFAULT_STUDIO_MAX_SYNC_ANALYSIS_STEPS_PER_SIMULATION
    )
    max_sync_analysis_total_steps: int = DEFAULT_STUDIO_MAX_SYNC_ANALYSIS_TOTAL_STEPS
    max_sync_analysis_simulations: int = DEFAULT_STUDIO_MAX_SYNC_ANALYSIS_SIMULATIONS
    browser_session_ttl_seconds: float = DEFAULT_STUDIO_BROWSER_SESSION_TTL_SECONDS
    browser_login_max_failures: int = DEFAULT_STUDIO_BROWSER_LOGIN_MAX_FAILURES
    browser_login_max_buckets: int = 1024
    browser_login_max_buckets_per_client: int | None = None
    browser_login_failure_window_seconds: float = (
        DEFAULT_STUDIO_BROWSER_LOGIN_FAILURE_WINDOW_SECONDS
    )
    browser_login_cooldown_seconds: float = DEFAULT_STUDIO_BROWSER_LOGIN_COOLDOWN_SECONDS
    audit_log_path: str | None = None
    audit_rotation_bytes: int | None = None
    audit_retained_files: int = DEFAULT_STUDIO_AUDIT_RETAINED_FILES
    recording_limits: RecordingLimits = field(default_factory=RecordingLimits)
    storage_mode: StudioStorageMode = "embedded"
    storage_boundary: StorageBoundaryConfiguration | None = None
    storage_launcher: LauncherClientSettings | None = None
    job_end_seconds: float = DEFAULT_STUDIO_JOB_END_SECONDS
    browser_max_sessions: int = DEFAULT_STUDIO_BROWSER_MAX_SESSIONS
    browser_max_sessions_per_principal: int = DEFAULT_STUDIO_BROWSER_MAX_SESSIONS_PER_PRINCIPAL

    def __post_init__(self) -> None:
        """Validate settings that affect Studio security boundaries."""
        if self.storage_mode not in ("embedded", "isolated"):
            raise ValueError("Studio storage mode must be embedded or isolated.")
        if self.storage_boundary is not None and self.storage_mode != "isolated":
            raise ValueError("Studio storage boundary requires isolated mode.")
        if self.storage_boundary is not None and not isinstance(
            self.storage_boundary, StorageBoundaryConfiguration
        ):
            raise ValueError("Studio storage boundary must be validated configuration.")
        if self.storage_launcher is not None and self.storage_mode != "isolated":
            raise ValueError("Studio storage launcher requires isolated mode.")
        if self.storage_launcher is not None and not isinstance(
            self.storage_launcher, LauncherClientSettings
        ):
            raise ValueError("Studio storage launcher must be validated configuration.")
        if self.deployment_profile not in ("development", "production"):
            raise ValueError("Studio deployment profile must be development or production.")
        if not self.cors_allowed_origins:
            raise ValueError("Studio CORS origins must not be empty.")
        if any(origin == "*" for origin in self.cors_allowed_origins):
            raise ValueError("Studio runtime settings reject wildcard CORS origins.")
        if not self.websocket_allowed_origins:
            raise ValueError("Studio WebSocket origins must not be empty.")
        if any(origin == "*" for origin in self.websocket_allowed_origins):
            raise ValueError("Studio runtime settings reject wildcard WebSocket origins.")
        if not self.allowed_hosts:
            raise ValueError("Studio allowed hosts must not be empty.")
        if any(host == "*" for host in self.allowed_hosts):
            raise ValueError("Studio runtime settings reject wildcard hosts.")
        if any(not name.strip() for name in self.http_security_headers):
            raise ValueError("Studio security header names must not be empty.")
        if any(not value.strip() for value in self.http_security_headers.values()):
            raise ValueError("Studio security header values must not be empty.")
        if not self.request_id_header.strip():
            raise ValueError("Studio request ID header must not be empty.")
        if self.max_request_body_bytes <= 0:
            raise ValueError("Studio request body limit must be positive.")
        if self.benchmark_max_bytes <= 0 or self.benchmark_max_records <= 0:
            raise ValueError("Studio benchmark databank budgets must be positive.")
        if self.benchmark_databank_path is not None and not self.benchmark_databank_path.strip():
            raise ValueError("Studio benchmark databank path must not be empty.")
        if self.identity_file_path is not None and not self.identity_file_path.strip():
            raise ValueError("Studio identity file path must not be empty.")
        if not isinstance(self.allow_header_principal, bool):
            raise ValueError("Studio header principal fallback must be boolean.")
        if self.identity_file_path is not None:
            if not self.enforce_route_policies:
                raise ValueError("Studio identity file requires route policy enforcement.")
            if self.allow_header_principal:
                raise ValueError(
                    "Studio identity file requires header principal fallback disabled."
                )
        if self.job_root_path is not None and not self.job_root_path.strip():
            raise ValueError("Studio job root path must not be empty.")
        require_duration(self.job_default_timeout_seconds, "Studio job timeout")
        require_duration(self.job_end_seconds, "Studio job end time")
        if self.job_max_artifact_bytes <= 0:
            raise ValueError("Studio job artifact size limit must be positive.")
        validate_evidence_input_limit(self.evidence_max_input_bytes)
        if self.eda_process_cpu_seconds is not None:
            require_duration(self.eda_process_cpu_seconds, "Studio EDA process CPU limit")
        if self.eda_process_memory_bytes is not None:
            require_address_space(self.eda_process_memory_bytes, "Studio EDA process memory limit")
        if self.max_sync_analysis_steps_per_simulation <= 0:
            raise ValueError("Studio analysis steps-per-simulation budget must be positive.")
        if self.max_sync_analysis_total_steps <= 0:
            raise ValueError("Studio analysis total-steps budget must be positive.")
        if self.max_sync_analysis_simulations <= 0:
            raise ValueError("Studio analysis simulation-count budget must be positive.")
        require_browser_session_limits(
            self.browser_session_ttl_seconds,
            self.browser_max_sessions,
            self.browser_max_sessions_per_principal,
        )
        if self.browser_login_max_failures <= 0:
            raise ValueError("Studio browser login max failures must be positive.")
        if self.browser_login_max_buckets <= 0:
            raise ValueError("Studio browser login bucket cap must be positive.")
        if self.browser_login_max_buckets_per_client is not None:
            if self.browser_login_max_buckets_per_client <= 0:
                raise ValueError("Studio browser login per-client bucket cap must be positive.")
            if self.browser_login_max_buckets_per_client > self.browser_login_max_buckets:
                raise ValueError(
                    "Studio browser login per-client bucket cap must not exceed bucket cap."
                )
        require_duration(
            self.browser_login_failure_window_seconds, "Studio browser login failure window"
        )
        require_duration(self.browser_login_cooldown_seconds, "Studio browser login cooldown")
        if self.audit_log_path is not None and not self.audit_log_path.strip():
            raise ValueError("Studio audit log path must not be empty.")
        if self.audit_rotation_bytes is not None and self.audit_rotation_bytes <= 0:
            raise ValueError("Studio audit rotation byte limit must be positive.")
        if self.audit_retained_files <= 0:
            raise ValueError("Studio retained audit file count must be positive.")
        if self.deployment_profile == "production":
            self._validate_production_profile()

    @property
    def job_wait_seconds(self) -> float:
        """Return how long a request waits for a job before it answers without a result.

        Returns
        -------
        float
            The limit of the job and the time that its end may take, in seconds.
        """
        return self.job_default_timeout_seconds + self.job_end_seconds

    @property
    def eda_process_wall_seconds(self) -> float:
        """Return how long the FPGA tools of one job may run together.

        Returns
        -------
        float
            The larger part of the job's own limit, in seconds.
        """
        return STUDIO_EDA_SHARE_OF_JOB_TIME * self.job_default_timeout_seconds

    def _validate_production_profile(self) -> None:
        """Validate fail-closed settings required for production deployments."""
        if not self.enforce_route_policies:
            raise ValueError("Studio production profile requires route policy enforcement.")
        if self.allow_header_principal:
            raise ValueError(
                "Studio production profile requires header principal fallback disabled."
            )
        if self.identity_file_path is None:
            raise ValueError("Studio production profile requires an identity file.")
        if self.audit_log_path is None:
            raise ValueError("Studio production profile requires a persistent audit log.")
        if self.job_root_path is None:
            raise ValueError("Studio production profile requires a persistent job root.")
        if self.eda_process_cpu_seconds is None or self.eda_process_memory_bytes is None:
            raise ValueError(
                "Studio production profile requires EDA process CPU and memory ceilings."
            )

    def validate_bind_host(self, host: str) -> None:
        """Refuse a non-loopback listener without production identity settings.

        Launchers call this before creating the application or listening.
        Hostnames other than localhost need an explicit production contract;
        resolving arbitrary names here would make startup depend on DNS.
        """
        loopback = host.lower() == "localhost"
        try:
            loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            pass
        if not loopback and self.deployment_profile != "production":
            raise ValueError(
                "Studio non-loopback bind requires the production profile and identity store."
            )


def build_default_studio_runtime_settings(
    env: Mapping[str, str] | None = None,
) -> StudioRuntimeSettings:
    """Build Studio runtime settings from environment-style values."""
    source = os.environ if env is None else env
    raw_deployment_profile = source.get("SC_NEUROCORE_STUDIO_DEPLOYMENT_PROFILE")
    raw_origins = source.get("SC_NEUROCORE_STUDIO_CORS_ORIGINS")
    raw_websocket_origins = source.get("SC_NEUROCORE_STUDIO_WEBSOCKET_ALLOWED_ORIGINS")
    raw_hosts = source.get("SC_NEUROCORE_STUDIO_ALLOWED_HOSTS")
    raw_max_request_body_bytes = source.get("SC_NEUROCORE_STUDIO_MAX_REQUEST_BODY_BYTES")
    raw_enforce_route_policies = source.get("SC_NEUROCORE_STUDIO_ENFORCE_ROUTE_POLICIES")
    raw_identity_file_path = source.get("SC_NEUROCORE_STUDIO_IDENTITY_FILE")
    raw_allow_header_principal = source.get("SC_NEUROCORE_STUDIO_ALLOW_HEADER_PRINCIPAL")
    raw_job_root_path = source.get("SC_NEUROCORE_STUDIO_JOB_ROOT")
    raw_job_max_artifact_bytes = source.get("SC_NEUROCORE_STUDIO_JOB_MAX_ARTIFACT_BYTES")
    raw_eda_process_cpu_seconds = source.get("SC_NEUROCORE_STUDIO_EDA_PROCESS_CPU_SECONDS")
    raw_eda_process_memory_bytes = source.get("SC_NEUROCORE_STUDIO_EDA_PROCESS_MEMORY_BYTES")
    raw_max_sync_analysis_steps_per_simulation = source.get(
        "SC_NEUROCORE_STUDIO_MAX_SYNC_ANALYSIS_STEPS_PER_SIMULATION"
    )
    raw_max_sync_analysis_total_steps = source.get(
        "SC_NEUROCORE_STUDIO_MAX_SYNC_ANALYSIS_TOTAL_STEPS"
    )
    raw_max_sync_analysis_simulations = source.get(
        "SC_NEUROCORE_STUDIO_MAX_SYNC_ANALYSIS_SIMULATIONS"
    )
    raw_browser_session_ttl_seconds = source.get("SC_NEUROCORE_STUDIO_BROWSER_SESSION_TTL_SECONDS")
    raw_browser_login_max_failures = source.get("SC_NEUROCORE_STUDIO_BROWSER_LOGIN_MAX_FAILURES")
    raw_browser_login_failure_window_seconds = source.get(
        "SC_NEUROCORE_STUDIO_BROWSER_LOGIN_FAILURE_WINDOW_SECONDS"
    )
    raw_browser_login_cooldown_seconds = source.get(
        "SC_NEUROCORE_STUDIO_BROWSER_LOGIN_COOLDOWN_SECONDS"
    )
    raw_audit_log_path = source.get("SC_NEUROCORE_STUDIO_AUDIT_LOG_PATH")
    raw_audit_rotation_bytes = source.get("SC_NEUROCORE_STUDIO_AUDIT_ROTATION_BYTES")
    raw_audit_retained_files = source.get("SC_NEUROCORE_STUDIO_AUDIT_RETAINED_FILES")
    deployment_profile = _parse_deployment_profile(raw_deployment_profile)
    origins = (
        DEFAULT_STUDIO_CORS_ORIGINS
        if raw_origins is None or not raw_origins.strip()
        else tuple(origin.strip() for origin in raw_origins.split(",") if origin.strip())
    )
    hosts = (
        DEFAULT_STUDIO_ALLOWED_HOSTS
        if raw_hosts is None or not raw_hosts.strip()
        else tuple(host.strip() for host in raw_hosts.split(",") if host.strip())
    )
    websocket_origins = (
        origins
        if raw_websocket_origins is None or not raw_websocket_origins.strip()
        else tuple(origin.strip() for origin in raw_websocket_origins.split(",") if origin.strip())
    )
    try:
        max_request_body_bytes = (
            DEFAULT_STUDIO_MAX_REQUEST_BODY_BYTES
            if raw_max_request_body_bytes is None or not raw_max_request_body_bytes.strip()
            else int(raw_max_request_body_bytes)
        )
    except ValueError as exc:
        raise ValueError("Studio request body limit must be an integer.") from exc
    enforce_route_policies = _parse_bool_env(
        raw_enforce_route_policies,
        default=False,
        error_message="Studio route policy enforcement must be a boolean flag.",
    )
    allow_header_principal = _parse_bool_env(
        raw_allow_header_principal,
        default=True,
        error_message="Studio header principal fallback must be a boolean flag.",
    )
    identity_file_path = (
        None
        if raw_identity_file_path is None or not raw_identity_file_path.strip()
        else raw_identity_file_path.strip()
    )
    job_root_path = (
        None
        if raw_job_root_path is None or not raw_job_root_path.strip()
        else raw_job_root_path.strip()
    )
    job_default_timeout_seconds = _parse_seconds_env(
        source.get("SC_NEUROCORE_STUDIO_JOB_TIMEOUT_SECONDS"),
        default=DEFAULT_STUDIO_JOB_TIMEOUT_SECONDS,
        error_message="Studio job timeout must be numeric.",
    )
    job_end_seconds = _parse_seconds_env(
        source.get("SC_NEUROCORE_STUDIO_JOB_END_SECONDS"),
        default=DEFAULT_STUDIO_JOB_END_SECONDS,
        error_message="Studio job end time must be numeric.",
    )
    try:
        job_max_artifact_bytes = (
            DEFAULT_STUDIO_JOB_MAX_ARTIFACT_BYTES
            if raw_job_max_artifact_bytes is None or not raw_job_max_artifact_bytes.strip()
            else int(raw_job_max_artifact_bytes)
        )
    except ValueError as exc:
        raise ValueError("Studio job artifact size limit must be an integer.") from exc
    try:
        eda_process_cpu_seconds = (
            DEFAULT_STUDIO_EDA_PROCESS_CPU_SECONDS
            if raw_eda_process_cpu_seconds is None or not raw_eda_process_cpu_seconds.strip()
            else float(raw_eda_process_cpu_seconds)
        )
    except ValueError as exc:
        raise ValueError("Studio EDA process CPU limit must be numeric.") from exc
    try:
        eda_process_memory_bytes = (
            DEFAULT_STUDIO_EDA_PROCESS_MEMORY_BYTES
            if raw_eda_process_memory_bytes is None or not raw_eda_process_memory_bytes.strip()
            else int(raw_eda_process_memory_bytes)
        )
    except ValueError as exc:
        raise ValueError("Studio EDA process memory limit must be an integer.") from exc
    max_sync_analysis_steps_per_simulation = _parse_int_env(
        raw_max_sync_analysis_steps_per_simulation,
        default=DEFAULT_STUDIO_MAX_SYNC_ANALYSIS_STEPS_PER_SIMULATION,
        error_message="Studio analysis steps-per-simulation budget must be an integer.",
    )
    max_sync_analysis_total_steps = _parse_int_env(
        raw_max_sync_analysis_total_steps,
        default=DEFAULT_STUDIO_MAX_SYNC_ANALYSIS_TOTAL_STEPS,
        error_message="Studio analysis total-steps budget must be an integer.",
    )
    max_sync_analysis_simulations = _parse_int_env(
        raw_max_sync_analysis_simulations,
        default=DEFAULT_STUDIO_MAX_SYNC_ANALYSIS_SIMULATIONS,
        error_message="Studio analysis simulation-count budget must be an integer.",
    )
    try:
        browser_session_ttl_seconds = (
            DEFAULT_STUDIO_BROWSER_SESSION_TTL_SECONDS
            if raw_browser_session_ttl_seconds is None
            or not raw_browser_session_ttl_seconds.strip()
            else float(raw_browser_session_ttl_seconds)
        )
    except ValueError as exc:
        raise ValueError("Studio browser session TTL must be numeric.") from exc
    try:
        browser_login_max_failures = (
            DEFAULT_STUDIO_BROWSER_LOGIN_MAX_FAILURES
            if raw_browser_login_max_failures is None or not raw_browser_login_max_failures.strip()
            else int(raw_browser_login_max_failures)
        )
    except ValueError as exc:
        raise ValueError("Studio browser login max failures must be an integer.") from exc
    try:
        browser_login_failure_window_seconds = (
            DEFAULT_STUDIO_BROWSER_LOGIN_FAILURE_WINDOW_SECONDS
            if raw_browser_login_failure_window_seconds is None
            or not raw_browser_login_failure_window_seconds.strip()
            else float(raw_browser_login_failure_window_seconds)
        )
    except ValueError as exc:
        raise ValueError("Studio browser login failure window must be numeric.") from exc
    try:
        browser_login_cooldown_seconds = (
            DEFAULT_STUDIO_BROWSER_LOGIN_COOLDOWN_SECONDS
            if raw_browser_login_cooldown_seconds is None
            or not raw_browser_login_cooldown_seconds.strip()
            else float(raw_browser_login_cooldown_seconds)
        )
    except ValueError as exc:
        raise ValueError("Studio browser login cooldown must be numeric.") from exc
    audit_log_path = (
        None
        if raw_audit_log_path is None or not raw_audit_log_path.strip()
        else raw_audit_log_path.strip()
    )
    try:
        audit_rotation_bytes = (
            None
            if raw_audit_rotation_bytes is None or not raw_audit_rotation_bytes.strip()
            else int(raw_audit_rotation_bytes)
        )
    except ValueError as exc:
        raise ValueError("Studio audit rotation byte limit must be an integer.") from exc
    try:
        audit_retained_files = (
            DEFAULT_STUDIO_AUDIT_RETAINED_FILES
            if raw_audit_retained_files is None or not raw_audit_retained_files.strip()
            else int(raw_audit_retained_files)
        )
    except ValueError as exc:
        raise ValueError("Studio retained audit file count must be an integer.") from exc
    raw_per_client_buckets = source.get("SC_NEUROCORE_STUDIO_BROWSER_LOGIN_MAX_BUCKETS_PER_CLIENT")
    try:
        browser_login_max_buckets_per_client = (
            None
            if raw_per_client_buckets is None or not raw_per_client_buckets.strip()
            else int(raw_per_client_buckets)
        )
    except ValueError as exc:
        raise ValueError("Studio browser login per-client bucket cap must be an integer.") from exc
    return StudioRuntimeSettings(
        browser_login_max_buckets=_parse_int_env(
            source.get("SC_NEUROCORE_STUDIO_BROWSER_LOGIN_MAX_BUCKETS"),
            default=1024,
            error_message="Studio browser login bucket cap must be an integer.",
        ),
        browser_login_max_buckets_per_client=browser_login_max_buckets_per_client,
        benchmark_databank_path=source.get("SC_NEUROCORE_STUDIO_BENCHMARK_DATABANK") or None,
        benchmark_max_bytes=_parse_int_env(
            source.get("SC_NEUROCORE_STUDIO_BENCHMARK_MAX_BYTES"),
            default=DEFAULT_DATABANK_MAX_BYTES,
            error_message="Studio benchmark byte budget must be an integer.",
        ),
        benchmark_max_records=_parse_int_env(
            source.get("SC_NEUROCORE_STUDIO_BENCHMARK_MAX_RECORDS"),
            default=DEFAULT_DATABANK_MAX_RECORDS,
            error_message="Studio benchmark record budget must be an integer.",
        ),
        evidence_max_input_bytes=parse_evidence_input_limit(
            source.get("SC_NEUROCORE_STUDIO_EVIDENCE_MAX_INPUT_BYTES")
        ),
        storage_mode=parse_storage_mode(source.get("SC_NEUROCORE_STUDIO_STORAGE_MODE")),
        storage_boundary=parse_storage_boundary(source.get("SC_NEUROCORE_STUDIO_STORAGE_BOUNDARY")),
        storage_launcher=parse_launcher_client(source.get("SC_NEUROCORE_STUDIO_STORAGE_LAUNCHER")),
        deployment_profile=deployment_profile,
        cors_allowed_origins=origins,
        websocket_allowed_origins=websocket_origins,
        allowed_hosts=hosts,
        max_request_body_bytes=max_request_body_bytes,
        enforce_route_policies=enforce_route_policies,
        identity_file_path=identity_file_path,
        allow_header_principal=allow_header_principal,
        job_root_path=job_root_path,
        job_default_timeout_seconds=job_default_timeout_seconds,
        job_end_seconds=job_end_seconds,
        job_max_artifact_bytes=job_max_artifact_bytes,
        recording_limits=recording_limits_from_environment(env),
        eda_process_cpu_seconds=eda_process_cpu_seconds,
        eda_process_memory_bytes=eda_process_memory_bytes,
        max_sync_analysis_steps_per_simulation=max_sync_analysis_steps_per_simulation,
        max_sync_analysis_total_steps=max_sync_analysis_total_steps,
        max_sync_analysis_simulations=max_sync_analysis_simulations,
        browser_session_ttl_seconds=browser_session_ttl_seconds,
        browser_max_sessions=_parse_int_env(
            source.get("SC_NEUROCORE_STUDIO_BROWSER_MAX_SESSIONS"),
            default=DEFAULT_STUDIO_BROWSER_MAX_SESSIONS,
            error_message="Studio browser max_sessions must be a positive integer.",
        ),
        browser_max_sessions_per_principal=_parse_int_env(
            source.get("SC_NEUROCORE_STUDIO_BROWSER_MAX_SESSIONS_PER_PRINCIPAL"),
            default=DEFAULT_STUDIO_BROWSER_MAX_SESSIONS_PER_PRINCIPAL,
            error_message="Studio browser max_sessions_per_principal must be a positive integer.",
        ),
        browser_login_max_failures=browser_login_max_failures,
        browser_login_failure_window_seconds=browser_login_failure_window_seconds,
        browser_login_cooldown_seconds=browser_login_cooldown_seconds,
        audit_log_path=audit_log_path,
        audit_rotation_bytes=audit_rotation_bytes,
        audit_retained_files=audit_retained_files,
    )


def _parse_deployment_profile(raw_value: str | None) -> StudioDeploymentProfile:
    if raw_value is None or not raw_value.strip():
        return "development"
    normalized = raw_value.strip().lower()
    if normalized == "development":
        return "development"
    if normalized == "production":
        return "production"
    raise ValueError("Studio deployment profile must be development or production.")


def _parse_int_env(
    raw_value: str | None,
    *,
    default: int,
    error_message: str,
) -> int:
    if raw_value is None or not raw_value.strip():
        return default
    try:
        return int(raw_value)
    except ValueError as exc:
        raise ValueError(error_message) from exc


def _parse_seconds_env(
    raw_value: str | None,
    *,
    default: float,
    error_message: str,
) -> float:
    """Return the number of seconds an environment variable states, or the default."""
    if raw_value is None or not raw_value.strip():
        return default
    try:
        return float(raw_value)
    except ValueError as exc:
        raise ValueError(error_message) from exc


def _parse_bool_env(
    raw_value: str | None,
    *,
    default: bool,
    error_message: str,
) -> bool:
    if raw_value is None or not raw_value.strip():
        return default
    normalized = raw_value.strip().lower()
    if normalized in ("0", "false", "no"):
        return False
    if normalized in ("1", "true", "yes"):
        return True
    raise ValueError(error_message)
