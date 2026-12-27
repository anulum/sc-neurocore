# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Self-hosted hub bundle generator

"""Offline-first Docker Compose bundle generation for local hub deployments."""

from __future__ import annotations

import ipaddress
import json
import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from sc_neurocore.model_zoo import (
    auditory_processing,
    brunel_balanced_network,
    central_pattern_generator,
    cortical_column,
    decision_making_circuit,
    dvs_gesture_classifier,
    mnist_classifier,
    shd_speech_classifier,
    visual_cortex_v1,
    working_memory_circuit,
)
from sc_neurocore.model_zoo.model_zoo import PluginRegistry
from sc_neurocore.model_zoo.pretrained import _REGISTRY as _PRETRAINED_REGISTRY
from sc_neurocore.studio.platform.settings import (
    STUDIO_SHUTDOWN_GRACE_SECONDS,
    StudioRuntimeSettings,
)

SCHEMA_VERSION = "sc-neurocore.self-hosted-hub.v1"

# Declared container tmpfs path, not a host tempfile.
_CONTAINER_TMPFS_PATH = "/tmp"  # nosec B108
# Explicit operator-selected all-interface bind is allowed and recorded.
_ALL_INTERFACES_IPV4 = "0.0.0.0"  # nosec B104

_NETWORK_BUILDERS = (
    mnist_classifier,
    dvs_gesture_classifier,
    shd_speech_classifier,
    brunel_balanced_network,
    cortical_column,
    central_pattern_generator,
    decision_making_circuit,
    working_memory_circuit,
    auditory_processing,
    visual_cortex_v1,
)


@dataclass(frozen=True)
class HubBundleConfig:
    """Configuration for a local self-hosted hub bundle."""

    bind_host: str = "127.0.0.1"
    studio_port: int = 8001
    image: str = "sc-neurocore-hub:local"
    offline: bool = True
    cache_dir: str = "cache"
    models_dir: str = "models"
    dependency_mirror_dirs: tuple[str, ...] = ("mirrors/wheelhouse", "mirrors/huggingface")
    benchmarks_dir: str = "benchmarks"
    compose_name: str = "docker-compose.yml"
    state_dir: str = "state"
    studio_deployment_profile: str = "production"
    identity_file: str | None = "studio-identities.json"

    def __post_init__(self) -> None:
        """Validate storage paths and the authenticated container listener contract."""
        if not self.bind_host:
            raise ValueError("bind_host must not be empty")
        _validate_bind_host(self.bind_host)
        if self.studio_deployment_profile != "production" or not self.identity_file:
            raise ValueError(
                "Hub Studio non-loopback container bind requires production settings and an identity store."
            )
        _validate_relative_path("state_dir", self.state_dir)
        _validate_relative_path("identity_file", self.identity_file)
        if PurePosixPath(self.identity_file).name != self.identity_file:
            raise ValueError("identity_file must be a file name inside state_dir")
        StudioRuntimeSettings(
            deployment_profile="production",
            enforce_route_policies=True,
            allow_header_principal=False,
            identity_file_path=f"/var/lib/sc-neurocore/studio/{self.identity_file}",
            audit_log_path="/var/lib/sc-neurocore/studio/audit/events.jsonl",
            job_root_path="/var/lib/sc-neurocore/studio/jobs",
        ).validate_bind_host(_ALL_INTERFACES_IPV4)
        if type(self.studio_port) is not int or not 1 <= self.studio_port <= 65535:
            raise ValueError("studio_port must be in the range 1..65535")
        if not self.image:
            raise ValueError("image must not be empty")
        if any(char.isspace() or ord(char) < 0x20 or ord(char) == 0x7F for char in self.image):
            raise ValueError("image must not contain whitespace or control characters")
        for label, value in (
            ("cache_dir", self.cache_dir),
            ("models_dir", self.models_dir),
            ("benchmarks_dir", self.benchmarks_dir),
            ("compose_name", self.compose_name),
        ):
            _validate_relative_path(label, value)
        if self.offline and not self.dependency_mirror_dirs:
            raise ValueError("offline mode requires at least one dependency_mirror_dirs entry")
        for value in self.dependency_mirror_dirs:
            _validate_relative_path("dependency_mirror_dirs", value)
        if PurePosixPath(self.compose_name).name != self.compose_name:
            raise ValueError("compose_name must be a file name, not a nested path")


def build_model_zoo_index() -> dict[str, Any]:
    """Build a deterministic model-zoo index for hub manifests."""
    registry = PluginRegistry.with_builtins()
    plugin_entries = []
    for name in registry.list_plugins():
        plugin = registry.get(name)
        if plugin is None:
            # Named invariant (owner rule 2026-12-21): the registry is made above and not
            # shared, and it lists exactly the names that it can return.
            continue  # pragma: no cover - named invariant
        meta = plugin.meta()
        plugin_entries.append(
            {
                "name": meta.name,
                "version": meta.version,
                "description": meta.description,
                "state_variables": list(meta.state_variables),
                "parameters": dict(sorted(meta.parameters.items())),
            }
        )

    network_entries = [
        {
            "name": builder.__name__,
            "kind": "network_config",
            "import_path": f"{builder.__module__}.{builder.__name__}",
        }
        for builder in _NETWORK_BUILDERS
    ]

    pretrained_entries = [
        {
            "name": name,
            "kind": "pretrained_weights",
            "weight_file": weight_file,
        }
        for name, (_, weight_file) in sorted(_PRETRAINED_REGISTRY.items())
    ]

    return {
        "schema_version": "sc-neurocore.model-zoo-index.v1",
        "plugins": plugin_entries,
        "network_configs": network_entries,
        "pretrained": pretrained_entries,
    }


def build_benchmark_plan(config: HubBundleConfig | None = None) -> dict[str, Any]:
    """Build the benchmark-runner plan included in the hub bundle."""
    cfg = config or HubBundleConfig()
    return {
        "schema_version": "sc-neurocore.hub-benchmark-plan.v1",
        "offline": cfg.offline,
        "runner": {
            "service": "benchmark-runner",
            "profile": "benchmark",
            "command": "python benchmarks/benchmark_suite.py --markdown",
            "results_dir": "/workspace/benchmarks/results",
        },
        "mounted_paths": {
            "benchmarks": f"./{cfg.benchmarks_dir}",
            "cache": f"./{cfg.cache_dir}",
        },
        "limitations": [
            "benchmark output depends on the host CPU and container runtime",
            "the benchmark profile is opt-in and is not started with the Studio service",
        ],
    }


def build_hub_manifest(config: HubBundleConfig | None = None) -> dict[str, Any]:
    """Build a deterministic manifest for a self-hosted hub bundle."""
    cfg = config or HubBundleConfig()
    return {
        "schema_version": SCHEMA_VERSION,
        "offline_default": cfg.offline,
        "services": {
            "studio": {
                "kind": "fastapi_studio",
                "url": f"http://{cfg.bind_host}:{cfg.studio_port}",
                "compose_service": "studio",
                "command": _studio_container_command(cfg),
                "healthcheck": f"http://127.0.0.1:{cfg.studio_port}/api/health",
                "writable_paths": [
                    "/var/lib/sc-neurocore/cache",
                    "/var/lib/sc-neurocore/studio",
                    _CONTAINER_TMPFS_PATH,
                ],
            },
            "benchmark_runner": {
                "kind": "opt_in_benchmark_runner",
                "compose_service": "benchmark-runner",
                "profile": "benchmark",
                "command": "python benchmarks/benchmark_suite.py --markdown",
                "writable_paths": [
                    "/workspace/benchmarks/results",
                    "/var/lib/sc-neurocore/cache",
                    _CONTAINER_TMPFS_PATH,
                ],
            },
        },
        "service_contracts": {
            "studio": {
                "readiness_endpoint": "/api/health",
                "serves": [
                    "visual SNN design studio API",
                    "local model catalogue",
                    "local simulation and code-generation endpoints",
                ],
                "does_not_provide": [
                    "remote model hosting",
                    "automatic container-image publishing",
                    "hardware or cloud job submission",
                ],
            },
            "benchmark_runner": {
                "activation": "docker compose --profile benchmark run --rm benchmark-runner",
                "serves": ["local benchmark-suite execution"],
                "does_not_provide": ["continuous benchmark daemon"],
            },
        },
        "storage": {
            "cache": cfg.cache_dir,
            "models": cfg.models_dir,
            "dependency_mirrors": list(cfg.dependency_mirror_dirs),
            "benchmark_results": f"{cfg.benchmarks_dir}/results",
            "studio_state": cfg.state_dir,
        },
        "artefacts": {
            "compose": cfg.compose_name,
            "env_example": ".env.example",
            "model_zoo_index": "model_zoo_index.json",
            "benchmark_plan": "benchmark_plan.json",
            "manifest": "hub_manifest.json",
        },
        "model_zoo": build_model_zoo_index(),
        "benchmark_plan": build_benchmark_plan(cfg),
        "network_policy": {
            "bind_host": cfg.bind_host,
            "ingress_scope": _ingress_scope(cfg.bind_host),
            "external_egress_required": False,
            "offline_environment": _offline_environment(cfg),
            "air_gapped_contract": {
                "requires_local_dependency_mirrors": cfg.offline,
                "dependency_mirror_dirs": list(cfg.dependency_mirror_dirs),
            },
        },
        "container_hardening": {
            "non_root_runtime_user": True,
            "read_only_root_filesystem": True,
            "no_new_privileges": True,
            "tmpfs_paths": [
                _CONTAINER_TMPFS_PATH,
            ],
            "restart_policy": "unless-stopped",
        },
        "limitations": [
            "bundle generation does not build or publish a container image",
            "Studio availability depends on installing the package with the studio extra",
            "benchmark results are generated only when the benchmark profile is run",
        ],
    }


def write_hub_bundle(
    output_dir: str | Path, config: HubBundleConfig | None = None
) -> dict[str, Path]:
    """Write a local Docker Compose hub bundle and return generated paths."""
    cfg = config or HubBundleConfig()
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    for rel in (
        cfg.cache_dir,
        cfg.models_dir,
        cfg.benchmarks_dir,
        cfg.state_dir,
        f"{cfg.benchmarks_dir}/results",
        *cfg.dependency_mirror_dirs,
    ):
        (root / rel).mkdir(parents=True, exist_ok=True)

    paths = {
        "compose": root / cfg.compose_name,
        "env_example": root / ".env.example",
        "manifest": root / "hub_manifest.json",
        "model_zoo_index": root / "model_zoo_index.json",
        "benchmark_plan": root / "benchmark_plan.json",
        "readme": root / "README.md",
    }
    manifest = build_hub_manifest(cfg)
    paths["compose"].write_text(_compose_yaml(cfg, _relative_repo_context(root)), encoding="utf-8")
    paths["env_example"].write_text(_env_example(cfg), encoding="utf-8")
    paths["manifest"].write_text(_json(manifest), encoding="utf-8")
    paths["model_zoo_index"].write_text(_json(manifest["model_zoo"]), encoding="utf-8")
    paths["benchmark_plan"].write_text(_json(manifest["benchmark_plan"]), encoding="utf-8")
    paths["readme"].write_text(_readme(cfg), encoding="utf-8")
    return paths


def _compose_yaml(config: HubBundleConfig, repo_context: str) -> str:
    offline = _offline_environment(config)
    hosts = ["127.0.0.1", "localhost"]
    if config.bind_host not in {_ALL_INTERFACES_IPV4, "::", *hosts}:
        hosts.append(config.bind_host)
    origins = ",".join(f"http://{host}:{config.studio_port}" for host in hosts if ":" not in host)
    return f"""# SPDX-License-Identifier: AGPL-3.0-or-later
name: sc-neurocore-hub

x-hub-build: &hub-build
  context: {repo_context}
  dockerfile: deploy/Dockerfile
  args:
    INSTALL_EXTRAS: studio,nir

x-hub-env: &hub-env
  SC_NEUROCORE_HUB_OFFLINE: "{offline["SC_NEUROCORE_HUB_OFFLINE"]}"
  HF_HUB_OFFLINE: "{offline["HF_HUB_OFFLINE"]}"
  TRANSFORMERS_OFFLINE: "{offline["TRANSFORMERS_OFFLINE"]}"
  SC_NEUROCORE_CACHE_DIR: /var/lib/sc-neurocore/cache
  SC_NEUROCORE_MODELS_DIR: /var/lib/sc-neurocore/models

services:
  studio:
    build: *hub-build
    image: {config.image}
    pull_policy: never
    command: {_studio_container_command(config)}
    environment:
      <<: *hub-env
      SC_NEUROCORE_STUDIO_DEPLOYMENT_PROFILE: production
      SC_NEUROCORE_STUDIO_ENFORCE_ROUTE_POLICIES: "true"
      SC_NEUROCORE_STUDIO_ALLOW_HEADER_PRINCIPAL: "false"
      SC_NEUROCORE_STUDIO_IDENTITY_FILE: /var/lib/sc-neurocore/studio/{config.identity_file}
      SC_NEUROCORE_STUDIO_AUDIT_LOG_PATH: /var/lib/sc-neurocore/studio/audit/events.jsonl
      SC_NEUROCORE_STUDIO_AUDIT_ROTATION_BYTES: "104857600"
      SC_NEUROCORE_STUDIO_AUDIT_RETAINED_FILES: "14"
      SC_NEUROCORE_STUDIO_JOB_ROOT: /var/lib/sc-neurocore/studio/jobs
      SC_NEUROCORE_STUDIO_BENCHMARK_DATABANK: /var/lib/sc-neurocore/studio/contributions.jsonl
      SC_NEUROCORE_STUDIO_ALLOWED_HOSTS: "{",".join(hosts)}"
      SC_NEUROCORE_STUDIO_CORS_ORIGINS: "{origins}"
      SC_NEUROCORE_STUDIO_WEBSOCKET_ALLOWED_ORIGINS: "{origins}"
    ports:
      - "{config.bind_host}:{config.studio_port}:{config.studio_port}"
    volumes:
      - ./{config.cache_dir}:/var/lib/sc-neurocore/cache:rw
      - ./{config.models_dir}:/var/lib/sc-neurocore/models:ro
      - ./{config.state_dir}:/var/lib/sc-neurocore/studio:rw
    read_only: true
    tmpfs:
      - /tmp
    security_opt:
      - no-new-privileges:true
    healthcheck:
      test:
        - CMD
        - python
        - -c
        - "import urllib.request; urllib.request.urlopen('http://127.0.0.1:{config.studio_port}/api/health', timeout=2).read()"
      interval: 30s
      timeout: 5s
      retries: 5
      start_period: 20s
    restart: unless-stopped
    networks:
      - neurocore-hub

  benchmark-runner:
    profiles:
      - benchmark
    build: *hub-build
    image: {config.image}
    pull_policy: never
    command: python benchmarks/benchmark_suite.py --markdown
    environment: *hub-env
    working_dir: /workspace
    volumes:
      - {repo_context}:/workspace:ro
      - ./{config.benchmarks_dir}/results:/workspace/benchmarks/results:rw
      - ./{config.cache_dir}:/var/lib/sc-neurocore/cache:rw
    read_only: true
    tmpfs:
      - /tmp
    security_opt:
      - no-new-privileges:true
    networks:
      - neurocore-hub

networks:
  neurocore-hub:
    driver: bridge
"""


def _env_example(config: HubBundleConfig) -> str:
    offline = _offline_environment(config)
    return "\n".join(
        [
            "# SPDX-License-Identifier: AGPL-3.0-or-later",
            f"SC_NEUROCORE_HUB_BIND={config.bind_host}",
            f"SC_NEUROCORE_HUB_PORT={config.studio_port}",
            f"SC_NEUROCORE_HUB_IMAGE={config.image}",
            f"SC_NEUROCORE_HUB_OFFLINE={offline['SC_NEUROCORE_HUB_OFFLINE']}",
            f"HF_HUB_OFFLINE={offline['HF_HUB_OFFLINE']}",
            f"TRANSFORMERS_OFFLINE={offline['TRANSFORMERS_OFFLINE']}",
            "SC_NEUROCORE_CACHE_DIR=./cache",
            "SC_NEUROCORE_MODELS_DIR=./models",
            "",
        ]
    )


def _readme(config: HubBundleConfig) -> str:
    return f"""# SC-NeuroCore Self-Hosted Hub

This bundle starts the local Studio service and provides an opt-in benchmark
runner profile. It is offline-first: cache and model directories are mounted
locally, and no telemetry egress is required by the generated configuration.

## Start Studio

Provision the identity store before starting the container. Its state directory
must be private and owned by the account used inside the container. Follow the
Studio administrator guide for browser-user provisioning; use a browser
principal distinct from the service account. Offline CLI changes require an API restart.

```bash
chmod 700 {config.state_dir}
sc-neurocore studio-bootstrap-admin --identity-file {config.state_dir}/{config.identity_file}
docker compose up studio
```

Studio binds to `http://{config.bind_host}:{config.studio_port}`.
The container listener uses the production identity settings even when the
published host port is loopback. Missing or inconsistent identity settings
refuse startup. LAN exposure, TLS and shared multi-process operation require
their own reviewed operating contract.

## Run Benchmarks

```bash
docker compose --profile benchmark run --rm benchmark-runner
```

Benchmark output is written under `{config.benchmarks_dir}/results/`.

## Local Storage

- `{config.cache_dir}/` stores reusable local artefacts.
- `{config.models_dir}/` stores user-provided model files.
- `model_zoo_index.json` lists built-in model-zoo entries included in this
  source checkout.
"""


def _offline_environment(config: HubBundleConfig) -> dict[str, str]:
    value = "1" if config.offline else "0"
    return {
        "SC_NEUROCORE_HUB_OFFLINE": value,
        "HF_HUB_OFFLINE": value,
        "TRANSFORMERS_OFFLINE": value,
    }


def _studio_container_command(config: HubBundleConfig) -> str:
    return (
        "python -m uvicorn sc_neurocore.studio.app:create_app "
        f"--factory --host 0.0.0.0 --port {config.studio_port} "
        f"--timeout-graceful-shutdown {STUDIO_SHUTDOWN_GRACE_SECONDS}"
    )


def _ingress_scope(bind_host: str) -> str:
    if bind_host in {"localhost", "127.0.0.1", "::1"}:
        return "loopback"
    try:
        address = ipaddress.ip_address(bind_host)
    except ValueError:
        return "operator_selected_hostname"
    if address.is_loopback:
        return "loopback"
    if address.is_unspecified:
        return "all_interfaces"
    if address.is_private:
        return "private_network"
    return "public_or_routable"


def _json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _relative_repo_context(output_dir: Path) -> str:
    return os.path.relpath(_repo_root(), output_dir.resolve())


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _validate_relative_path(label: str, value: str) -> None:
    path = PurePosixPath(value)
    if (
        not value
        or ":" in value
        or any(ord(char) < 0x20 or ord(char) == 0x7F for char in value)
        or path.is_absolute()
        or ".." in path.parts
    ):
        raise ValueError(
            f"{label} must be a non-empty relative path without '..', ':' or control characters"
        )


def _validate_bind_host(value: str) -> None:
    if any(char.isspace() for char in value):
        raise ValueError("bind_host must not contain whitespace")
    if "/" in value:
        raise ValueError("bind_host must be a host name or IP address, not a CIDR")
    if value in {"localhost", _ALL_INTERFACES_IPV4, "::", "::1"}:
        return
    try:
        ipaddress.ip_address(value)
    except ValueError:
        if not all(part and part.replace("-", "").isalnum() for part in value.split(".")):
            raise ValueError("bind_host must be a valid host name or IP address") from None
