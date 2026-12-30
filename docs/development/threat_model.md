<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — threat model
-->

# Threat model

This page names what SC-NeuroCore protects, who could attack it, where the trust boundaries lie,
and what stands at each boundary today. Every control it lists is a file of this repository;
`tests/test_tools/test_threat_model.py` holds each cited path to the tree, so the page cannot
name a control that is gone. Reports follow [SECURITY.md](https://github.com/anulum/sc-neurocore/blob/main/SECURITY.md).

The method is STRIDE per boundary: **S**poofing, **T**ampering, **R**epudiation, **I**nformation
disclosure, **D**enial of service, **E**levation of privilege. It is reviewed with every minor
release and whenever a boundary changes.

## What is protected

| Asset | Why it matters |
|---|---|
| The researcher's machine and account | The package, its native extensions and Studio run with the user's rights. |
| Studio workspaces, experiments, recordings and local accounts | They hold unpublished research and the credentials of the people who use Studio. |
| Model files and checkpoints a user loads | A crafted file must not run code. |
| Generated HDL and compiled artefacts | A tampered netlist reaches hardware. |
| The published packages and their provenance | Every downstream user installs them. |
| The training data of each participant in a federated round | It never leaves the participant, but the update it sends can reveal something about it. |

## Who could attack

- **A crafted input:** a model, checkpoint, NIR graph, ONNX file, JSON configuration or IR text
  from an untrusted source, opened by a legitimate user.
- **Another local user or process** on a shared machine, reaching a Studio port or a file.
- **A network peer,** when an operator exposes a Studio or service port beyond loopback.
- **The supply chain:** a compromised dependency, GitHub Action or build step.
- **A participant or the server of a federated round:** a client that sends another update than it
  committed to, or a server that reads the updates it receives.

The project does not defend against an attacker who already runs code as the user.

## Trust boundaries and controls

### 1. Untrusted files and data the package reads

| Threat | Control |
|---|---|
| T, E: a checkpoint that executes code when loaded | `src/sc_neurocore/security/checkpoint_loading.py` validates the file's digest first. It then reads a Safetensors file, which holds no code, or loads an older PyTorch file with `torch.load(..., weights_only=True)`. The legacy metadata path that still needs `weights_only=False` is reachable only for digests on an allow-list. |
| T, D: a malformed IR text, model or bitstream | The engine's parsers are fuzzed: `engine/fuzz/` holds the `parse_ir`, `roundtrip_ir`, `bitstream` and `csr_matrix` targets, run weekly by `.github/workflows/fuzz.yml` and on every engine change by `.github/workflows/cflite.yml`. |
| T: XML configuration and NeuroML input | `defusedxml` is a base dependency (`pyproject.toml`), used instead of the standard XML parsers. |
| D: pathological numeric input | Public entry points validate shapes, dtypes and finiteness; property-based tests (`hypothesis`) exercise them. |

**Residual risk:** the legacy checkpoint path still unpickles allow-listed files of the older
format. No weight file of this repository needs it; retiring it is planned.

### 2. Studio's HTTP and WebSocket server

| Threat | Control |
|---|---|
| S: an unauthenticated request | `src/sc_neurocore/studio/api/security.py` enforces identity and route policy on every HTTP and WebSocket request. Bearer tokens are stored only as SHA-256 digests, and the bootstrap file is written with `0600` permissions (`docs/studio/admin-identity.md`). |
| S, T: a request from another site (CSRF, DNS rebinding) | `src/sc_neurocore/studio/api/security.py` installs `TrustedHostMiddleware` and an explicit `CORSMiddleware` origin list. Cleartext WebSockets are accepted only from loopback origins. |
| I: exposure to the network | The desktop runtime binds `127.0.0.1` only (`src/sc_neurocore/studio/desktop/runtime.py`), and the shipped deployment profiles allow loopback hosts only (`src/sc_neurocore/studio/platform/deployment_profiles.py`). |
| R: an action no one can attribute | Authenticated actions are appended to the audit sink with their principal; when the append fails, the request is answered `503 audit_append_failed` instead of proceeding unaudited (`src/sc_neurocore/studio/api/security.py`). |
| D: oversized WebSocket credentials | Bearer tokens over a fixed length are refused before they are parsed. |

**Residual risk:** an operator who binds Studio beyond loopback must supply TLS and a reverse proxy;
the supported lab configuration is one operator on loopback.

### 3. Native code

| Threat | Control |
|---|---|
| T, E: memory unsafety in Rust | The engine builds with a pinned toolchain (`engine/rust-toolchain.toml`) and Clippy at `-D warnings`; its fuzz targets run under AddressSanitizer in ClusterFuzzLite. Crates whose own code needs no unsafe code forbid it (`tools/rustdoc_symbols/src/main.rs`, `crates/spike_stats_core/src/lib.rs`). |
| T: Go, Mojo and Julia backends | Shared libraries are loaded only from paths inside the package (for example `src/sc_neurocore/accel/coba_lif.py`), never from a search path; their parity with the Python reference is tested per backend. |

**Residual risk:** unsafe blocks in the engine and the native backends are not all documented with
a safety argument yet; documenting them and checking them under Miri is planned.

### 4. Generated hardware

| Threat | Control |
|---|---|
| T: an identifier or literal that changes the emitted Verilog | Names that reach generated HDL are validated by the public library API and refused when invalid (`docs/studio/hdl-identifiers.md`); generated designs are checked by synthesis and formal workflows (`.github/workflows/yosys-synth.yml`, `.github/workflows/hdl-toolchain.yml`). |

### 5. Supply chain and release

| Threat | Control |
|---|---|
| T: a changed dependency | Every Python install in CI uses hash-locked `requirements/*.txt`, except the tests with Meep, whose Python comes from the locked `tools/meep/pixi.lock`; Rust builds use `--locked`. `.github/workflows/dependency-audit.yml` audits every lock, and `.github/workflows/change-review.yml` reviews the dependencies each change adds. |
| T: a compromised GitHub Action or runner step | Every third-party action is pinned by commit; every job starts with Harden-Runner in egress audit mode; OpenSSF Scorecard runs on every push to main (`.github/workflows/scorecard.yml`). |
| S, T: a forged release | PyPI receives the packages through trusted publishing with provenance attestations (`.github/workflows/publish.yml`); each GitHub Release attachment carries a signed SLSA build provenance attestation, signed by the reusable `.github/workflows/release-build.yml` that `release.yml` calls. |
| I: leaked secrets | Gitleaks, Semgrep, OSV-Scanner, Trivy, cargo-audit, cargo-deny, pip-audit and Bandit run in `.github/workflows/security-scanners.yml` and the release security sweep; checkouts do not persist credentials. |

**Residual risk:** the GitHub Release files and the PyPI files come from two separate builds that are
not byte-identical; a reproducible build is planned.

### 6. Federated learning between clients and their server

The clients and the server run in one process here; whoever puts a network between them has to
authenticate and encrypt it.

| Threat | Control |
|---|---|
| I: the server learns about a participant's data from its update | Each bit is flipped at random before it is sent, and a round that would pass the privacy target does not start (`src/sc_neurocore/federated/federated_sc.py`). The bound needs a clipping norm and an unpredictable generator for each client; `docs/api/federated.md` states both conditions. |
| T: an update that differs from the one a client committed to | The round checks every update against its SHA-256 commitment, which covers the values, their type and their arrangement (`src/sc_neurocore/security/commitment.py`), and stops when one does not match. |
| T: one client that moves the common range of the others | With a clipping norm the range is fixed before the round, and no client can stretch it. Without one it follows from the updates of all clients. |
| R: a stopped round that nobody can trace | The audit log records every round that ran, with its cost and the clients it refused. |

**Residual risk:** a commitment does not show that a client computed its update honestly. The majority
limits what a single client can change and does not withstand a majority of dishonest ones. The server
sees the noisy update of each client: there is no secure aggregation.

## Out of scope

- An attacker with code execution as the user, or with physical access to the machine.
- Side channels of the host CPU or GPU.
- The security of third-party simulators and EDA tools the user installs.
