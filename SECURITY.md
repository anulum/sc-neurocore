# Security Policy

## Supported Versions

| Version | Supported          | Notes |
|---------|--------------------|-------|
| 4.3.x   | :white_check_mark: | Current release (Rust engine + Python bridge) |
| 4.2.x   | :x:                | Superseded by 4.3.0; upgrade within 4.x |
| 4.1.x   | :x:                | Superseded by 4.2.0; upgrade within 4.x |
| 4.0.x   | :x:                | Superseded by 4.1.0; upgrade within 4.x |
| 3.x     | :x:                | Support ended with 4.0.0; no backports |
| 2.2.x   | :x:                | Superseded (pure-Python legacy) |
| < 2.0   | :x:                | Pre-release / unreleased |

Only the latest `4.3.x` patch receives security fixes. Upgrade with:

```bash
pip install --upgrade sc-neurocore
```

## Reporting a Vulnerability

If you discover a security vulnerability in SC-NeuroCore, please report it
responsibly:

1. **GitHub Security Advisories** (preferred): [Report a vulnerability](https://github.com/anulum/sc-neurocore/security/advisories/new)
2. **Email:** protoscience@anulum.li — Subject: `[SECURITY] SC-NeuroCore — <brief description>`
3. **Do not** open a public GitHub issue for security vulnerabilities.

We will acknowledge receipt within 48 hours and aim to provide a fix within
7 days for critical issues.

## Security advisories

A confirmed vulnerability in our own code is published as a GitHub repository
security advisory when its fix is released. Each advisory carries:

- **Severity in CVSS v4.0:** the full vector and the base score (CVSS-B), and
  the threat-adjusted score (CVSS-BT) when exploitation is known.
- **An SSVC decision** on CISA's tree, with the four decision points it rests
  on (exploitation, automatable, technical impact, mission and well-being) and
  its outcome: Track, Track\*, Attend or Act.
- **The affected and fixed versions** as package URL version ranges for
  `pkg:pypi/sc-neurocore`, `pkg:pypi/sc-neurocore-engine` or
  `pkg:cargo/sc_neurocore_engine`, the names the release SBOMs use.

The fixing release also carries the advisory as a CSAF 2.0 document, from
`security/advisories/<version>/`. CSAF 2.0 has no fields for CVSS v4.0 and
SSVC, so the document states both in its notes.

Version 5.0.0 repairs these vulnerabilities. Our own review found them; nobody has
reported one of them to us, and we know of no use against a system.

| Advisory | Vulnerability | CVSS-B |
|---|---|---|
| [SC-NEUROCORE-SA-2026-001](security/advisories/5.0.0/sc-neurocore-sa-2026-001.json) | A crafted NIR file could read other files of the machine or exhaust its memory | 7.2 (High) |
| [SC-NEUROCORE-SA-2026-002](security/advisories/5.0.0/sc-neurocore-sa-2026-002.json) | Names in a NIR file could write lines of their own into the generated Verilog | 7.1 (High) |
| [SC-NEUROCORE-SA-2026-003](security/advisories/5.0.0/sc-neurocore-sa-2026-003.json) | A Studio account could take over a project whose owner record was lost | 6.1 (Medium) |
| [SC-NEUROCORE-SA-2026-004](security/advisories/5.0.0/sc-neurocore-sa-2026-004.json) | A Studio account named local could read projects without an owner | 2.3 (Low) |
| [SC-NEUROCORE-SA-2026-005](security/advisories/5.0.0/sc-neurocore-sa-2026-005.json) | Changing a Studio account removed the day on which it expires | 2.1 (Low) |
| [SC-NEUROCORE-SA-2026-006](security/advisories/5.0.0/sc-neurocore-sa-2026-006.json) | The audit log of the Studio broke under parallel requests and could miss a change of an account | 5.3 (Medium) |
| [SC-NEUROCORE-SA-2026-007](security/advisories/5.0.0/sc-neurocore-sa-2026-007.json) | The Studio page kept the work of a person after the sign-out | 2.4 (Low) |
| [SC-NEUROCORE-SA-2026-008](security/advisories/5.0.0/sc-neurocore-sa-2026-008.json) | Tenants of the hypervisor could reach the memory of each other | 7.3 (High) |
| [SC-NEUROCORE-SA-2026-009](security/advisories/5.0.0/sc-neurocore-sa-2026-009.json) | Noise that should protect data could be repeated, and the privacy budget of federated clients was counted too low | 7.1 (High) |
| [SC-NEUROCORE-SA-2026-010](security/advisories/5.0.0/sc-neurocore-sa-2026-010.json) | Commitments of federated clients were never compared and ZKPVerifier accepted every input | 7.1 (High) |
| [SC-NEUROCORE-SA-2026-011](security/advisories/5.0.0/sc-neurocore-sa-2026-011.json) | Importing the quantum cognition package put a folder outside the package first on the import path | 5.4 (Medium) |
| [SC-NEUROCORE-SA-2026-012](security/advisories/5.0.0/sc-neurocore-sa-2026-012.json) | One stored result could make the leaderboard of the Studio fail for everyone | 5.3 (Medium) |
| [SC-NEUROCORE-SA-2026-013](security/advisories/5.0.0/sc-neurocore-sa-2026-013.json) | Withdrawing the access of a Studio account could fail and leave its sessions open | 2.1 (Low) |

## Scope

The [threat model](docs/development/threat_model.md) names the assets, the attackers, each trust
boundary and the control that stands at it, with the risks that remain.

SC-NeuroCore is a neuromorphic computing simulation library. It does not handle
user authentication, financial data, or network services in its default
configuration. Security concerns are primarily:

- Malicious input files (JSON configs, NumPy `.npz`, ONNX models)
- Unsafe deserialisation (pickle, NumPy load)
- Numerical overflow / denial of service via pathological inputs
- Native code memory safety (Rust engine via PyO3)
- HDL generation safety (SystemVerilog emitter input validation)
- Supply chain integrity (dependency audit)

## Hardening Measures in Place

### Rust Engine Safety

The v3 Rust engine uses safe Rust by default. All `unsafe` blocks are limited
to SIMD intrinsics with documented invariants. PyO3 boundary types enforce
correct Python ↔ Rust conversions.

### Input Validation

- Pickle allowlist restricts deserialisation to known-safe classes
- Path traversal prevention on file I/O operations
- Array shape/dtype validation on all public API entry points

### Dependency Auditing

- **Rust:** `cargo audit` in CI
- **Python:** A small base install contract, declared in `pyproject.toml`
  and listed with its declared ranges in the committed `sbom.cdx.json`. No
  `pickle.load` of untrusted data in any production module.
- **SBOM/release artefacts:** run the offline audit locally with
  `python tools/supply_chain_audit.py`. Use `--strict` before releases to fail
  on SBOM metadata drift as well as hard errors such as un-hashed release
  requirements.

### Release provenance

- Both PyPI packages, `sc-neurocore` and `sc-neurocore-engine`, are uploaded
  through trusted publishing, and their files carry PyPI provenance
  attestations. For the engine this holds from the first release after
  4.0.0; its 4.0.0 files were uploaded with an API token and carry none.
- Releases tagged after 4.0.0 also attach a signed SLSA build provenance
  attestation (Sigstore, GitHub artifact attestations) to every GitHub
  Release file and to the release image on GHCR. Verify them with the
  GitHub CLI:

  ```bash
  gh attestation verify sc_neurocore-<version>.tar.gz -R anulum/sc-neurocore
  gh attestation verify oci://ghcr.io/anulum/sc-neurocore:<version> -R anulum/sc-neurocore
  ```

  From the first release after 4.3.0, the reusable `release-build.yml`
  workflow builds the GitHub Release files and signs their provenance with
  its own identity, which the calling release workflow cannot change (SLSA
  Build Level 3). Add the signer to the check:

  ```bash
  gh attestation verify sc_neurocore-<version>.tar.gz -R anulum/sc-neurocore \
    --signer-workflow anulum/sc-neurocore/.github/workflows/release-build.yml
  ```

### Signed container image

From the first release after 4.3.0, the release image is also signed with
cosign, without a key: the certificate names the workflow and the tag. The
registry holds the signature, the build provenance and the SPDX bill of
materials beside the image, and the workflow fails if one of them is missing.

```bash
cosign verify ghcr.io/anulum/sc-neurocore:<version> \
  --certificate-identity https://github.com/anulum/sc-neurocore/.github/workflows/docker.yml@refs/tags/v<version> \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
```

### Reproducible builds

From the first release after 4.3.0, a second machine builds the wheel and the
source archive of `sc-neurocore` again from the release commit. The release
stops if a byte differs. Each GitHub Release carries the record of this
comparison, `sc_neurocore-reproducibility.json`, and the signature of every
attachment, `sc_neurocore-provenance.sigstore.json`. The signature can be
checked from that file alone:

```bash
gh attestation verify sc_neurocore-<version>.tar.gz -R anulum/sc-neurocore \
  --bundle sc_neurocore-provenance.sigstore.json
```

To build the same files, check out the release tag and use Python 3.14.11 on
Ubuntu 24.04, because the compressed bytes depend on the zlib of the system:

```bash
(cd studio/frontend && npm ci && npm run build)
python -m pip install --require-hashes -r requirements/build.txt
SC_NEUROCORE_STUDIO_UI=required python tools/build_release_payload.py --output dist
```

The native wheels of `sc-neurocore-engine` are not rebuilt for comparison yet.

### SBOM and VEX documents

Each GitHub Release carries three CycloneDX SBOMs: the Python environment the
release wheels were accepted in (`sbom.json`), the Rust dependencies of the
engine (`sbom-engine-rust.json`) and the packages in the Studio user interface
(`sbom-studio-frontend.json`). Every package has its package URL.

From the first release after 4.3.0, `vex.cdx.json` states for every known
vulnerability of a listed component whether the release is affected. The
release build looks each component up in OSV. A known vulnerability ships only
with a reviewed analysis in `security/vex_analyses.json`; without one, the
build stops. An empty list means that OSV knew no vulnerability of any listed
component when the release was built.

### Lifecycle documents

From the first release after 4.3.0, each GitHub Release carries one lifecycle
document per published package in the Common Lifecycle Enumeration
(ECMA-428), named `<registry>-<package>-<version>-cle.json`. It states the
policy of the table above for machines: the release is supported, and support
of every earlier version ended when it was released.

## Known Limitations

- **Fuzzing covers every engine change, without kept corpora.** Four
  `cargo-fuzz` targets in `engine/fuzz/` (`parse_ir`, `roundtrip_ir`,
  `bitstream`, `csr_matrix`) run every Monday and on demand through
  `.github/workflows/fuzz.yml`. ClusterFuzzLite (`.github/workflows/cflite.yml`)
  builds them with AddressSanitizer and fuzzes those a pull request or a push to
  `main` affects for ten minutes, and every target for an hour each week; a crash
  fails that workflow. Corpora are not kept between runs, and the two older
  targets in `fuzz/` (`ir_parser`, `bitstream_ops`) are not run by any workflow. Python `hypothesis` fuzz suites (`tests/test_fuzz_*.py`)
  run with the test suite, and the Rust `proptest` suites
  (`engine/tests/prop_*.rs`) run with `cargo test` in the engine workflow on
  pushes and pull requests that touch the engine.
- **The `neuroml` extra installs PyTables, which runs code from a prepared file by
  default.** Reading an attribute of such an HDF5 file unpickles it
  ([CVE-2026-134019](https://osv.dev/vulnerability/GHSA-3r7g-mq96-7hhc)). PyTables
  3.12.0 of 2026-12-28, which the extra requires, can be told not to, but still
  unpickles by default, and its authors count every published version as affected,
  up to 3.12.0. The extra installs libNeuroML, and libNeuroML needs PyTables to
  read and write NeuroML in HDF5 form. SC-NeuroCore itself imports neither of them:
  its importer reads XML only. Do not open an HDF5 file from a source that you do
  not trust with libNeuroML, PyTables or `pandas.read_hdf` before you have set
  `tables.parameters.ALLOW_PICKLE = False` in the same process.
- **No third-party security audit.** The codebase has not been reviewed by an
  external security firm.
- **No CVE history.** Nobody has reported a vulnerability to us so far. Those in the
  [security advisories](#security-advisories) were found by our own review.

Contributions to improve security coverage (fuzzing harnesses, static analysis
integration, audit reports) are welcome.

## 2026-04-30 Hardening Status Update

The repository has Python property-based fuzz coverage for high-risk
structured inputs, including
bitstream/IR parsing, NIR import, model-zoo `.npz` inputs, chip-spec JSON,
optimiser evidence JSON, SCPN datastream JSON, Studio graph JSON,
equation-to-MLIR lowering, HDL-source lowering, and transfer-checkpoint inputs.

Current release-blocking security checks:

```bash
pytest tests/test_fuzz_*.py tests/test_hypothesis_fuzz_*.py -q
python tools/supply_chain_audit.py --strict
bandit -r src/sc_neurocore/ -c pyproject.toml -q
```

Remaining hardening work:

- Extend the `cargo-fuzz` targets beyond the IR parser, the printer round
  trip, the bitstream and the sparse matrix to the remaining native parsers and
  PyO3 boundary adapters, and keep their corpora between runs.
- Keep expanding Python Hypothesis coverage for malicious `.nir`, `.npz`, JSON,
  and pathological bitstream-length cases.
- Complete an external third-party security review before making audited
  security claims.
- No paid bug-bounty program is active yet. Until a scoped bounty is funded,
  coordinated disclosure through GitHub Security Advisories and the security
  email above is the official process.
