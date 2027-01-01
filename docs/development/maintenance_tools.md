<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — Maintenance tools
-->

# Maintenance Tools

This page records repository maintenance tools that produce audit evidence but
do not change runtime behaviour. Each tool emits timestamped artefacts where
possible, so historical audits remain reproducible.

## 2026-04-30 Tooling Baseline

### Compiler HDL e2e workflow

The `Compiler HDL E2E` workflow runs the `tests/e2e/` corpus for pull requests
that touch the compiler package, HDL generator package, e2e tests, or the
workflow itself. The lane is intentionally path-filtered and PR-only so compiler
or HDL generator changes get full cross-surface integration coverage without
duplicating the whole default CI matrix.

Run the same selector locally after changing `src/sc_neurocore/compiler/`,
`src/sc_neurocore/hdl_gen/`, or `tests/e2e/`:

```bash
PYTHONPATH=src:. python -m pytest tests/e2e/ -m e2e -q
```

The workflow contract is covered by:

```bash
PYTHONPATH=src:. python -m pytest tests/test_tools/test_compiler_e2e_workflow_contract.py -q
```

### Test inventory audit

`tools/test_inventory_audit.py` compares tracked `test_*.py` files with a
pytest collect-only transcript. The monthly
[Audit Cadence](audit_cadence.md) workflow uses it to detect test-inventory
drift without running the full suite outside the normal CI matrix.

Run it locally after adding, moving, or optional-gating test files:

```bash
PYTHONPATH=src:. python -m pytest tests/ --collect-only -q | tee audit-collect-only.txt
python tools/test_inventory_audit.py \
  --repo . \
  --collect-output audit-collect-only.txt \
  --output audit-inventory.json
```

Tracked files absent from base collection must declare a module-level
`pytest.importorskip(...)`, an explicit
`pytest.skip(..., allow_module_level=True)` guarded by
`importlib.util.find_spec("dependency") is None`, or the standard `__test__ = False`
marker for a compatibility or shared-support module. The JSON records each
classification; any unexplained uncollected tracked test file is a failure.

Missing-reference guards may combine the absence check with stricter conditions
using `and`. Broader `or` guards, installed-module checks and function-only skips
do not explain an uncollected module. Required TorchHD reference jobs still fail
when the reference is missing or broken.

### SNN memory-discipline audit

`tools/snn_memory_discipline_audit.py` audits SC-NeuroCore SNN stimulus
producers and emitted JSON records against the fleet memory-write schema from
`BROADCAST_2026-06-29_memory_write_discipline.md`. It discovers tracked Python
writer functions, validates every `*.json` stimulus file in the selected
directory, and reports noncanonical keys, uncontrolled actor roles, missing
timestamps, missing entities, and empty provenance.

Run the audit against the shared SC-NeuroCore stimulus directory:

```bash
python tools/snn_memory_discipline_audit.py \
  --repo . \
  --stimulus-dir "$SC_NEUROCORE_GOTM_ROOT/04_ARCANE_SAPIENCE/snn_stimuli/SC-NEUROCORE" \
  --output docs/internal/snn_memory_discipline_audit.json
```

Use `--repair` only for schema-only normalisation of legacy records. The repair
path preserves factual content by moving legacy `summary`, `commit`,
`todo_rows_closed`, and `evidence` fields into canonical `content` and
`source_ref` fields; it does not delete stimulus files.

### Source file headers

`tools/spdx_header_audit.py` checks that every tracked source and configuration
file starts with the seven-line header. The seventh line is the title of the
file and says in a few words what the file is. The check fails for a missing
header and for the placeholder `Source/config provenance header`:

```bash
python tools/spdx_header_audit.py --check
python tools/spdx_header_audit.py --add scripts/generate_docs.py "Generator of the Markdown API reference"
```

Files whose digest is held by a measurement, a receipt or a saved experiment
keep the placeholder until they change for another reason, because a new title
alone would make that record stale. `HELD_PLACEHOLDER_PATHS` names them. Remove
a file from it in the change that gives the file its title. The descriptors in
`neurons/model_descriptors` get their header from their generator. A Python file
that `docs/docstring_policy.toml` does not list yet may keep the placeholder as
well: it gets its title in the change that describes its public names and
enrols it.

### Systematic audit rerun

`tests/test_tools/test_systematic_audit_rerun_contract.py` keeps the concrete
findings of an internal audit of 2026-07-04 tied to repeatable repository checks. It verifies the `.env`, root `TODO`, and
`docs/internal/TODO.md` ignore rules, confirms that the internal TODO exists in
the ignored location, reruns the direct-header SPDX audit, and reruns the
SC-NeuroCore SNN memory-discipline audit against the shared stimulus directory.

Run it after touching `.gitignore`, `docs/internal/TODO.md`,
`tools/spdx_header_audit.py`, `tools/snn_memory_discipline_audit.py`, or the
SC-NeuroCore SNN stimulus directory:

```bash
PYTHONPATH=src:. python -m pytest tests/test_tools/test_systematic_audit_rerun_contract.py -q
PYTHONPATH=src:. python tools/spdx_header_audit.py --check
PYTHONPATH=src:. python tools/snn_memory_discipline_audit.py \
  --repo . \
  --stimulus-dir "$SC_NEUROCORE_GOTM_ROOT/04_ARCANE_SAPIENCE/snn_stimuli/SC-NEUROCORE" \
  --output docs/internal/snn_memory_discipline_audit.json
```

### Model documentation audit

`tools/audit_model_docs.py` inventories primary neuron model modules, canonical
model descriptors (`src/sc_neurocore/neurons/model_descriptors/*.toml`),
documentation pages, recursive AST-verified tests, and benchmark artefacts.
Classless re-export and compatibility-alias modules are reported separately
under `reexport_modules` rather than inflating `source_models`, and
non-primary model documentation pages (retained SC companions, re-export alias
pages, secondary model pages, and Rust-native engine models) are classified
separately from genuinely unmapped `orphan_doc_pages`. It is a triage tool, not
a scientific approval gate: model equations, references, biological
interpretation, and numerical fidelity still require human review before
promotion.

Run the current audit (omitting `--timestamp` uses the current UTC clock):

```bash
python tools/audit_model_docs.py \
  --repo . \
  --out-dir docs/internal
```

Use `--check` only when the repository is expected to have every source model
at `PASS`. During debt burn-down, the generated JSON and Markdown manifests are
the authoritative queue for batching missing tests, benchmark artefacts, and
append-only documentation evidence.

Create a focused review batch without rewriting any model pages:

```bash
python tools/audit_model_docs.py \
  --repo . \
  --out-dir docs/internal \
  --timestamp "$(date -u +%Y-%m-%dT%H%M%SZ)" \
  --batch-status NEEDS_TEST \
  --batch-limit 25
```

Use `--batch-status NEEDS_BENCHMARK` for benchmark-artefact work and
`--batch-status NEEDS_DOC_EVIDENCE` for append-only page evidence work. Treat
these batch files as work queues derived from the full manifest, not as
replacement status records.

Narrow a batch to a specific evidence gap with `--batch-missing`:

```bash
python tools/audit_model_docs.py \
  --repo . \
  --out-dir docs/internal \
  --timestamp "$(date -u +%Y-%m-%dT%H%M%SZ)" \
  --batch-missing has_source_link \
  --batch-limit 25
```

Repeat `--batch-missing` to require multiple missing rubric keys. This is useful
for mechanical cleanup passes, such as source-link evidence, while preserving
the human-review gate for equations and biological interpretation.

### Strict typing and docstring policy

`BROADCAST_2026-06-17_strict_typing_and_docstring_enforcement.md` is enforced
through two committed gates:

- `mypy --strict src/sc_neurocore/` is configured in `pyproject.toml`, run in
  CI, and included in `tools/preflight.py`. The same job checks the Python
  package of the engine in `bridge/`, against the type stub of the compiled module.
- `pytest tests/test_public_docstring_policy.py -q` validates the audited
  public Python files listed in `docs/docstring_policy.toml`.

The required `python -m tools.docstring_policy_guard` command preserves the
original Git policy cohort and documentation floor. Every Python file added or
modified in the Git index must be enrolled, including tests, tools and source
roots outside the main package. Untracked files enter the check when staged. Removing a
file while lowering its declared count, reducing the minimum length or adding
missing-symbol allowances fails the guard. An enrolled file's row may leave the
policy only in the commit that deletes the file from the index; a file deleted
only in the working tree still counts as present, and a rename is a deletion of
the old path and an addition of the new one, which must be enrolled. Policy
sources must exist inside the repository.

The guard reads the staged source for each changed file. It checks the module,
public classes, their direct public methods and public functions, including
asynchronous definitions. Overload signatures share the implementation's
docstring. The guard reports a file and declaration when the docstring is
missing or too short after trimming. Adding or changing a policy entry also
checks the source it names. Raising the minimum checks every enrolled file.
The guard then sends those same staged bytes to Ruff for the NumPy rules
below. An edit left unstaged cannot repair the staged source.

Locally the baseline is committed `HEAD`, or the commit named by `--since REV`
or by the `SC_NEUROCORE_POLICY_BASELINE` variable. The variable reaches every
check that reads this baseline, including the Go and Rust documentation
ratchets below. The preflight passes the merge base of `HEAD` with the branch
it pushes to, as `--since` to the guard and as the variable to the hooks it
runs, so a push is checked over the same commits as the hosted push event; CI
refuses both. GitHub Actions uses the push event's
original `before` commit or the pull request's `base.sha`; manual runs use the
current commit's first parent. The checkout must match the triggering commit.
Missing history, unavailable native Git or malformed event inputs fail the
guard. New-ref pushes without an established original baseline need an explicit
baseline migration before qualification. With the pre-commit hooks installed
(`pre-commit install`), the guard runs on every commit; the preflight runs it over
the whole push range; the CI lint job and the public policy tests run the same
guard.

The docstring policy uses Ruff `D` rules with the NumPy-convention pydocstyle
setting, an isolated configuration and disabled inline suppressions. The
maintained file list grows package-by-package as public surfaces
are audited. Add a file to `docs/docstring_policy.toml` only after its public
module, class, function, method, and property docstrings have been reviewed for
accuracy. Keep the scoped policy passing until `D` can be promoted to the global
Ruff select.

Run the gate after touching policy-listed files, public docstrings, Mypy
configuration, or CI/preflight quality commands:

```bash
PYTHONPATH=src:. python -m mypy --strict src/sc_neurocore/
python -m tools.docstring_policy_guard
PYTHONPATH=src:. python -m pytest tests/test_public_docstring_policy.py -q
PYTHONPATH=src:. python -m pytest tests/test_tools/test_strict_typing_docstring_policy.py -q
```

### Engine requirements of binding tests

The `engine-gate-inventory` hook compares tracked Python test modules under
`tests/` with `GUARDED_BINDING_FILES` in `tests/engine_gate_inventory.py`.
Run `python -m tests.engine_gate_inventory` at the repository root to check
the index. The command parses test sources without importing the engine or
running pytest. It also runs on commits that only delete files.

An unconditional call to the maintained `require_engine` at module level
counts, either on its own or as the value of an assignment. Calls inside a
function or a conditional do not count. Check the listed differences before
editing the inventory. Restore an accidentally removed gate. For an intended
change, update the paths and `EXPECTED_BINDINGS` together. The tests in
`tests/test_engine_requirement_gate.py` also check that the gate runs before
any import that needs it.

### Go documentation measurement

`python -m tools.go_doc_ratchet` compares tracked and nonignored untracked Go
with its original Git ceiling and individual declaration allowances. Native
Git, Go and parser failures stop the check. The
submitted paths must be unique relative Go paths without control characters,
leading or trailing whitespace, traversal or symbolic links. This prevents the
parser's line-delimited input from substituting a different file. Its summary
must match the submitted file count, schema and finding totals. Protocol v3
includes all retained exported identities and SHA-256 of the exact bytes passed to the parser and distinguishes
methods by receiver. A documented old case cannot excuse a new undocumented
case with the same aggregate count. Original undocumented declarations must
remain; deleting them does not repay documentation debt.

The one way out is `tools/withdrawn_sources.toml`, for Go and Rust alike. It names each
native source whose removal the project owner decided, with the date and the reason. The
checks let such a file go together with its undocumented items. They refuse a register that
names a file which is still there, and a test holds the list to the decisions.

The measured source files, parser and present root Go module/workspace files
are hashed before and after measurement. The Git-discovered cohort and native Go
version must also remain unchanged. The documentation report and `--update`
records include this source manifest and its SHA-256 alongside the exact argv.
The legacy outer `source_sha256` field remains a Git revision; the nested
`measurement.source_sha256` binds observed file bytes. External compiler and
standard-library bytes are outside this capsule. The ratchet independently
parses the original Git sources selected by local HEAD (or
`SC_NEUROCORE_POLICY_BASELINE`) or the actual CI event
and refuses cohort removal, scalar inflation and new individual debt. An
aggregate ceiling is an upper bound: when a commit documents an item without
lowering it, the next one is held to the cases measured in that commit. A
record with individual cases has to match the measurement exactly. Historical
source images use the compiler release recorded in their immutable ceiling,
including a version recheck, while current source uses the CI toolchain. Updating
the current compiler therefore retains reproducible original debt evidence. A private
`--update` migrates the allowance to ceiling protocol v2 and may lower it.
Ignored, generated and external-source ownership still require explicit mapping.

The lint and pre-commit CI jobs pin Go 1.27.5. Lint runs the native ratchet,
`go vet`, formatting and strict Python adapter/documentation checks; the native
documentation job, which installs the test dependencies, type-checks the
contract tests, and the normal test matrix exercises the module-specific native
contracts below.

Run the module-specific real-parser contracts after changing this measurement:

```bash
python -m pytest tests/test_tools/test_go_doc_measurement_native.py tests/test_tools/test_go_doc_history_native.py tests/test_tools/test_godoc_coverage_native.py tests/test_tools_go_doc_ratchet.py -q
```

### Rust documentation measurement

`python -m tools.rust_doc_ratchet` protects the engine library's original Git
source cohort, compiler debt and individual declaration identities. The actual
compiler produces Cargo JSON diagnostics with `--force-warn missing_docs`;
warning colour, lint attributes and cap-lints cannot turn missing docs into zero.
A source/config digest is passed in the compiler invocation so another source
image cannot share an identical measurement argument set. A separate invocation
identifier forces the selected library to compile again, and its Cargo artefact
must confirm that the compiler ran. A cached artefact cannot supply this proof.
The crate is checked (`--profile check`), which gives every warning and compiles
no machine code. Cargo keeps one folder for each set of arguments, and the
identifier makes each set new, so the measurement removes its own folder as soon
as its result is proven. Builds of others in the same build folder stay.
The record names the compiler that wrote it, and this must be the present one: a
new compiler and `--update` belong into one change.
Unrecognised compiler stdout stops measurement on every invocation, including
output from procedural macros; it cannot become an accepted zero through caching.

The locked native `tools/rustdoc_symbols` parser resolves item and member
ownership from Rust syntax, with hashes of the exact parsed UTF-8 bytes. Native
declaration ranges must stay inside those bytes and preserve UTF-8 boundaries.
Relative compiler source paths resolve against the Cargo workspace root in
which the compiler ran, which is the package directory for a standalone package
and the workspace directory for a member such as the engine. A same-name file at
the repository root cannot take a nested package's diagnostic.
Missing or ambiguous compiler spans, compilation failure and changed inputs
stop measurement. Identical field or method names in different types are
separate cases. Original undocumented declarations must remain in the source
cohort; documenting them reduces debt, deleting them does not repay it.
A declaration that exists only after macro expansion has no syntax identity. In
the current source it is refused until the macro documents it. In the original
baseline it counts as debt under an identity built from the macro name, the
invocation text and the definition text; its retention cannot be checked.

The ratchet independently compiles immutable original Git sources, selected
like the Go ratchet's by local HEAD (or `SC_NEUROCORE_POLICY_BASELINE`) or the
actual CI event, and checks
original ceiling/version reproduction. `--update` may only lower the ceiling,
and it keeps the ceiling's form: an aggregate v1 record stays v1, with the
measured revision as its `source_sha256`, and an individual v2 record keeps
listing every case. `--individual` migrates an aggregate ceiling to v2, and
`--record <path>` also writes the full v2 record to a path outside the
repository, leaving the ceiling's form alone. The legacy outer `source_sha256` remains a
Git revision; nested source pins are byte hashes. The selected default library
configuration is measured. Other targets, platform cfgs and external
compiler/dependency inputs need their own qualification. The engine ceiling
is kept in the aggregate v1 form; a v2 record of the whole engine is about
10 MB and its adoption is a separate decision.

Every compiler call of a measurement, the two version queries, `cargo metadata`
and the compilation, runs the toolchain the measured crate pins: the nearest
`rust-toolchain.toml` or legacy `rust-toolchain` from the manifest's directory
up to the repository root, never beyond it (for the engine,
`engine/rust-toolchain.toml`). The measurement sets it as `RUSTUP_TOOLCHAIN`
with `RUSTUP_AUTO_INSTALL=0`, over whatever the caller's environment names, and
names the pinned toolchain's own `bin/rustc` in `RUSTC`. It removes
`CARGO_BUILD_RUSTC`, `CARGO_BUILD_RUSTC_WRAPPER` and
`CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER` and sets `RUSTC_WRAPPER` and
`RUSTC_WORKSPACE_WRAPPER` empty, so neither the caller nor `build.rustc` or a
wrapper in a Cargo configuration file can make Cargo run another compiler. Cargo
starts from the repository root, where rustup alone would not find a member
crate's file. The original revision compiles in its own folder outside the
checkout, which no rustup directory override reaches; that revision reads its
own pin from its image. The folder is `sc-neurocore-rust-doc-original` in the
temporary directory, or the one `SC_NEUROCORE_RUST_DOC_ORIGINAL_DIR` names
outside the checkout. On every run, everything in it except Cargo's build
outputs (`target`, `native-target`) and the ratchet's marker file is deleted.
The sources are then extracted afresh, so the override must name a folder of
its own. A non-empty folder without the marker is refused and left whole. The
folder is created for the current account alone (mode 0700). A link, a folder
of another account and one that group or others can write are refused. The
folder is opened without following a link, and its owner and mode are read from
that open folder, so the folder checked is the folder locked and used; an
override that names a link is refused, not followed. The build outputs persist,
so the original's dependencies, Z3 from C++ source among them, are built once
and not on every run; a cold build could outlast
the measurement's own timeout. The folder can hold several gigabytes. It may
be deleted when no run holds it, and the next run is then cold again. A run
holds an exclusive lock on the folder; a second run says on stderr that it
waits for that lock, then takes its turn.
A pinned toolchain that does not run is refused by name and is not
fetched. A numbered pin must be exactly the release that this compiler
executable reports, so a pre-release of it, or a compiler on the path that
ignores rustup, cannot stand in for it. Two
toolchain files in one directory, a path toolchain, a missing or malformed
channel and a file that is not UTF-8 text are refused. The pin file is a
measured input. A crate without a pin is measured with the caller's
toolchain, and the measurement record states the pin or its absence.

The `rust-documentation` CI job pins Rust 1.101.0, runs the native parser's
format/build/Clippy checks, strict adapter checks and real native contracts.
It then builds the crates the engine needs, with the profile and the compiler of
the measurement but without its time limit, and runs the original engine
ratchet. The limit starts at 1800 seconds and grows with the load of the host. The build job depends on this check; the Rust pre-commit hook
uses the same ratchet.

```bash
python -m pytest tests/test_tools/test_rustdoc_symbols_native.py tests/test_tools/test_rust_doc_measurement_native.py tests/test_tools/test_rust_doc_measurement_leftovers.py tests/test_tools/test_rust_doc_measurement_preparation.py tests/test_tools/test_rust_doc_history_native.py tests/test_tools/test_rust_doc_ratchet_native.py tests/test_tools/test_rust_doc_toolchain_native.py tests/test_tools_rust_doc_ratchet.py -q
```

### Rust model field documentation

`python -m tools.rust_model_field_docs` documents the public fields of the
engine structs that share their name with a neuron model descriptor's
`class_name`. When the descriptor gives a field a `meaning` and the Rust field
has no documentation yet, the tool writes that meaning with its unit as the
doc comment, for example `/// Leak reversal potential (mV).`; unit `1` is
written as dimensionless, and Markdown link and emphasis characters are
escaped. A parameter takes precedence over a state variable of the same name.
Existing documentation is never replaced, so a hand-written comment stays.
Two descriptors of one class, a described struct defined twice, an unclosed
struct, an unreadable descriptor or an empty meaning stop the tool with
status 2 before anything is written. `--check` writes nothing and fails while
any described field lacks documentation.
After writing, run `python -m tools.rust_doc_ratchet --update` under the
ceiling's Rust release. It lowers the engine's aggregate v1 ceiling in
`engine/missing_docs_ceiling.json` to the measured figure, with the measured
revision as `source_sha256`, and keeps the v1 form. Migrating the engine ceiling
to the individual v2 record (`--individual`) is a separate decision.

### SHD Vertex corrected-selection summary

`tools/summarise_shd_vertex_runs.py` aggregates downloaded SHD Vertex run
artefacts after the deployable checkpoint-selection fix. It scores checkpoint
selection under rounded-delay deployable conditions and keeps native-validation
epochs visible, so regressions caused by native-sigma selection remain obvious.

Run the aggregate after downloading completed jobs:

```bash
python tools/summarise_shd_vertex_runs.py \
  --root data/masquelier_shd/cloud_results \
  --out-prefix docs/internal/shd_vertex_corrected_selection_summary_$(date -u +%Y_%m_%d)
```

Before updating external claims or replying with final SHD accuracy numbers,
verify that all intended seeds are present and that the summary includes the
round-each-epoch comparison run when it is available.

### EDA toolchain inventory

`tools/eda_toolchain_versions.py` captures the local hardware-toolchain
evidence context. It records Vivado, OpenROAD, Yosys, nextpnr, IceStorm,
Trellis, Quartus, Lattice Diamond/Radiant, PYNQ, and OpenROAD/PDK pin fields.

Run a local inventory:

```bash
python tools/eda_toolchain_versions.py \
  --pretty \
  --out build/eda-toolchain.json
```

For release evidence, fail fast on required tool versions:

```bash
python tools/eda_toolchain_versions.py \
  --require vivado \
  --expect vivado=2025.2 \
  --pretty \
  --out build/eda-toolchain.json
```

Do not publish OpenROAD area, power, timing, or GDSII claims unless the exact
OpenROAD binary or container digest and PDK revision are attached to the
generated inventory.

### Toolchain manifest

`tools/toolchain_manifest.toml` gives one answer per tool for the hosted runs
and for this host: the runner images, the Python, Rust (stable and a dated
nightly), Go, Node, npm, pixi, Julia and Mojo versions, the Ubuntu packages
whose version shapes a result, the Windows Icarus Verilog build, the CIRCT
version and Linux archive digest, and the published HDL SDK archive.
Run `python -m tools.toolchain_manifest` to check the repository against it.

```bash
python -m tools.toolchain_manifest --check       # workflows, actions and pins agree
python -m tools.toolchain_manifest --check-host  # each tool on PATH answers its version
python -m tools.toolchain_manifest --list        # every declaration and where it stands
```

- **`--check`** reads the workflows, the composite actions,
  `engine/rust-toolchain.toml`, the `go.mod` files, the Mojo `pixi.toml` and
  `requirements-dev.txt`. Both `--check` and `--list` include untracked Go
  modules under `src`. They skip hidden directories before entering them,
  so a local toolchain cache under `.venv` adds no modules to the scan.
  The check refuses:
  - a value that differs from the manifest;
  - a floating spelling: a `*-latest` runner anywhere, an undated `nightly`, or
    an install of a listed tool without its version, in any spelling of
    `apt-get install`, `apt install` (options before or after the verb) or
    `choco install` (`--version=V` or `--version V`);
  - a setup version it cannot read as a literal: an `env`, `vars` or `inputs`
    reference, or a `matrix` key the job's matrix does not give. A
    `${{ matrix.<key> }}` value is read under the key it names;
  - a setup action the manifest does not know, in a workflow or a composite
    action.
- **Python minors.** A Python minor alone (`3.12`) is accepted only in the
  wheel jobs the manifest names. Python's security-only branches publish no
  Windows or macOS binaries for their newer patches.
- **The pre-commit hook.** `toolchain-manifest` runs the check whenever one of
  those files changes, and the Pre-commit workflow runs it on every push to
  main.
- **`--check-host`** runs each tool with the project's `.venv/bin` first on
  `PATH`. It is the host-side counterpart of the check. It also compares the
  record that npm keeps of the installed page packages with
  `studio/frontend/package-lock.json` (`tools/frontend_packages.py`) and names
  each package that is missing, additional, of another version or from another
  archive. An optional package that npm left out is accepted. The installed files
  themselves are not read.
  `tools/eda_toolchain_versions.py` above records the toolchain context of one
  measurement and does not compare it with the manifest.
- **The cargo-fuzz runner** (`tools/security_scan/run_cargo_fuzz_scanners.py`)
  reads its dated nightly from the manifest.
- **A version raise** is one edit of the manifest followed by every declaration
  the check then names.

### Documentation examples

Two checks keep the Python examples of the documentation true:

```bash
python -m tools.docs_import_check
python -m pytest tests/test_docs_printed_examples.py -q
```

The first one is the commit hook `docs-imports`. It reads every `sc_neurocore` import in the examples of all Markdown
files and compares the names with the source of the package. It imports nothing, so it needs no optional dependency. It
fails when a name does not exist, and it counts the examples that Python cannot parse.

The second one runs the examples of the pages in its list `PAGES`, each in an empty folder, and compares the output with
the `text` block under the example. Add a page to the list when all of its examples run.

### Release builds that repeat byte for byte

`tools/build_release_payload.py` is the one recipe for the released wheel and source archive. It builds from an export
of the commit, under umask 0022 and the commit time, and refuses build tools other than those in
`requirements/build.txt`. `tools/compare_release_payloads.py` compares two such builds and writes a record with the
SHA-256 of every file. CI does both on every push; the release workflow repeats the build on a second machine and stops
when a byte differs. `diffoscope`, locked in `requirements/diffoscope.txt`, then shows where.

```bash
python -m pip install --require-hashes -r requirements/build.txt
python tools/build_release_payload.py --output dist
```

### Evidence of the published image

`tools/check_image_referrers.py` asks the registry for everything that refers to an image digest and fails when the
signature, the build provenance or the bill of materials is missing or names another image. The Docker workflow runs it
after the push. Anyone can run it, because the image is public. The registry, its token service and every redirect must be
`https` (`http` only on the loopback interface). A redirect target receives neither the token nor the credentials, and
when it asks for credentials itself the check stops.

```bash
python tools/check_image_referrers.py --registry https://ghcr.io --repository anulum/sc-neurocore \
  --digest sha256:<digest> --require provenance --require sbom --require signature --output referrers.json
```

### Known vulnerabilities of a release

`tools/release_vex.py` looks up every component of the release SBOMs in OSV and writes `vex.cdx.json`. It refuses a
known vulnerability without a reviewed entry in `security/vex_analyses.json`, and an entry that matches none. An entry
names the OSV identifier, the package URL without a version, the CycloneDX state, a justification for `not_affected`
and the reason. `tools/release_sbom.py` gives the two packages of this repository their package URLs in the SBOM of the
Python environment.

```bash
python -m tools.release_vex --sbom sbom.json --version 4.4.0 --timestamp 2026-12-22T12:00:00+01:00 \
  --evidence vex-osv --output vex.cdx.json
```

### Linux wheels of the engine

The wheel workflow builds the Linux wheels in the `manylinux_2_28` container, so they load on every distribution with
glibc 2.28 or newer. `tools/cibuildwheel.toml` holds the settings and `requirements/cibuildwheel.txt` the builder, whose
release fixes the container image by digest. `tools/install_container_rust.sh` installs Rust from a rustup with a
reviewed digest, and `tools/engine_wheel_smoke.py` loads each wheel in the container and lets a neuron fire. The release
workflow still builds on the runner; it takes over the container after the first hosted run of this one.

```bash
python -m pip install --require-hashes -r requirements/cibuildwheel.txt
python -m cibuildwheel --config-file tools/cibuildwheel.toml --output-dir dist bridge
```

### Documentation of each release

The site shows the documentation of `main`; `/releases/X.Y.Z/` keeps that of a release, with a menu of all versions, and
`/releases/` leads to the newest one. `release.yml` starts `docs.yml` with the tag of each new release. One job builds
the documentation from the tag with mike and cannot write. Another job, which installs nothing, checks the result with
`tools/docs_release_archive.py` and adds it to the branch `gh-pages`: the step must add one release and leave every
earlier one as it is. The same tool copies the archive into the site before each deployment.

```bash
python tools/docs_release_archive.py build v4.4.0 build/archive-step
python tools/docs_release_archive.py export build/site
```

### Prose of the pages

Vale 3.33.2 reads every Markdown page at commit and in the `Pre-commit` workflow. The rule in
`.vale/styles/House/PlainLanguage.yml` refuses words that praise without saying anything; the message names the word.
Write the property that was meant: "the noise scale comes from the median" and not a word for being good. Text in
quotation marks is left alone, so the title of a cited paper stays as printed.

```bash
vale --no-global --config=.vale.ini docs/api/federated.md
```

### File names on the pages

```bash
python -m tools.docs_path_check
```

This is the commit hook `docs-paths`. It finds every file name on a Markdown page that begins with a folder of the
repository, and it fails when Git holds no such file. A name may start from the root, from the folder of the page, from
`docs/` or from `studio/frontend/`, and a pattern with `*` has to match a file. A name that stands for a file the reader
writes is listed in `docs/docs_path_exceptions.toml` with its reason; an entry that no page needs any more fails the
check too. Changelogs, archived pages, reports and the records of runs describe one day and are not read.

When a file is renamed, split or removed, repair the pages that name it in the same commit.

### Import contracts

`[tool.importlinter]` in `pyproject.toml` holds two contracts, which import-linter checks at commit and in the lint job:

- **Imports run downwards.** Six layers hold every package and module of `src/sc_neurocore`: the commands and facades,
  the Studio, the workflows and research areas, the way from a network to hardware, the neuron models with their
  numerics, and the foundations. A part may import its own layer and the layers below it. A new part has to be put into
  a layer.
- **The numerical core needs no web framework.** The models, the compiler and what lies below them never import FastAPI,
  Starlette, Uvicorn, Pydantic or HTTPX.

```bash
python -m pip install --require-hashes -r requirements/import-linter.txt
PYTHONPATH=src lint-imports --no-cache
```

32 imports ran upwards when the contracts were introduced, for example nine from `safety_cert` to `studio` and nine to
the codec modules of `cli`. `ignored_imports` names each of them. The check fails on an entry whose import is gone, so
remove the entry together with the import, and put a shared part into a lower layer instead of adding an entry.

The split import gate below measures the same sources against another order, that of the planned extractions.

### Notebook execution

The `notebooks` job executes every tracked notebook from a fresh kernel and fails if a cell raises an error, takes more
than ten minutes, or loses its kernel. A new notebook needs no entry anywhere. The outputs of the run are not written
back. The same check runs locally, for all notebooks or for some:

```bash
python tools/run_notebooks.py
python tools/run_notebooks.py notebooks/07_identity_substrate.ipynb
```

A cell with the tag `skip-execution` does not run. Only the `pip install` cell of the Colab quickstart has it, because
it would replace the checkout by the released package.

### Python docstring ratchet

Everything public in `src`, `tools` and `scripts` has a docstring in the numpy convention, and the docstring agrees with
the signature. Ruff's `D` rules check the first, pydoclint checks the second: arguments with their types and defaults,
returns, yields, raised exceptions and attributes. A type in a docstring is written as in the signature, `list[str]`
and not `list of str`. An exception that a called function raises may be documented too; one that the function raises
itself must be.

`tools/docstring_ceiling.toml` records the findings each file had when the ratchet was introduced. The figures only
fall, and a new file has none:

```bash
python -m tools.docstring_ratchet src/sc_neurocore/refusals.py
python -m tools.docstring_ratchet
python -m tools.docstring_ratchet --update
```

The commit hook measures the changed files, and the lint job measures all of them. After a repair, `--update` records
the lower figure. A renamed file keeps its figures, and an edited figure is compared with the one before the push.

### Python complexity ratchet

A Python function in `src/sc_neurocore`, `tools` or `scripts` may have a cyclomatic complexity of at most 10, as Ruff
measures it (rule C901). A function that was above it when the ratchet was introduced has its own ceiling in
`tools/complexity_ceiling.toml`. Git names the files, so a tracked file is measured even when an ignore rule in one clone
matches it. A ceiling falls and never rises:

```bash
python tools/complexity_ratchet.py
python tools/complexity_ratchet.py --update
```

After a function has become simpler, `--update` records the lower figure. A function that moves to another file or
class keeps its ceiling. CI compares the ledger with the one of the commit before the push, so an edited ceiling is
refused as well.

### End year of the headers

The two ownership lines of a header end in the year in which the file was last
changed, in UTC. A file that nobody touches keeps its year, so a header may end
in any year from 2026 to the present one. There is no bulk update in January.

`tools/header_year.py` holds this rule for the programs that write files with a
header. A generator passes its text to `write_settled`. When only the year
differs, the file stays as it is. When the content is new or different, the
present year is written. A check compares with `settled_text`, so the turn of
the year alone never makes a generated file stale.

The header of a JSON file stands in the sidecar beside it. The generators write
their JSON files through `tools/json_sidecar.py`, which dates the sidecar when
the JSON file changes. After an edit by hand, or a new run of a benchmark, date
it yourself:

```bash
python -m tools.json_sidecar benchmarks/results/bench_verilog_compiler.json
```

`tests/test_spdx_header_policy.py` refuses a sidecar whose lines name different
years, or a year that has not begun. `tests/test_tools/test_header_year.py`
checks the last second of 2026 and the first of 2027. It also fails when a
program under `tools/` or `scripts/` holds an ownership line and does not ask the
module.

Two kinds of text keep the year that stands in their source, because the same
input has to give the same text on every day: the RTL that the package itself
generates, and the Verilog of a DSP proof, which is compared by digest. Raise the
year there together with a change of that text.

### Time limits

A time limit stops a command that hangs. A fixed number of seconds also stops a
command that only waits for its turn on a busy machine, and then a check fails
although nothing is wrong. `tools/host_limits.py` holds the rule the tools share:

```python
from tools.host_limits import time_limit

limit = time_limit(360)
```

The reference, 360 seconds here, is ample on a machine with a free processor. The
limit is the reference times the number of runnable tasks per usable processor,
from the one-minute load average, and never below the reference. On Linux tasks
that wait for a disk count as well. No limit exceeds four hours; that ceiling is a
policy and does not depend on the machine.

The dependency audits and the measurements of the Rust and Go documentation use
it. The receipt of every audit command names the limit it ran under in
`limit_seconds`.

The measurement of the Rust documentation compiles the dependencies of the engine,
Z3 among them. It starts one compiler per usable processor, but no more than the
available memory holds at 2 GiB each, so a machine with many processors and little
free memory is not driven out of memory. To choose the number yourself, set
`CARGO_BUILD_JOBS`; `build.jobs` of a Cargo configuration file does not count here.

Tests follow the same rule: a Python test takes its limits from `time_limit()`, a
test of the Studio page from `hostTime()` in `studio/frontend/src/hostTime.ts`.
`tools/time_limit_ratchet.py` compares the tests with a revision and refuses the
fixed limits listed below in a new or changed line. The CI compares every push
with the commit `main` had before it:

```bash
git add tests studio/frontend
python tools/time_limit_ratchet.py --base origin/main
```

Page tests are read with the TypeScript compiler of `studio/frontend`, so run
`npm ci` there first. A case, a hook or a poll that names no limit gets the one
of `defaultLimits` in `studio/frontend/vitest.config.ts`, and a browser test that
of its Playwright configuration. On an idle host that is a quarter of an hour for
a case and two minutes for a single wait, and more on a busy one. A limit ends
what hangs and does not measure a machine: name one only where the default is too
short, and leave ample room in it. A pause is a limit
too when the test expects something to have happened after it. Wait for the
thing itself instead, for example with `expect.poll()`.

The Studio service ends a job of an installation after five minutes. A server that
a page test starts gets `serviceJobSeconds()` instead, an hour or more, so that a
run which a case needs is still running when a busy host reaches that case.

A limit is fixed when it is a number, arithmetic on numbers, or a constant that the
same file sets to one of these at its top level. In Python it is also fixed behind a
variable of the test or of a function around it, and behind a choice such as
`1800 if slow else 120`. In Python the check sees such a limit in these places:

- An argument named `timeout`, or with a name that ends in `_timeout`, also with
  the unit `_s`, `_ms`, `_sec` or `_seconds` after it, for example
  `job_default_timeout_seconds=30`. The default of a parameter with such a name
  counts too, and the default of `seconds` in a function whose name starts with
  `wait` or `poll`, after any underscores.
- The first argument of `wait`, `join`, `result`, `exception`, `timeout` and
  `settimeout`, and the second one of `wait`, `acquire`, `wait_for`,
  `wait_for_condition`, `communicate` and `as_completed`, as in
  `manager.wait(job_id, 60)`.
- A number added to a clock, as in `time.monotonic() + 20`, or compared with the
  time since a start, as in `time.monotonic() - started < 5`. The clocks are
  `monotonic`, `perf_counter` and `time`.
- All of these in a Python program that the test holds in a string, whoever
  receives it: joined strings, f-strings and programs inside such a program
  included.

In a page test it sees the limit of a test, of a group and of a hook such as
`beforeAll(start, 65_000)`, the second argument of `waitFor`, `waitUntil`,
`waitForValueToChange` and `poll`, the options `timeout`, `testTimeout`,
`hookTimeout`, `actionTimeout` and `navigationTimeout`, the calls that set a
limit for the runner or the browser page, and the same two uses of `Date.now()`
and `performance.now()`.

The check does not see a number that reaches the wait through a parameter, an
import, a Python dictionary, a value inserted into an f-string or, in a page test,
a variable of a function. It does not know other calls and names, for example `select.select`,
`signal.setitimer`, `threading.Timer` or `seconds=2`, nor a duration that is
stored before it is compared. Programs in other languages, Python inside a shell
command, and the configuration files of the page's test runners are outside it.

A changed string with an import line and a call may be no complete Python program,
a template for `format` for example, or an f-string with `{name=}` may hide on
which line a limit stands. The report names each such string with the words `a
program in this string could not be read` and counts them in its last line. They
do not fail the check, so read them yourself.

Two kinds of number are no limit of this sort:

- A test that lets a limit expire on purpose says so on the line itself, with a
  comment such as `# expires: the server never answers`, or `// expires:` in
  TypeScript. A value that limits nothing in the test takes the same comment, for
  example `# expires: never, the setting is refused`. In a program in a string the
  comment stands in the program, or after the string on the same line.
- A wait that counts something other than time names it, for example
  `cell.wait(clocks=200)` for the clocks of a simulated circuit.

### Page index for language models

`docs/llms.txt` follows the [llms.txt proposal](https://llmstxt.org/): one line for every page of the site's navigation,
with its address and its first sentence. The site serves it at `/llms.txt`. It is generated from `mkdocs.yml` and the
pages:

```bash
python tools/generate_llms_txt.py --update
python tools/generate_llms_txt.py --check
```

Run `--update` after a change to the navigation, to a page's title or to its first sentence. The commit hook and the
lint job run `--check`, which fails when the committed file is out of date or a page has no usable first sentence.

### Split import gate

The planned SC-NC extractions (see the [ecosystem page](../ecosystem.md)) can
only move code that does not import across them in a cycle. Their imports
must follow one order: each destination may import only destinations earlier
in it.

`tools/sc_nc_split_map.json` holds that plan:

- the order of the destinations;
- the destinations each one may import;
- the destination of every top-level package and module of `src/sc_neurocore`;
- the facade packages and modules that stay in SC-NeuroCore;
- the packages that leave for the circuit platform.

`tools/sc_nc_import_gate.py` measures the tracked sources against it:

```bash
python tools/sc_nc_import_gate.py                              # report, exit 0
python tools/sc_nc_import_gate.py --output gate.json           # also the JSON report
python tools/sc_nc_import_gate.py --blocking SC-NC-CORE        # exit 1 on its findings
```

- **What it reads.** The tracked Python files of `src/sc_neurocore`, through
  `git ls-files`. It resolves every absolute and relative import of
  `sc_neurocore.<name>`, where a name is a top-level package or module.
  `import sc_neurocore` and `from sc_neurocore import X`, with `X` not such a
  name, count as imports of the package root, which runs the facade.
- **What it reports.**
  - Each import that the source's destination may not make. An import into a
    facade or circuit-side name is reported, because neither belongs to the
    split graph.
  - Each import of SC-NeuroCore code from a circuit-side package. Such a
    package must leave without it.
  - A tracked package or module missing from the map, and a map entry with no
    tracked file. These are report lines, not failures.
- **What it does not restrict.** Facade packages and modules may import anything.
- **What it cannot see.** Only static `import` statements count: an
  `importlib` call or an import string is not seen. An import under
  `if TYPE_CHECKING:` counts like any other.
- **Exit status.**
  - 0 for a report or a clean blocking check.
  - 1 when a destination named with `--blocking` has findings.
  - 2 for a malformed map: a column that names a destination not earlier in the
    order, an unknown destination, a name placed twice or a repeated key. Also
    2 when the root is not a Git work tree or tracks no Python file under
    `src/sc_neurocore`, so that an empty measurement never reads as clean, and
    when a tracked file is missing or does not decode or parse; the message
    names the file.
- **In CI.** The main CI workflow runs it in report mode, which prints the count
  for each destination in the job log and never fails the build. A destination
  is added with `--blocking` once its findings reach zero. It is extracted only
  while that check passes.

### Coverage platform exceptions

The coverage union of the main CI workflow holds `src/sc_neurocore` to 100 %.
One line cannot run on a hosted runner: the success return of the GPU waveform
encoder, which the engine builds only on a physical GPU adapter. The owner
allowed a narrow platform exception for it, backed by physical-GPU evidence.
No `omit` entry and no `pragma: no cover` is used.

- **The register.** `tools/coverage_platform_exceptions.json` names each
  excepted line by path, line number and the sha256 of its text, with the
  reason and the owner decision. It also names the GPU sources the evidence
  digests: `engine/src/waveform_stream_gpu.rs`,
  `engine/src/waveform_stream_gpu.wgsl`,
  `src/sc_neurocore/spike_codec/_waveform_gpu.py` and the shared bindings file
  `engine/src/bindings/waveform_stream.rs`.
- **The gate.** `tools/coverage_exception_gate.py` checks the combined
  `coverage json` report. Each registered file must appear in the report.
  The gate rejects any missing branch or unregistered miss. It also checks
  the text of each registered line, the GPU source digests, the decisions
  and the evidence that each registered line ran.

  Both the gate and the GPU recorder accept Windows and POSIX separators
  in checkout-relative file names. Run coverage from the repository root.
  The whole path must match, including case. If a report lists both
  spellings of a file, the tools return 2. Regenerate the report from
  a single source tree so that each file has one set of measurements.

  `tools/run_full_cov.sh` runs it in place of `--fail-under` when
  `SCN_COVERAGE_EXCEPTION_GATE=1`, which the union job sets. Exit status 0
  passes, 1 has findings, and 2 is a missing or malformed input.
- **The refusal job.** "GPU encoder refusal on a software adapter" builds the
  engine with its `gpu` feature on Mesa's software Vulkan driver and holds the
  refusal of that adapter, with its reason, through the public encoder. Its
  coverage joins the union. It is a software-adapter run, with no hardware or
  performance claim.
- **The evidence.** `tools/gpu_waveform_encoder_evidence.json` records one run on
  a physical GPU: the adapter, the passing GPU encoder test (GPU packets equal CPU
  packets and decode back on its declared input), the registered lines run, and
  the digest of each GPU source. Record it again on every change to a GPU
  source, on a host with a physical GPU that is not otherwise loaded:

  ```bash
  # an engine built with: maturin build --release --locked --features gpu
  python -c "import json, sc_neurocore_engine
  from sc_neurocore.spike_codec.waveform_stream import LosslessStreamEncoder
  name, api = LosslessStreamEncoder(3, 10, 3, 'gpu', gpu_max_samples=12).device
  print(json.dumps({'name': name, 'api': api, 'engine_version': sc_neurocore_engine.__version__}))" > adapter.json
  python -m pytest --junitxml=junit.xml --cov=src/sc_neurocore/spike_codec \
      --cov-report=json:coverage.json \
      "tests/test_waveform_stream.py::test_installed_gpu_encoder_uses_the_reported_physical_backend"
  python tools/gpu_waveform_encoder_evidence.py --adapter adapter.json \
      --junit junit.xml --coverage-json coverage.json --python-version "$(python -c 'import platform; print(platform.python_version())')"
  ```

  A single GPU test measures just one path through the package. The report
  can fall below the full coverage threshold even when the test passes.
  Check the test outcome in `junit.xml` and keep the original report for
  the recorder. Only the combined report can establish package coverage.

  The recorder refuses an adapter whose graphics API is not `Vulkan`, `Metal` or
  `Dx12` (the engine's names), an adapter named as a known software one
  (llvmpipe, lavapipe, SwiftShader, WARP, Microsoft Basic Render), a test that
  did not pass, and a registered line that did not run. The
  engine itself refuses a software adapter, so `adapter.json` can only come from
  a physical one.

## Validation

Focused tests for these tools live under `tests/test_tools/`.

```bash
pytest tests/test_tools -q
ruff check tools tests/test_tools
ruff format --check tools tests/test_tools
mypy tools/audit_model_docs.py tools/summarise_shd_vertex_runs.py tools/eda_toolchain_versions.py
```

## SHD platform coverage

The main CI workflow runs the public SHD executable-reader refusal on an actual
Windows runner. Linux runs the recording and worker tests, including watchdog
exits. The primary coverage job combines both native platform records using
relative source paths before enforcing the unchanged 100% aggregate gate.
The Windows refusal tests skip on Linux and do not replace the OS identity.
