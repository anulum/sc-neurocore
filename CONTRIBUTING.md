# Contributing to SC-NeuroCore

© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
Contact: www.anulum.li | protoscience@anulum.li

Thank you for your interest in SC-NeuroCore. Contributions are welcome under the following guidelines.

## Getting Started

1. **Fork** the repository
2. **Clone** your fork and create a feature branch:

   ```bash
   git clone https://github.com/<your-user>/sc-neurocore.git
   cd sc-neurocore
   git checkout -b feature/your-feature
   ```

3. **Install dev dependencies and git hooks:**

   ```bash
   pip install -e ".[dev]"
   make install-hooks
   ```

4. **Build** the Rust engine (optional, for engine work):

   ```bash
   cd engine && maturin develop --release && cd ..
   ```

5. **Run the preflight gate** to verify your setup:

   ```bash
   make preflight
   ```

On Linux x86-64, reproduce the hosted Studio training test environment with the
locked CPU dependencies after setting up the development environment above.
Use CPython 3.14, the version of the hosted coverage run.

```bash
python -m pip install --require-hashes --only-binary :all: -r requirements/ci-torch-cpu.txt
python -m pip install -e '.[studio,training,research]'
python -m pip install --require-hashes --only-binary :all: --no-deps -r requirements/ci-studio-mnist.txt
```

### Reproduce the Python runtime

In an empty environment with pip support for PEP 751, run
`python -m pip install --require-hashes --only-binary=:all: -r pylock.toml`.
Alternatively run `uv pip sync --require-hashes --only-binary=:all: pylock.toml`
in a disposable environment. Sync removes unrelated packages. Both commands
install dependencies only. Install the checkout separately with
`python -m pip install --no-deps -e .` when developing locally.

For development, `python -m pip install --group dev --group assurance`
resolves the dev extra and the lint and security scanner inputs. These groups
allow version ranges. Use the hash-pinned requirements profiles for CI.

After updating `requirements/runtime.txt`, run `python -m tools.runtime_lock --write`
from the repository root with packaging and tomli-w installed. This contacts
PyPI for distribution URLs and accepts only hashes from the maintained profile.
Review the diff and run `python -m tools.runtime_lock --check` offline. The check
compares names, versions, distribution hashes, the Python requirement and both
groups. Refresh the export if a wheel is withdrawn or the profile changes.

## Preflight Gate

Every push is guarded by `tools/preflight.py`. The push hook runs it with `--light`: the light gates that
guard what the push touches, and no test suite. The heavy gates (Clippy, the Rust documentation ratchet,
bandit and mypy over the package, the docstring policy suite, the frontend gate and the pre-commit range) are
left to the hosted runners, which run each of them and the whole suite on every push to `main` and every pull
request; `LEFT_TO_CI` in `tools/preflight.py` names the workflow of each, and a test holds the workflow's
triggers, path filter and command there. Run by hand without `--light`,
the command runs every gate the change touches: each gate declares its kinds of file, and a gate the change does not touch
prints `not applicable to this change: <gate>` and does not run. The capability manifest, SPDX header and
benchmark evidence gates always run, and every gate runs when the touched files cannot be determined or
`tools/preflight.py` itself changed. The whole test suite runs only with `--full-suite`. The touched files
and the push base are both read against the merge base of `HEAD` with the branch it pushes to
(`origin/main` when no upstream is set). Among its gates:

| Gate | What it checks |
|------|----------------|
| **ruff format** | Python formatting (`src/` and `tests/`) |
| **ruff check** | Code quality and import hygiene |
| **bandit** | Security static analysis |
| **spdx-guard** | SPDX license headers on all source files |
| **frontend** | For a change under `studio/frontend/`, check the accepted coverage floors against Git history, run lint and TypeScript, then run Vitest over related tests. Missing Node, npm or npx fails the gate. |
| **pytest** | The whole suite with the coverage floor, only with `--full-suite` (`make preflight-full`); the current test count is in the generated [capability snapshot](docs/_generated/capability_snapshot.md) |
| **docstring-scope-range** | Every Python file changed since the push base has a policy entry and documents its public declarations to the required minimum length |
| **pre-commit-range** | The pre-commit hooks over the files changed since the push base, or over all files when a hook configuration changed; the hooks that compare with a baseline, such as the Go and Rust documentation ratchets, compare with the push base. Both range gates refuse a checkout with uncommitted or untracked changes, because the hooks read the working tree and a push sends only commits |

```bash
make preflight          # the gates that guard what the change touched; no test suite
make preflight-full     # every gate and the whole test suite
make preflight-fast     # the same as make preflight (kept for existing habits)
```

The `.githooks/pre-push` hook runs `python tools/preflight.py --light` before every `git push`: the light
gates of the change, no test suite. Install it with `make install-hooks`. `--all-gates` runs every gate whatever was
touched, including the lints of the whole Rust workspace, so it is a deliberate local check, not part of the
hook.

## Development Guidelines

### Code Style

- **Rust**: `cargo fmt` before committing.
- **Python**: `ruff format` + `ruff check` (both enforced in CI and preflight). Annotate new and changed code fully and run strict mypy.
- **SPDX header**: Every `.py`, `.rs`, `.v` file must start with `# SPDX-License-Identifier: AGPL-3.0-or-later`.
  The last line of the header is the title of the file and says in a few words what the file is, for example
  `# SC-NeuroCore — Generator of the Markdown API reference`.

### Language-native API documentation

Every new or materially changed public API must be documented in its native
documentation system in the same change. This forward ratchet applies across
the project; existing gaps remain explicit backfill work and are not silently
declared compliant.

- **Python:** module/class/function docstrings, including parameters, returns,
  failure behaviour, state mutation, and scientific or project provenance.
- **Rust:** `//!` module docs and `///` on public items; new public modules
  enable `#![warn(missing_docs)]`, and `cargo doc --no-deps` must pass.
- **Go:** GoDoc comments beginning with the exported identifier; `go test` and
  `go vet` must pass for the touched package.
- **Julia:** docstrings on exported modules, types, and functions, accessible
  through Julia's help/documentation system.
- **Mojo:** module and exported ABI comments recording parameter, ownership,
  error, and mutation contracts until a stable generated-doc gate is available.
- **RTL:** module, parameter, port, fixed-point-format, latency, reset, and
  event-semantics comments beside the maintained Verilog/SystemVerilog source.

Narrative Markdown complements these native surfaces but does not replace
them. Compatibility aliases must point to the canonical documented identity
and must not create duplicate scientific provenance.

### Testing

Before committing Python changes, stage the source and its entry in `docs/docstring_policy.toml`.
The `docstring-policy-scope` hook reports missing or short docstrings by file and public name,
then checks the staged documentation against Ruff's NumPy rules.
If a test starts or stops calling `require_engine()` at module level, update the list and count in
`tests/engine_gate_inventory.py` in the same commit. Keep the list in step with file moves and deletions.
Run `pre-commit run engine-gate-inventory` to check the staged tests without loading the engine.

- All new Rust code must include tests in `engine/tests/` or inline `#[cfg(test)]` modules.
- All new Python APIs must have pytest coverage in `tests/`.
- SIMD paths must include portable fallback — never assume AVX-512 or AVX2 availability.
- Text that a user receives, such as a report or generated Verilog, is compared as a whole with an approved copy
  in `tests/__snapshots__/`. When the change is intended, write the copy again with
  `python -m pytest tests/test_generated_output_snapshots.py --snapshot-update` and review its difference in the
  same commit. A copy shows that the text changed, not that it is right: test the behaviour as well.
- A warning ends its test. A test that provokes one asks for it with `pytest.warns`, or names it in a
  `filterwarnings` mark. `pyproject.toml` lists the few exceptions for the whole suite, each with its reason.
- A simulated test bench ends a failed check with `$fatal(1, "what is wrong")`. Icarus Verilog returns success
  after `$finish(1)`, so the hook `simulation-fault-verdict` refuses `$finish` with any argument but 0.

The federation archive tests use the production Studio frontend build. Run
`npm ci` and `npm run build` in `studio/frontend` before running
`tests/test_federation/test_studio_remote_bundle.py` with pytest. On an x86_64
processor without AVX2 the build needs the bundler's WebAssembly binary; the
[installation manual](docs/studio/manual/installation.md) has the commands.

Benchmark records bind the digests of the sources they were measured on, and
the benchmark coverage census says which records still describe the sources in
the tree. A commit that changes a bound source writes the census again with
`python tools/benchmark_coverage_census.py --write`. The pre-commit hook
`benchmark-coverage-census-drift` checks the census on every commit, and the
preflight's pre-commit range runs it before a push. A change of documentation or
comments only can be reviewed in `benchmarks/source_change_reviews.toml` instead
of measured again; the census accepts the review only while the source has the
reviewed bytes and its code equals the code the record measured, and any change
of code needs a new measurement.

A commit that adds or changes a file under `benchmarks/results` stages it and
describes the folder again with
`python tools/benchmark_evidence_crate.py --write`; the hook
`benchmark-evidence-crate-drift` checks the description.

Python coverage includes isolated worker processes through the configured
`subprocess` patch and source directory, including scripts that run without
importing the package. The `_exit` patch saves watchdog observations before an
immediate process exit. Each process writes separate data; pytest-cov combines
it into the current batch, and `--cov-append` retains earlier batches. Keep both
patches and the parallel setting when changing the coverage runner.

The root `conftest.py` starts JuliaCall before any test can import Torch.
`juliapkg` resolves its Julia project again whenever that project was last
resolved for another checkout, interpreter or Julia executable, and the default
project of a virtual environment is shared by every checkout that uses it.
Unless `SC_NEUROCORE_REQUIRE_JULIA=1` is set, a project that would be resolved
again stays untouched: JuliaCall is left uninitialised, the run summary says
so, and modules gated by `tests/julia_requirement.py` skip. To run them from
another checkout, point `PYTHON_JULIAPKG_PROJECT` at a private copy of the
project and set `SC_NEUROCORE_REQUIRE_JULIA=1`. The main CI workflow sets it
for every job.

Hosted CI partitions the complete test-module list into eight shards for each
supported interpreter, CPython 3.14 and 3.15, then runs each shard in
memory-reclaiming batches. Every module runs once on each: on 3.14 with coverage,
on 3.15 without. The interpreter-independent formal proofs run on 3.14 alone.
Focused coverage and backend gates are distributed among the 3.14 shards. The
`test (3.15)` check repeats the result of all shards under a stable name. The
required `test (3.14)` check requires all test shards to succeed. It combines all
eight indexed coverage artefacts and native Windows refusal data before applying
the unchanged 100% gate. A failed, absent or misidentified shard cannot pass.
A red batch does not stop the batches behind it, so one run shows every red test
of a shard. The focused gates of that shard run as well, and the check of the
joined coverage reports its gaps also when a shard is red.

A focused gate measures a few source files with their own tests and wants every
statement and branch of them. `tools/focused_coverage.toml` lists such gates with
the shard that runs each one, and `tools/focused_coverage.py` runs them. Add a
gate there, not as a step of the workflow. Run the gates of one shard, or check
the table alone, from the repository root:

```bash
python tools/focused_coverage.py --shard 3 --shard-count 8 --work "$(mktemp -d)"
python tools/focused_coverage.py --shard-count 8
```

A step that needs more than a few commands keeps them in a script below
`.github/scripts/ci/`. The length of the main CI workflow is recorded in
`tests/test_tools/test_focused_coverage.py` and may only fall.

Inspect a shard without running tests or replacing existing coverage data:

```bash
bash tools/run_full_cov.sh --shard=1/8 --list-files | tr '\0' '\n'
```

`--list-files` emits NUL-delimited repository-relative paths. Shard assignment
does not depend on `--batch-size`; choose batch size for process memory limits.

CI builds the release engine wheel once per Python ABI and shares that run's
artefact with its test shards. Ready-to-install wheels use exact source,
dependency, toolchain and platform cache keys. Local installer commands still
build the engine unless `SC_NEUROCORE_CI_ENGINE_WHEEL_DIR` names the downloaded
directory; a missing, duplicate or ABI-incompatible wheel fails admission.

One planning job publishes the module assignments for every Python lane before
the test matrix starts. Per-lane JUnit durations from successful runs on main
put the longest modules on the least-loaded shards. New modules receive the
median duration for live modules in their lane. Without history the plan uses
deterministic round-robin assignment. Each runner reports the paths from its
completed batches. The verification job discovers modules again in its own
checkout, checks that the plan includes them all, and compares each runner's
reported modules with its assignment. Only a successful main push run
publishes a new timing cache.

```bash
bash tools/run_full_cov.sh --shard=1/8 --timings=pytest-durations.json --list-files
python tools/pytest_shards.py record --reports=test-results --output=pytest-durations.json
```

Both planning tools read the modules below `tests`. For a suite in another
directory, give that directory as `--tests-root`. The desktop bundle workflow
plans `studio/desktop/tests` this way.

The planner uses `SCN_CI_SHARD_COUNT` for both the plan and the matrix indices.
The planner projects run times only when it has measured more than half the
modules in a lane. Above 15 minutes it suggests a shard count for that target.
Even with sparse data it flags the slowest measured module if that module alone
exceeds the target. Increase capacity
based on successful end-to-end measurements, including queueing and setup.

Installed-wheel CI runs `tests/test_engine_global_pickle.py` from an external
consumer directory. It round-trips every public native class/function global
through every supported pickle protocol and verifies object identity. Binding
tests separately exercise instance persistence or refusal, inputs and mutation.

### Tool versions

Every tool version the workflows, the composite actions and the pin files declare
is the one answer `tools/toolchain_manifest.toml` gives. That covers the runner
images (`ubuntu-24.04`, as on the development host), Python, Rust stable and its
dated nightly, Go, Node, npm, pixi, Julia, Mojo and the Ubuntu packages whose
version shapes a result.

- `python -m tools.toolchain_manifest --check` names any declaration that
  differs, and the `toolchain-manifest` pre-commit hook runs it.
- `--check-host` asks the tools on your `PATH` (the project `.venv/bin` first)
  for their versions and names every package under `studio/frontend/node_modules`
  that differs from the lock; `npm ci` in `studio/frontend` puts it right.
- Raise a version in the manifest first, then change every declaration the check
  names.

### Frontend toolchain

Use the Node version pinned in the workflows and npm 12.2.3, as declared by
`studio/frontend/package.json`. When the installed npm version differs, run
`npx --yes npm@12.2.3 ci` from `studio/frontend`; the same prefix can run the
package scripts without changing the shared machine's global npm installation.
The producer and federation test host use matching React singleton versions.

### Frontend coverage ledger

`studio/frontend/coverage-ledger.json` records the statement and branch
coverage Vitest reaches for maintained frontend source. The admitted paths
include executable JavaScript and TypeScript throughout the frontend
directory. Named test, support, tooling and configuration paths are measured
by their own checks or excluded as declared in the accepted policy. It is a
ratchet, not a claim: a file may not fall below its recorded value, and a file
the ledger does not know must be at 100%. The coverage command runs the
frontend suite, the candidate workbench cases and the native graph lifecycle
tests in the same V8 run. The candidate and graph cases start the actual
Studio backend, so install the Studio Python dependencies alongside the
frontend tools. The frontend CI job installs the
same locked backend dependencies used by the live browser tests. The guided
catalogue journey also uses GCC, Icarus Verilog, the shared Yosys SDK and the
pinned nextpnr iCE40 toolchain.

```bash
python -m pip install --require-hashes -r requirements/runtime.txt -r requirements/hub.txt
python -m pip install --require-hashes --only-binary :all: -r requirements/ci-torch-cpu.txt
python tools/ci_install_editable_only.py
```

Run the coverage commands from `studio/frontend`. Set
`SC_NEUROCORE_STUDIO_CANDIDATE_PYTHON` to the Studio environment's interpreter
when it differs from `python` on PATH.

```bash
npm run test:coverage-ledger
node scripts/coverage-ledger.ts accept coverage/ledger/coverage-summary.json coverage-ledger.json
```

Both commands compare the measured paths with the current source tree before
using the percentages. A report with missing or obsolete paths names them and
leaves the ledger untouched, including when creating the first ledger.

The check names lower or unmeasured files and requires 100% for new source.
After an improvement or a source retirement, `accept` writes the ledger from
the full run. It refuses to lower the surviving per-file floors.

Version 2 requires a `reason` and `todo` on every entry below 100% in either
measure. Describe the measured gap and the behaviour to verify through the
application. Name any focused cohort that already measures the file in full.
`accept` keeps the debt record through partial improvements and removes it
when both measures reach 100%. The protected check retains historical
version 1 baselines for comparison and rejects a return to that format once
the version 2 ledger is accepted.

The pre-push gate and hosted frontend job load the checker from accepted Git
history. Pull requests use their target base and pushes to the default branch
use the preceding accepted tip. Other pushes compare with the merge base of
the default branch. The first adoption uses the independently reviewed
bootstrap candidate. Keep retained source entries and increase the per-file
and aggregate floors only after measuring the improvement.

Hosted CI records executable ranges from default, compiler, candidate and
hardware cohorts for the exact same commit. It checks changed production
statements and branch decisions against those ranges. A focused cohort can
qualify a source it independently covers at 100%. The default cohort keeps
its own denominator and floors, with coverage collected from the instrumented
Vitest Chromium cases alongside its other projects. Playwright's built-bundle
journeys provide separate behavioural evidence without changing those counters.

### Scientific replay coverage

The scientific replay profile measures the analysis API, named analysis jobs,
experiment resolution and equation simulation with full statement and branch
coverage. After those checks pass, the coverage shard records the observed
statements for the four modules in its package trace. The package coverage
union checks each module again at 100% with line exclusions disabled.
The replay pack test profile contributes its separately measured statements
to the same union and is checked there at 100% under the same rules.

The precision comparison requires full statement and branch coverage through
the public Studio endpoints, Python API and C compiler. The focused profile
verifies the source without line exclusions and contributes its statements to
the package coverage aggregate. The regular suite also runs the injected
compiler configuration and subprocess faults.

### Hardware catalogue coverage

The hardware catalogue uses three separate metadata modules: current synthesis
profile definitions, their hardware/NIR projection, and the public HTTP route.
Their focused gate retains branch and subprocess tracing and requires 100%:

```bash
python -m pytest tests/test_studio_hardware_catalogue.py \
  tests/test_studio_synthesis_target_profiles.py \
  tests/test_studio_hardware_catalogue_routes.py -q \
  --cov --cov-config=tests/studio_hardware_catalogue.coveragerc \
  --cov-report=term-missing --cov-fail-under=100
```

The frontend CI job runs the catalogue/modal DOM and shared HTTP transport tests with
per-file statement, branch, function and line thresholds of 100%. The real
backend browser contract is `e2e/hardware-catalogue-live.spec.ts`, selected by
`playwright.live.config.ts` in the native Studio lane. It checks registration
conservation, target selection and refusal/retry without synthesising or
programming hardware. These checks attest the software catalogue, not a vendor
SDK or physical device. Shared-host local checks remain module-specific and
serial; the commands above describe the hosted gate.

### Studio live browser suites

Every browser test runs against a real service, so there is no default
Playwright configuration: name the one that starts the servers a spec needs.

| Configuration | Live specs | Hosted run |
|---|---|---|
| `playwright.live.config.ts` | candidate authoring and jobs, hardware catalogue, catalogue to silicon, equation IR, training preregistration, training conversion | test job, primary leg, "Native equation compiler browser workflow" |
| `playwright.event.config.ts` | event training | test job, primary leg, "Event training browser acceptance" |
| `playwright.graph.config.ts` | network canvas and notebook, guided flow, recording form, a project's recordings, workbench accessibility, trace custody, fit, reference pages, review, notebook export, candidate authoring | frontend job |
| `playwright.export.config.ts` | experiment export and examples, citation copying, share links, saved sessions, operator readiness, sign-out, administration view, outdated results | frontend job |
| `playwright.timing.config.ts` | render timing | frontend job |
| `playwright.federation.config.ts` | the built panel inside another page | frontend job |

Each run of the export, graph, live and timing configurations stores its
projects in a folder of its own below the temporary folder and removes it at
the end. A `SC_NEUROCORE_STUDIO_PROJECT_ROOT` of your own is left alone. To
keep what a live run stores, name a fresh directory in
`SC_NEUROCORE_STUDIO_LIVE_PROJECT_ROOT`. `npm run test:browser-run-folder`
checks this for every configuration that starts the service.

The event suite needs two settings that nothing else sets. It previews the
built bundle, so run `npm run build` first:

```bash
cd studio/frontend
npm run build
export SC_NEUROCORE_STUDIO_EVENT_TEST_ROOT="$(mktemp -d)"   # fresh and absolute
export PYTHONPATH="$(git rev-parse --show-toplevel)"        # the server imports tests.event_dataset_support
npx playwright test --config playwright.event.config.ts
```

`tests/test_tools/test_ci_live_browser_specs_contract.py` reads every workflow's
Playwright invocations with the configurations they name and the file lists
they pass. It fails when no workflow runs a live spec, when a run names no
configuration, and when the event suite runs without those two settings. The live job uses a fresh temporary directory
for the benchmark consent test so that a previous contribution cannot affect
the leaderboard. Before the installed browser run, both release workflows
also compare Playwright's unfiltered case list with the actual workflow
selections, including filters forwarded through npm. The inventory lists
manual render timings separately. Discovery checks selection only. The
browser reports record which cases passed.

The installed Chromium profile also checks project recovery across a desktop
service restart. It saves a two-equation project through the workbench, closes
the browser and service, and opens the saved revision in a fresh browser on
the same desktop profile. Each export must match the analytic solution at
all 20 sample times, and the two CSV files must be byte-identical.

### Studio accessibility scan

The native Studio browser job checks the production frontend against a real
FastAPI backend. It visits each workbench view after a simulation in both
source modes and scans the onboarding, keyboard help, hardware catalogue
and import dialogues. It runs the axe WCAG 2.0, 2.1 and 2.2 A and AA rule
tags. Manual keyboard, screen-reader and visual checks still matter for
conformance.

From `studio/frontend`, after installing the Studio Python dependencies
and the locked frontend dependencies, run these commands.

```sh
npm run build
npx playwright install chromium
SC_NEUROCORE_STUDIO_LIVE_BUILT=1 npm run test:e2e:live -- accessibility-scan-live.spec.ts
npm run test:accessibility-baseline
```

The scan uses a project store of its own, like every browser run above.

Each baseline entry identifies one existing finding by view or dialogue,
axe rule and rendered target. A new finding fails the check. A resolved
finding also fails until its stale baseline entry is removed. Inspect the
attached scan output and reproduce any difference before updating the
baseline. Keep the negative control for an unnamed button enabled.

### Candidate dimensional admission coverage

Candidate dimensional admission has a separate branch-coverage gate over its
four static unit modules. It exercises the actual candidate validation,
simulation and review API as well as expression and unit algebra:

```bash
python -m pytest tests/test_studio_candidate_units.py \
  tests/test_studio_candidate_unit_expressions.py \
  tests/test_studio_candidate_unit_functions.py \
  tests/test_studio_candidate_unit_values.py \
  tests/test_equation_units_runtime.py \
  tests/test_studio_candidate_api_refusals.py -q \
  --cov --cov-config=tests/studio_candidate_units.coveragerc \
  --cov-report=term-missing --cov-fail-under=100
```

The real browser contract in `e2e/candidate-authoring-live.spec.ts` retains a
valid AdEx candidate through authoring, simulation, review, export and workspace
reopen, and checks located refusals for a parseable voltage-as-time declaration.
These gates check dimensional admission and unchanged numeric execution, not
independent scientific validation or catalogue promotion.

### Candidate process jobs and storage custody

Catalogue-to-candidate preparation is enrolled in the same exact Python and
frontend coverage gates. `tests/test_studio_candidate_catalogue.py` reads every
bound canonical schema through the actual HTTP route, checks declaration and
source conservation, then runs a completed proposal through durable simulation
and review. The native frontend runner also covers proposal preview, explicit
replacement and delayed/disconnected HTTP response ownership. The real browser
case in `e2e/candidate-authoring-live.spec.ts` continues through validation,
diff, jobs, downloads and workspace reopen; it also runs in installed-wheel
acceptance. These checks establish proposal custody, not independent scientific
acceptance or catalogue promotion.

The native candidate frontend cohort uses the actual FastAPI server and
supervised Python workers. From `studio/frontend`, run:

```bash
npx vitest run --config vitest.candidates.config.ts
```

It retains per-file statement, branch, function and line thresholds of 100%
for the request client, record parser, observation hook, history and panel.
The tests forward real backend responses through controlled loopback sockets
to check delayed replies and disconnections without replacing fetch or the
scientific runtime. Set `SC_NEUROCORE_STUDIO_CANDIDATE_PYTHON` to select an
existing Studio interpreter and `SC_NEUROCORE_STUDIO_CANDIDATE_COVERAGE_DIR`
for reports. The real Chromium contracts are
`e2e/candidate-authoring-live.spec.ts` and `e2e/candidate-jobs-live.spec.ts`.

The candidate gate combines branch and subprocess observations
from the candidate workflow and the owning storage protocol/client tests,
then applies `tests/studio_candidate_jobs.coveragerc` at 100%. Preserve both
the candidate and storage modules in that report; admission, actor custody,
cancellation and artefact reads cross the isolated authority boundary.
Use a short, test-owned `TMPDIR` for its Unix socket names. Hosted CI uses
`RUNNER_TEMP`; shared-machine checks remain serial, module-specific and bounded.

`tests/test_studio_distribution.py` also compares real installed-wheel jobs
with source results for Euler, declared-order Gauss–Seidel and seeded
diffusion through both direct wheel and sdist-to-wheel builds. Its missing
installed worker control must fail rather than import the checkout; a corrupt
installed parent schema must fail the review job without leaking its contents. These
checks establish software result and artefact custody, not independent
scientific acceptance or OS isolation.

### Hosted Studio job coverage

The coverage workflow runs the real hosted job API, worker and
request schema tests with the native engine installed. A separate interpreter
reuses the installed dependencies without the engine wheel. The actual Studio
ASGI application advertises only analysis, executes a simulation and serves
the recorded result over loopback HTTP. The test requires separate traces
from the API and the analysis worker before their data enters the union.
An operator opens the process result after a backend restart. The test verifies
the recorded artefact size and digest, refuses bytes changed on disk, and
checks that the original artefact can be downloaded after recovery.
`tests/studio_host_jobs.coveragerc` requires 100% across the hosted endpoints,
request schema, worker, and operator job routes.
The workflow retains the case timings, process traces and JSON coverage report.

### Equation compiler frontend coverage

From `studio/frontend`, `npm run test:compiler-coverage` checks the compiler
controls, store ownership and project/session custody with per-file statement,
branch, function and line thresholds of 100%. Its Inspector integration starts
the real FastAPI server and native compiler workers; the Python environment
must provide the Studio runtime and the matching native engine. Set
`SC_NEUROCORE_STUDIO_COMPILER_PYTHON` to select that interpreter. The server
takes a free loopback port when it starts. CI runs it in the primary native lane.
The run keeps API logs and jobs below `TMPDIR`; set
`SC_NEUROCORE_STUDIO_COMPILER_COVERAGE_DIR` for its coverage reports.
The DOM test observes download payloads; the real browser cases separately
verify file delivery and evidence manifest digests.

### Installed Studio browser acceptance

Publishing and release verification install one Python wheel and one native
engine wheel into two fresh Python 3.14 environments on Linux. Publishing uses
the matching Linux engine artefact. Release verification builds it from the
locked Cargo graph. Both environments use the same runtime and Studio locks.

- **Base** omits PyTorch. The browser checks that a failed run still explains
  the missing dependency after a service restart. It also checks the CLI's
  installed UI, a fit against held-out data, and checkpoint import and export.
  For recordings, one browser compresses a binary spike raster with the Rust
  address-event codec and downloads the verified file. A second browser opens
  that file without supplying a sample rate. The test checks the clock on both
  receipts, matches each download to its job and compares every decoded sample
  with the original, including a silent frame and the final one-sample frame.
  A damaged copy must show a checksum error and withdraw the previous download.
- **CPU training** adds the locked CPU build of PyTorch and its dependencies.
  The browser checks conversion, preregistered criteria, checkpoint import and
  exact continuation. A resumed run must match an uninterrupted run in its
  metrics, tensors, optimiser and random generator state.

The browser also checks Poisson constructor inputs and replay, an exact 63-bit
seed in the catalogue and equation workspaces, project saves, local sessions,
downloads and a separate replay interpreter. The installed native engine
compiles authored equations and replays source and RTL. Candidate jobs retain
request bytes across draft changes and reloads, export the review packet and
cancel a long reference job through its supervisor.

Start in the repository root with the built Studio wheel in `dist/`, its
matching engine wheel in `dist-engine/`, and a fresh absolute `RUNNER_TEMP`
directory. Use the pinned Python, Node and npm versions, install the frontend
dependencies with `npm ci` in `studio/frontend`, and make Icarus Verilog and
Chromium's system dependencies available. A shared host needs a disposable
user directory. Each test root has its own jobs, project store and audit log.

```sh
set -eu
python -m venv "$RUNNER_TEMP/installed"
base="$RUNNER_TEMP/installed/bin/python"
"$base" -m pip install --require-hashes -r requirements/runtime.txt -r requirements/hub.txt
"$base" -m pip install --no-deps dist/sc_neurocore-*.whl dist-engine/*.whl
python tools/studio_installed_acceptance.py --python "$base"
bash .github/scripts/prepare-installed-studio.sh dist/sc_neurocore-*.whl dist-engine/*.whl

cd studio/frontend
npx playwright install chromium
evidence="$RUNNER_TEMP/installed-studio-browser"
export SC_NEUROCORE_STUDIO_INSTALLED_PYTHON="$base"
export SC_NEUROCORE_STUDIO_INSTALLED_TEST_ROOT="$evidence/base"
SC_NEUROCORE_STUDIO_EVENT_TEST_ROOT="$(mktemp -d "$RUNNER_TEMP/event-discovery.XXXXXXXX")"
export SC_NEUROCORE_STUDIO_EVENT_TEST_ROOT
"$base" -I ../../tests/test_tools/test_ci_live_browser_specs_contract.py
npx playwright test --config playwright.installed.config.ts --project=installed-chromium
export SC_NEUROCORE_STUDIO_INSTALLED_PYTHON="$RUNNER_TEMP/installed-training/bin/python"
export SC_NEUROCORE_STUDIO_INSTALLED_TEST_ROOT="$evidence/cpu"
npx playwright test --config playwright.installed.config.ts --project=installed-training-chromium
sha256sum --strict --check "$evidence/wheel.sha256"
node scripts/verify-installed-journeys.ts "$evidence"
```

The preparation script checks the installed modules against both archives
and runs the public training workers. It checks that known refusals keep their
remedies and that a model mismatch keeps its diagnostic local. Both profiles
must reject the other profile's dependencies and an archive repacked under
the same name. Start with a fresh directory for each attempt.

Use `@installed-journey:` for base cases and `@installed-training:` for CPU
cases. Give each parameter variant its own identity and register it in
`studio/frontend/scripts/verify-installed-journeys.ts`. A missing, duplicate,
retried, skipped or misplaced case fails verification. Each report records the
interpreter, module path and digest of its own package inventory. Both workflows
retain those reports, the inventories, worker outcomes, wheel checksums and any
failure traces. To select an existing browser, set
`SC_NEUROCORE_STUDIO_BROWSER_EXECUTABLE`. CI uses Playwright's locked Chromium.
These checks do not attest federation-host adoption or hardware execution.

### Commit Messages

Follow the Conventional Commits form, `type(scope)!: summary`. The scope is lower case and optional, and `!`
marks a breaking change. The types are `build`, `chore`, `ci`, `docs`, `feat`, `fix`, `perf`, `refactor`,
`revert`, `security`, `style` and `test`, plus the project's `bench`, `evidence` and `release`:

```text
feat(scope): short description
fix(scope): short description
docs(scope): short description
```

`tools/commit_subject_check.py` holds every subject to this form at three points:

- **When you commit:** the `commit-msg` hook of `.githooks` (`make install-hooks`), or pre-commit's
  `conventional-commit-subject` hook (`pre-commit install --hook-type commit-msg`).
- **Before a push:** the push hook's preflight checks every commit of the range.
- **In CI:** the `commit-subjects` job of `change-review.yml` checks every pushed or proposed commit.

Git's own merge subjects are left as they are. A `fixup!` or `squash!` commit passes the hook but not the push.

Examples:

```text
feat(bitstream): add rotate_left method for HDC permutation
fix(simd): correct AVX2 popcount for non-aligned buffers
docs(readme): update benchmark table for v3.8
```

## What to Contribute

**High-value contributions:**

- New SIMD kernels (ARM SVE, RISC-V Vector)
- Additional HDC similarity metrics
- Jupyter notebook tutorials
- Performance benchmarks on new hardware
- Bug reports with reproducible test cases

**Please discuss first** (open an issue) before:

- Changing the public Python API
- Modifying the IR op set
- Adding new crate dependencies

## Submitting a Pull Request

1. Run `make preflight` — every gate it runs must pass
2. Add a changelog fragment if the change is user-visible; [changelog.d](changelog.d/README.md) says how
3. Ensure SPDX headers are present on new files
4. Open a PR against `main` with a clear description
5. Reference any related issues

## Makefile Targets

| Target | Description |
|--------|-------------|
| `make test` | Python tests with coverage |
| `make test-rust` | Rust engine tests |
| `make test-all` | Both Python and Rust |
| `make lint` | ruff format + ruff check |
| `make fmt` | Auto-format Python + Rust |
| `make bandit` | Security static analysis |
| `make sast` | Alias for bandit |
| `make preflight` | The gates that guard what the change touched; no test suite |
| `make preflight-full` | Every gate and the whole test suite |
| `make preflight-fast` | The same as `make preflight` |
| `make install-hooks` | Install git pre-push hook |
| `make bench` | Python benchmarks |
| `make bench-rust` | Rust Criterion benchmarks |
| `make bridge` | Build Rust bridge via maturin |
| `make docs` | Live docs preview |
| `make docs-build` | Build docs (strict mode) |
| `make build` | Build sdist + wheel |
| `make docker-build` | Build Docker image |
| `make docker-run` | Run Docker image interactively |
| `make clean` | Remove build artefacts |

## Licence

By contributing, you agree that your contributions will be licensed under the [GNU Affero General Public License v3.0](LICENSE). For commercial licensing enquiries, contact protoscience@anulum.li.
