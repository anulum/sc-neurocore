<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — Standalone Linux desktop wheel assembly -->

# Assemble the Linux desktop runtime

The wheel assembly command replaces the complete distribution set in an existing
standalone Python build directory. It uses the original wheel archives and PyPA
installer to generate relative console launchers and their installed `RECORD`
entries. Run it before creating the desktop bundle manifest or delivery archive.

Use a separate build interpreter with the project's locked build dependencies.
The target must contain its own Python executable and standard library. A virtual
environment whose base Python is outside the target is refused. The control
interpreter, uv executable, wheel inputs and receipts must all be outside the
target. Managed installed desktop versions are refused; use build staging.

The producer supports Linux launchers. The execution host needs `/usr/bin/env`
with `-S` support, `/bin/sh`, `dirname` and `realpath`. A single comment-only
shebang dispatches to the adjacent interpreter; the original Python body stays
unchanged, including encoding declarations, module docstrings and future imports.
See the [GNU env shebang contract](https://www.gnu.org/s/coreutils/manual/html_node/env-invocation.html).
All resource and whole-job limits belong to the admitted
build host profile; the command also requires a finite deadline for each child.

## Select the exact archives

Acquire wheels using the selected hashlocked runtime and federation requirements,
the exact core/native/SDK build inputs and the selected seed tooling. Include
every distribution already installed in the target, including packaging tools.
There must be exactly one wheel per normalised distribution name. Source builds
and channel substitution are separate decisions; this command neither resolves
dependencies nor rebuilds wheels.

Place the selected archives beside a UTF-8 JSON catalogue. Its fields are:

| Field | Required value |
| --- | --- |
| `schema_version` | `studio.desktop.wheel-catalog.v1` |
| `python_version` | The target's full stable Python version, at least 3.11 |
| `platform` | The target's actual Linux `sysconfig.get_platform()` value |
| `wheels` | Nonempty array with one exact archive declaration per distribution |

Each wheel declaration has precisely `filename`, `sha256` and `size_bytes`.
`filename` is one archive basename, `sha256` is its complete lowercase SHA-256 and
`size_bytes` is its positive integer byte length. Symbolic links, duplicate JSON
fields, unknown fields and duplicate distributions are refused. The reader also
checks the wheel's original member hashes, distribution metadata and declared
Python requirement. The isolated target inventory probe uses only Python's
standard library. Wheel compatibility comes from the selected runtime's actual
`python -I -B -m pip --isolated debug --verbose` command, with its original output retained.
The child uses `PIP_CONFIG_FILE` set to the operating system's null device;
ambient configuration and pip option variables cannot select foreign tags.
The parser checks the complete reported tag count and refuses a changed output
contract. The selected pip archive is part of the same pinned input closure;
the target does not need the build interpreter's `packaging` dependency.
Pip documents this diagnostic output as
[provisional](https://pip.pypa.io/en/stable/cli/pip_debug/); requalify this
consumer when changing the selected pip archive.

`inspect_runtime()` executes both diagnostics and validates the live installed
files. Its public `parse_runtime_inventory()` decoder can also validate captured
report bytes against a selected catalogue. Decoding a report alone does not prove
that the current runtime still contains those files; retain the live probe and
its command receipts for assembly qualification.

After normal hashlocked acquisition, create the catalogue with:

```bash
python -m tools.studio_desktop_wheel_catalog \
  --directory "$selected_wheels" \
  --output "$selected_wheels/catalog.json" \
  --python-version "$actual_python_version" \
  --platform "$actual_python_platform"
```

The command includes every `.whl` archive in that directory and validates it
before creating the new file. An existing output is refused. The interpreter
values must come from the actual target. This snapshots already selected inputs;
dependency resolution, trusted source selection and lock verification remain
the acquisition producer's responsibility.

The exact upstream PySide6 Essentials 6.12.0 Linux wheel includes two generated
bytecode cache members that PyPA installer 1.1.0 does not install. The shipped
`tools/studio_desktop_generated_bytecode.toml` binds only that complete archive
SHA-256, those two paths, their original RECORD hashes and sizes, and their
RECORD-verified Python source companions. Every original archive member remains
integrity-checked. Any other cache member or archive pin is refused. A pin change
requires requalification; a cache-free upstream wheel needs no exception. The
6.12.1 wheel, which the current locks name, carries no cache member. The exception
therefore serves only the published baseline, whose lock names 6.12.0, and ends
with it.

## Inspect, then apply

Run the tools module from the repository root, using the separate build
interpreter. Substitute the paths and timeout from the admitted build job:

```bash
python -m tools.studio_desktop_install_wheels \
  --runtime "$runtime_prefix" \
  --catalog "$wheel_catalog" \
  --uv "$uv_executable" \
  --receipts "$plan_receipts" \
  --timeout-seconds "$command_timeout"
```

Without `--apply`, the command verifies the complete installed inventory and
every installed `RECORD`, preserves the original records and runs uv's normal
uninstall dry run. It writes `plan.json` and leaves the target unchanged. Receipt
directories must be new; an existing directory is never overwritten.

To perform replacement, repeat with `--apply` and a different new receipt
directory. This performs a normal named uninstall before writing new files,
then installs the complete original wheel set through PyPA installer. Unlinking
old files first avoids truncating an existing hard link into a shared wheel
cache. Installed metadata records the standard installer identity and contains
no local source URL.

Before uninstalling, the producer also plans shared file ownership from the
complete original closure. Multiple library owners must declare identical
payload hashes, sizes and executable modes. Shared generated scripts are
refused. Each admitted file is created once through the normal installer; a
later owner may retain it only if this same destination instance created it
and its inode, link count, mode and bytes still match. The incoming bytes must
also match. Each owner receives the normal `RECORD` entry without rewriting
the shared file. An unrelated existing file, another destination instance,
symbolic link or mismatch is refused. The broad overwrite option is refused.
The plan and result record every admitted shared path and its archive owners.
Each owner retains ordinary `RECORD` uninstall semantics: uninstalling one
owner removes its shared path. Updates must therefore replace the complete
selected distribution set.

After installation, the command checks the exact package set, all installed
records, original wheel payloads, transformed Python data-script bodies,
launcher prefixes and `uv pip check`. It rechecks all original archive bytes.
Only a complete successful replacement writes `result.json` with
`"state": "installed"` under `studio.desktop.runtime-assembly.v2`. The result
separately records all original member bindings, the exact non-installed
upstream bytecode dispositions and the policy file SHA-256. Normal PyPA output
must not contain those two caches; another installation path retaining them
must match their original bytes. No original wheel or RECORD is edited.
Original command arguments, stdout, stderr and process
cleanup observations are retained for each child command.

Replacement is a staging operation rather than an atomic installed-app update.
A failed apply can leave the staging runtime incomplete. Retain its diagnostics
and repair or recreate the owned staging input before trying again. Use the
desktop installer's separate update and rollback operations for installed user
versions.

## Qualify the resulting runtime

An assembly result always reports `bundle_sealed: false` and
`desktop_acceptance: false`. Move the complete staging runtime to another owned
path with the original prefix unavailable, then exercise its real generated
entry points and core/native/SDK/Qt imports. Verify the installed records again
after movement. Successful archive integrity alone does not prove relocation.

After runtime qualification, compose the complete bundle:

```bash
python -m tools.compose_studio_bundle \
  --runtime "$runtime_prefix" \
  --assembly "$apply_receipts/result.json" \
  --output "$new_bundle_directory" \
  --version "$bundle_version" \
  --compatibility-key "$data_contract_sha256"
```

The command copies the runtime and adds the two files that the installer needs
beside it: `install.sh`, which starts the installation with the bundled Python,
and the menu icon. Both come from the package installed in that runtime, so a
bundle never mixes source revisions. It also adds the empty directory
`PySide6/Qt/resources/locales`. Qt WebEngine 6.12 creates that directory in its
own installation when it shows the first page. Without it in the sealed content,
the first start would change the installed version, and the installer would
refuse to replace, roll back or remove it. The command then seals the content in
`bundle.json` and prints the build identity. It refuses a receipt that is not
the completed assembly of this runtime, an output inside the runtime and an
existing output. A bundle refused at the seal stays without `bundle.json`, for
inspection. Composing a bundle does not qualify its compatibility key.

Prepare the Linux delivery from this verified bundle and write it to a new file
outside the source directory.

```bash
python -m sc_neurocore.studio.desktop.archive --prepare-release \
  "/path/to/verified-bundle" "/path/to/output/SNN-Studio-linux-x86_64.tar.gz"
```

Use the printed archive checksum and output build identity for acceptance. The
producer removes group and other write permission from ordinary archive entries
and includes the private Qt WebEngine `resources/locales` directory in the
output manifest. The locale directory uses mode `0700` because each desktop
user owns a separate installation. Qt can then open its window without adding
that directory to the installed payload. All original files, including locale
data, retain their contents and executable bits. Preparation preserves link
targets, the version and the declared compatibility key, and leaves source
permissions and wheel caches intact. The export command without
`--prepare-release` reproduces the source layout and its original seal.

Final acceptance uses the prepared archive:
application launch, compilation, save/restart/reopen, export, update and
data-preserving rollback. SDK and federation-host acceptance remain separate
requirements. Runtime assembly does not change the Studio interface or its
layout.

## Test the complete bundle

Every CI run also assembles the runtime with the wheel built from its own source
and composes two bundles from it (`.github/workflows/studio-desktop-bundle.yml`).
Four parallel shards run every test in `studio/desktop/tests` that needs a
complete bundle: delivery archives, first installation, update, rollback,
removal, ownership, damage, recovery and the start from the application menu.
A new test joins them as soon as it uses the `desktop_bundles` or the
`assembled_runtime` fixture. One plan per run gives each test module to one
shard, longest first by the durations of the last run on `main` in which every
shard passed. The last job verifies that every planned module ran.

`studio/desktop/bundle-coverage.ini` covers the five delivery and installer
modules and the composing tool, with no exclusions and a 100% threshold for
statements and branches. The coverage union receives the statements of the five
package modules.

To run one of these tests by hand, set `SC_NEUROCORE_DESKTOP_TEST_BUNDLES` to a
JSON array of two bundle directories. The tests of the composing tool need
`SC_NEUROCORE_DESKTOP_TEST_ASSEMBLY`, a JSON array of the assembled runtime and
its `result.json`.

## Test inputs

The complete runtime cohort lives in `studio/desktop/assembly_tests`, with one
dedicated test module for each assembly tool. It runs through the reusable
`.github/workflows/studio-desktop-runtime.yml` lane. The normal test-tree
discovery script remains unchanged.

One producer acquires the original standalone interpreter and the exact runtime,
script-format and foreign-ABI archive profiles. It creates the three catalogues
and shares one input artefact with a checksum manifest and source revision.
The consumer requires that producer to succeed, downloads its exact artefact ID,
and verifies the manifest digest, complete file set, every file checksum and
matching source revision before using any input. An artefact digest mismatch
fails the download.

The consumer uses `requirements/studio-assembly-tools-linux-x86_64.txt` for its
complete controller environment. Its adjacent `.in` file selects the maintained
profiles and pinned acquisition tools; the generated `.txt` retains exact
versions and hashes for the blocking dependency audit. The runtime and two
archive-control profiles are separate locks. Existing first-party baseline
wheels are test inputs, separate from artefacts built for a new release.

The consumer seeds one standalone runtime offline through normal hashlocked uv
installation, including a same-version reinstall of bootstrap pip. It compares
actual collection with executed JUnit cases and requires zero skips, failures
or errors. `studio/desktop/assembly-coverage.ini` covers all six complete tool
modules, including branches and subprocesses, with no exclusions and a 100%
threshold. The input job has a 15-minute ceiling and the consumer a 60-minute
ceiling; bounded child commands use the remaining job time after setup and a
two-minute diagnostics reserve. The lane retains original commands, output,
process receipts, membership and coverage data.

The dedicated wheel-catalogue tests require
`SC_NEUROCORE_STUDIO_ASSEMBLY_INPUTS` to name the directory containing the exact
published pip 26.2.2 and locked Pint 0.26.2 wheel archives. Their full SHA-256
values are checked before each test uses a private copy. The Pint wheel's
original Python requirement provides the real incompatible-version control;
no substitute wheel is generated. Missing inputs fail the tests. Acquisition
must happen explicitly in the owning CI producer before the offline test cohort.
Negative metadata tests copy the complete original pip archive and alter one
declared field, updating only that member's archive `RECORD` binding. All other
members must remain byte-identical. These deliberately malformed copies test
layout and duplicate metadata refusals; they are never runtime installation
inputs. The selected published originals remain unchanged.

The whole-runtime tests additionally require
`SC_NEUROCORE_STUDIO_ASSEMBLY_RUNTIME` (the owned standalone staging prefix),
`SC_NEUROCORE_STUDIO_ASSEMBLY_CATALOG` (its complete adjacent-archive catalogue) and
`SC_NEUROCORE_STUDIO_ASSEMBLY_COMMAND_SECONDS` (the admitted job's finite positive
command deadline). The locked control environment must be a separate complete
virtual environment and provide uv. These fixtures are loaded only by tests that
request them. A runtime fault test renames the original file before writing a
replacement and restores the original inode on exit, preserving shared cache
hard links. Never point this cohort at an installed user version.

The data-script tests also require
`SC_NEUROCORE_STUDIO_ASSEMBLY_SCRIPT_CATALOG`, binding these genuine archive
format controls to the same Python version and platform:

| Archive | SHA-256 |
| --- | --- |
| `dill-0.4.1-py3-none-any.whl` | `1e1ce33e978ae97fcfcff5638477032b801c46c7c65cf717f95fbc2248f79a9d` |
| `ninja-1.13.2-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl` | `65a24341b5ac09fcadcc37082660be40a94174e51a937fabf6e2cae26225fa2c` |

Dill supplies original generic Python data scripts and Ninja supplies an
original ELF data script. These are test inputs, separate from desktop runtime
dependencies. A function-scoped fixture installs both through the production
destination into owned staging, checks the complete augmented inventory and
dependency set, and exercises the real commands. Teardown normally uninstalls
both distributions and checks the original complete package set, unchanged
`RECORD` hashes and original wheel payloads. Missing inputs fail the test.

The command-custody tests use the repository's existing kernel-refusal support
to exercise an actual refused process-group signal. A separate process-handle
signal then terminates and collects that worker. A copied qualification tree
may select the original support file with
`SC_NEUROCORE_STUDIO_ASSEMBLY_REFUSAL_SUPPORT`; the normal repository layout
uses `tests/studio_seccomp_support.py`.

When coverage is active, the probe tests load the control interpreter's coverage
package explicitly inside the actual target interpreter. Both interpreters must
use the same Python ABI. The target's import paths stay unchanged, no coverage
distribution is installed there, and coverage data stays outside the runtime.
The traced probe output and installed-record hashes are compared with a direct
isolated invocation. Both the command entry point and the public `main()` call
read the actual complete distribution set. Kernel-refusal and runtime-fault
tests retain original output and restore the owned staging input on exit.

Installer file-drift controls run in separate controller processes. A Python
subprocess audit event marks the interval after the real RECORD probe has exited
and before the actual pip tag diagnostic starts. The controller changes one real
file there; every subprocess and producer function still executes normally.
The pre-install control changes an actual installed RECORD and confirms refusal
before uninstall. The post-install controls reuse origin metadata and an
absolute launcher produced by a normal offline hashlocked uv installation of
the original pip wheel. The complete producer then reinstalls its closure,
and the controller reintroduces those captured bytes after the final probe.
Each case requires the specific refusal, restores the temporary change, and
rechecks the complete original package set, RECORD hashes and wheel payloads.
The audit hook exists only in that controller process.
