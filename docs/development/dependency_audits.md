# Committed dependency audits

`Dependency Lock Audit` runs on every push and on every pull request to `main`.
Its `dependency-lock-audit` aggregate succeeds only when all six ecosystem
jobs succeed. Branch protection must require this aggregate after its first
hosted run has reported; a workflow file alone does not establish that setting.

The inventory comes from checked `git ls-files` output. Each job records every
lock digest before and after execution. New locks in a supported format enter
the audit automatically; an unsupported additional `.lock` format fails the
inventory. Project dependencies are neither installed nor rewritten by audits.

| Ecosystem | Committed input | Advisory path |
|---|---|---|
| Python | Every hashlocked `requirements/*.txt` profile | Strict pip-audit queries for every pinned version and marker branch |
| Rust | Every `Cargo.lock` | `cargo audit --file … --format json --deny warnings --url https://github.com/RustSec/advisory-db` |
| npm | Every `package-lock.json` | Exact registry identity validation, then `npm audit --package-lock-only --include=dev --include=optional --include=peer --registry=https://registry.npmjs.org --json` |
| Go | Every `go.mod` and associated `go.sum` | OSV queries for standard library, module pins and checksum-only versions |
| Julia | Every format-2.0 or format-2.1 `Manifest.toml` | OSV queries for every exact package version, including build suffixes |
| Pixi / Conda | Every `pixi.lock` | Locked installation, Syft package inventory bound to every artefact, then Grype CPE/NVD matching |

Run an ecosystem without running a test suite:

```bash
python -m tools.security_scan.locked_dependency_audit \
  --ecosystem julia --output-dir /path/to/new-audit-packet
```

Findings of every severity, ignored or unchecked packages, malformed responses,
database errors, tool failures, timeouts and changed input bytes block the job.
The direct OSV adapter retains each request and response page, including HTTP
error bodies. Per-page receipts bind the request and response digests and HTTP
status. Connection failures retain their exception types, without exception
text or headers. Responses remain bounded to 16 MiB plus one detection byte;
each request has a 30-second timeout. Go call analysis does not filter advisory
results. Julia package versions are not converted to Python or generic upstream
versions.

Julia 1.13 writes format 2.1 manifests with registry metadata. Both supported
formats retain every dependency entry; path, Git and unversioned dependencies
remain refused. The native manifest regression resolves the project of the
maintained network lane with the installed Julia 1.13 runtime and compares every generated
package/version identity with the audit queries.

The Julia network lane depends on the `FFTW_jll` binary and calls it directly.
Depending on `FFTW.jl` instead adds the package manager and the downloader to
the lock through the optional MKL provider, together with the curl, Git, SSH
and TLS libraries of the Julia distribution. The lane test refuses those
entries. The Julia distribution itself still ships these libraries; a manifest
records the packages a project loads, not the runtime that loads them.

npm silently omits unversioned packages from advisory submission. Before running
it, the adapter validates every installation entry in a version-2 or version-3
lock, retaining its path, registry name and exact semantic version. Linked,
unversioned, nonregistry and empty dependency inventories fail. These require a
reviewed advisory adapter before they can enter a passing audit. The response
must cover the complete validated package count, with integer counters for all
severities. A zero exit status or a clean-looking total alone is insufficient.

The Studio lock selects `source-map-js` 1.3.0. Release 1.2.2 repaired
[GHSA-68fv-2mgg-jv7q](https://github.com/advisories/GHSA-68fv-2mgg-jv7q), and the
lock has not gone below it since. The npm audit of this lock includes
development, optional and peer dependencies; a passing npm result does not
qualify the other ecosystem jobs or the whole security packet.

## npm advisories on development-only packages without a released fix

`tools/security_scan/npm_advisory_exceptions.toml` names npm advisories that the
audit accepts for at most two weeks per review. The audit reads every finding.
An advisory is accepted only when all of the following hold:

- a record names its lock, package, installed version, GitHub advisory
  identifier and vulnerable range (`<=X.Y.Z` or `<X.Y.Z`);
- npm reports that advisory for that package with exactly that range;
- every installation of the package in the lock is the recorded version and is
  marked as a development dependency, so no production bundle contains it;
- the npm registry lists no final release outside the range.

Any other advisory still blocks the audit. A record that matches no finding
also blocks it, so a stale record cannot stay. A lock without a record never
passes on findings. Every finding must rest on an advisory object, directly or
through the findings it names, and the report's total must equal its number of
findings. A report carrying an npm error is refused, and the exception table
must be unchanged from the start to the end of the decision. With findings, the
audit passes only on npm's findings status 1. It keeps its decision, with each
installation and the registry's released fixes, in the lock's packet as
`npm-advisory-exceptions.json`.

The OSV lane of the security packet (`run_osv_scanners.py`) applies the same
records to the same lock. An OSV finding passes only on the scanner's findings
status 1, when a record names its lock, its npm package and version, and its
identifier, and when the single affected SEMVER range OSV states (from 0 to a
last affected or a fixed release) is the record's range. The same installation
and registry proof must hold, and every other finding blocks. So does any result,
package or vulnerability entry the decision cannot read, including a vulnerability
without a non-empty string identifier: a report with findings never passes with an
entry nobody examined. The summary keeps the decision, or the reason it could not
be made, under `npm_advisory_exceptions`.

The current record is
[GHSA-fc5q-39xc-vjpf](https://github.com/advisories/GHSA-fc5q-39xc-vjpf)
(CVE-2026-112366, high): `picomatch` can take super-linear time on a glob with a
single-branch repeated extglob. Every release is affected (`<=4.0.7`) and no fix
is released. In the Studio lock, `picomatch` 4.0.7 is installed once, as a
development dependency of the build and test tools (vite, vitest, tinyglobby,
fdir and the typescript-eslint packages). The audit checks those two facts. It
does not check what a bundle contains: on 2026-11-17 the Studio source imported
none of these packages, its runtime dependencies were `@monaco-editor/react`,
`@xyflow/react`, `react`, `react-dom` and `zustand`, and the globs `picomatch`
parses came from the repository's own configuration. The record lapses on its
review date, when npm audit stops reporting the advisory, or as soon as the
registry lists a release outside the range. The lock then moves to that release.

The installed native-wheel profile is generated from `requirements/wheels-test.in`
with the development lock as its constraint. Its universal resolution retains
the platform-specific pytest dependencies. Regenerate it with:

```bash
uv pip compile --universal --python-version 3.14 --generate-hashes \
  --constraint requirements/ci-dev.txt \
  --output-file requirements/wheels-test.txt requirements/wheels-test.in
```

This profile includes the framework and shared-fixture dependency used by the
installed batch-encoding contracts. It remains part of the blocking Python
lock audit, including every marker branch.

Two compatibility tests use released Rust engines on Linux x86-64.

- With `sc-neurocore-engine` 4.3.0, Rust can read a new full waveform
  packet. Its writer lacks channel feedback. Automatic selection must
  retain the signal kernels and use the Python writer. An explicit request
  for the Rust writer must fail.
- With 3.16.0 the Amari field has fixed parameters. Automatic selection
  must choose another backend. An explicit request for this Rust field
  must fail.

Keep the two versions pinned to these behaviours. Regenerate the locks
from the repository root with

```bash
for profile in waveform-reader amari-field; do
  uv pip compile --python-version 3.14 --only-binary :all: --no-deps --generate-hashes \
    --output-file "requirements/ci-$profile.txt" "requirements/ci-$profile.in"
done
```

On CPython 3.14, run `bash .github/scripts/test-previous-engines.sh`
after the coverage shard has produced `.coverage`. Set `RUNNER_TEMP` or
`TMPDIR` to a scratch directory. The shard supplies NumPy. The script
installs each engine in a separate directory and tests the Amari field in
a child interpreter. Both tests must run and confirm which engine they
loaded before their measurements join the shard.

The Linux wheel test runs Phase Orchestrator in a separate CPython 3.13
environment. Regenerate its reader lock from the repository root with the
same development constraints as the installed wheel profile.

```bash
uv pip compile --universal --python-version 3.13 --generate-hashes \
  --constraint requirements/ci-dev.txt \
  --output-file requirements/ci-phase-reader.txt requirements/ci-phase-reader.in
```

Install this lock with the reader interpreter and use only hashed wheels.
The dependency audit includes this profile. When changing the Phase pin,
repeat the three-window save and both replays described in the
[codec guide](../guides/spike_codec_cli.md). Keep the separate reader
version in the toolchain manifest in sync with the wheel test.

Rust report validation requires explicit unfiltered settings, all supported
informational warning categories, consistent typed finding counters and zero
warnings. Missing settings cannot stand in for an unsuppressed audit.
Effective project or Cargo-home audit configuration is digest-bound before and
after scanning. Disabled database fetch, stale acceptance and database origin
or cache overrides fail before the scanner runs. A custom advisory database
requires a separately reviewed custody adapter.

The reviewed Python CPU profile preserves `torch`'s `+cpu` lock identity,
download origin and hashes while querying the upstream public version. Its
report explicitly records both identities. Other local version suffixes are
refused. This checks upstream package advisories; it does not attest that a
particular CPU wheel has no build-specific vulnerability.

## PyPI advisories without a released fix

`tools/security_scan/python_advisory_exceptions.toml` names pip-audit advisories
that the Python lock audit and the security packet accept for at most two weeks
per review. An advisory is accepted only when all of the following hold:

- a record names its lock, package, locked version and advisory identifier
  (`PYSEC`, `GHSA` or `CVE`), with a reason and a review date no more than two
  weeks ahead;
- the record's reason covers its lock and every other lock that pins the package.
  `ci_only_fix_unreleased` covers the CI-only `requirements/ci-*.txt` locks;
  `development_fix_unreleased` covers these and `requirements/workstation.txt`.
  No reason covers an installation, release or build profile;
- pip-audit reports that advisory, by identifier or alias, for that package and
  version, with no fixed version.

Every other finding still blocks the audit. A record that matches no finding, a
record whose advisory now lists a fixed version and a record whose package also
appears in a lock its reason does not cover block it too, so a stale or widened
record cannot stay.
An invalid table blocks the audit. The report lists each accepted finding with its
review date. Each record lapses at its review date and must be renewed or removed.

## Conda inventory and vulnerability matching

The Pixi lane installs each committed environment with `pixi install --locked`: the Mojo
toolchain in `src/sc_neurocore/accel/mojo` and Meep in `tools/meep`, which only tests use.
Syft 1.58.0 catalogues the installed `conda-meta/*.json` records. Each URL, SHA-256,
name, version and build must match the lock, with no omitted or additional package.
Metadata and lock bytes are checked again after scanning. The current adapter
requires one default `linux-64` environment and Conda artefact records; additional
platforms, environments or PyPI records fail until they have a maintained adapter.

Grype 0.124.0 reads that exact Syft SBOM and uses the public Anchore vulnerability
database. The Linux scanner archives are SHA-256 pinned in
`tools/install_conda_audit_scanners.sh`, which retries every failed download up to
five times, 5 seconds apart, because GitHub's release storage sometimes answers a
hosted runner with a transient 403. The pinned digest decides whether an archive
is accepted. The database must have a valid hash,
be no older than five days and successfully check for updates. Findings of every
severity remain blocking. Filters, ignored matches, VEX suppression and missing
report settings fail validation. Native commands retain stdout, stderr, exit
status and process-reaping receipts. Database caches remain outside the uploaded
packet; set `GRYPE_DB_CACHE_DIR` to a reusable owned cache directory.

Basilisk was replaced because its audit API began requiring authentication and
our account could not obtain a CI token without a separately granted service
role. Syft and Grype do not need that account or token. This changes the matching
basis: Conda packages use generated CPE identities and NVD data. Such matching
can miss vulnerabilities or misattribute package names and version ranges.
Complete installed-package inventory does not establish complete advisory
coverage. See [Anchore's ecosystem documentation](https://oss.anchore.com/docs/guides/vulnerability/ecosystems/).

## Exact vendor-source exceptions

Each record in `tools/security_scan/advisory_exceptions.toml` names one advisory,
locked package version, artifact digest, vendor source path, source digest and
review-by date.
An exception applies only if its lock exists in the committed inventory, its
exact package and advisory match, and every audit re-establishes its proof.
Unused, expired or unavailable proofs block the audit; no finding is hidden from
the raw Grype output or the accepted/blocked decision.

Each reason admits only the advisories named in
`tools/security_scan/advisory_exceptions.py` and
`tools/security_scan/conda_package_proofs.py`, and each advisory is bound to its
own immutable source file. An unnamed advisory, another reason or another
source file is refused:

- `fixed_code_present`: the installed file equals the fixed vendor source, so the
  installed version already contains the fix that Grype's comparison misses.
  Grype must list the record's fix boundary alone.
- `vendor_fix_unreleased`: the vendor has fixed the advisory but published no
  installable release. The installed version must be older than the fix
  boundary, and the installed file must equal the immutable source of the
  installed release. The record's fix boundary is the first fix Grype lists
  above the installed version: when Grype lists backports to several release
  lines, the record names the installed line's backport, never a later
  release. Every audit also reads the conda-forge package index, and
  any final release newer than the installed version blocks the audit, so the
  lock moves as soon as the vendor publishes. A lock that another package
  holds to one release line waits for the next release of that line. The
  review date may be at most 14 days ahead.
- `backported_fix_present`: the installed release carries the fix as a
  backport, but the advisory database lists only the fix of a later release
  line, so Grype still reports the installed version. The installed version
  must be older than that listed fix, the record's fix boundary is the first
  fix Grype lists above the installed version, and the installed file must
  equal the file of the one release commit the tool names for the advisory,
  which contains the fix. The file of an earlier release is refused. No
  channel index is read. The review date may be at most 14 days ahead.
- `recipe_patch_present`: the recipe that built the locked conda-forge package
  applies the fix as a patch. The package keeps its recipe and names the commit
  of the recipe repository. The patch in the package must equal the file of
  that commit, and the recipe in the package must apply it. The record names
  the first fix Grype lists, or that it lists none; when that changes, the
  record ends. The review date may be at most 14 days ahead.
- `affected_program_absent`: the fault needs a program of the vendor that the
  locked package does not hold. The record names the immutable source of that
  program, and no installed file may carry its name. The review date may be at
  most 14 days ahead.

One audit reads the channel index once for all of its unreleased-fix records.
A vendor-source read may wait up to 30 seconds between bytes. The channel index,
which the service builds for each request, may wait up to 180 seconds: uncached,
it once took 74 seconds to its first byte.
Vendor-source and channel reads are made up to three times, 2 and 8 seconds
apart, after a timeout, a dropped connection, a body shorter than its declared
length or HTTP status 408, 425, 429, 500, 502, 503 or 504, or one of the
statuses 520 to 524 that Cloudflare, in front of api.anaconda.org, sends when
the origin behind it fails or does not answer in time. Any other status
fails at once, and the last failure stops the audit; a partial body is never
compared or parsed.

The current table holds 29 records.

### Accepted in `src/sc_neurocore/accel/mojo/pixi.lock`

This lock has eight records, all for conda-forge Python 3.15.3.

Two records have the reason `vendor_fix_unreleased`:

- CVE-2026-19552 (Negligible, CVSS 4.0 base score 0): `ssl.get_server_certificate()`
  did not check the host name when `ca_certs` was given (gh-161503). CPython
  fixed it on its main branch only; `Lib/ssl.py` is the same file in the 3.15.2
  and 3.15.3 releases. The installed `ssl.py` equals the CPython 3.15.3 release
  file, conda-forge lists nothing newer than 3.15.3, and the Mojo environment
  fetches no server certificate.
- CVE-2026-147483 (Medium): `http.client` accepted conflicting `Content-Length`
  headers. The 3.15 branch carries the repair, but no release does yet. The Mojo
  build and its kernels make no HTTP request.

Six records have the reason `backported_fix_present`. CPython 3.15.3 carries
each fix as a backport, but the advisory database still lists only 3.16.0 as
fixed, so Grype reports 3.15.3. Each record binds the installed file to the
file of the CPython 3.15.3 release commit
`3c3c05ec04b647b404a16fc93ec6ab8bd2e1e2d3`, which contains the fix; the file of
an earlier release cannot satisfy it. No channel check is made: a release that
carries the fix needs no proof that none is newer.

- CVE-2026-103995 (Low): `http.client` accepted signed, underscored, padded and
  `0x`-prefixed Content-Length and chunk-size values (gh-150751). Proof:
  `http/client.py`. The Mojo kernels and runner make no HTTP requests.
- CVE-2026-116566 (Medium): `socket.getaddrinfo()` accepted null bytes in its
  host and port arguments (gh-160898). The fix is in `Modules/socketmodule.c`;
  the installed `socket.py`, its Python front end, with the locked package
  digest proves the unmodified 3.15.3 release. The Mojo environment takes no
  host or port from untrusted input.
- CVE-2026-115559 (Medium): `IMAP4.starttls()` kept plaintext bytes read ahead
  of the handshake (gh-160369). Proof: `imaplib.py`. The Mojo environment opens
  no IMAP connection.
- CVE-2026-115791 (Medium): the `gzip`, `tarfile` and `zipfile` command lines
  left the working directory on `sys.path` (gh-161705). Proof: `gzip.py`, one of
  the three changed files. Nothing in the Mojo environment runs these command
  lines on an archive.
- CVE-2026-16052 (Low): `http.cookies.Morsel` accepted separator semicolons in
  attribute values (gh-161707). Proof: `http/cookies.py`. The Mojo environment
  sets or parses no HTTP cookie.
- CVE-2026-107784 (Medium): on Windows, the `tarfile` extraction filters did not
  refuse names with a drive but no root (gh-161323). Proof: `tarfile.py`. The
  flaw is Windows-only, the Mojo lock resolves linux-64 packages only, and the
  environment extracts no tar archive.

Every record lapses on its review date, at most fourteen days ahead. A record
also lapses when Grype stops reporting its finding: once the advisory database
lists 3.15.3 as fixed, the record is unused, the audit blocks, and the record
is removed. The unreleased-fix record lapses as well as soon as conda-forge
lists a newer final release.

On 2026-12-14 the Mojo lock moved from Python 3.15.2 to 3.15.3, after
conda-forge published 3.15.3 and thereby voided all eight records then held
for 3.15.2. Grype no longer reports CVE-2026-124249 (gh-161569,
`http.cookiejar`) for 3.15.3, so its record was removed; the six above changed
their reason from unreleased to backported. The advisory set for 3.15.3 was
established by a run of the hosted audit pipeline with its pinned scanners
(Grype 0.121.2, database built 2026-12-14T06:33:18Z) during the review of the
change. Python 3.15.3 needs SQLite 3.55.0, so the ICU-enabled SQLite pin moved
from build `hf739112_1` of 3.54.1 to build `hf739112_0` of 3.55.0. The table as
last reviewed for 3.15.2 is kept as
`tests/fixtures/advisory_exceptions_python_3_15_2_reviewed.toml`; the
unreleased-fix rules stay tested on it, on the recorded hosted Grype matches
and on the immutable CPython 3.15.2 release files.

When a lock is refused, the audit writes one JSON line to standard error that
names the lock, each blocked finding (advisory, package, version and the fix
versions Grype lists) and the advisory of each record nothing matched. The
complete decision stays in `summary.json` of the audit's evidence.

The previous fixed-code record addressed Grype's generic comparison
of Python 3.15.0 against its prerelease fix boundary 3.15.0a6 for CVE-2025-15367:
Python version ordering places the final release after that boundary, and the
installed `poplib.py` had to be byte-identical to its SHA-256-bound file from the
immutable CPython 3.15.0 release commit, which contains the
[vendor fix](https://github.com/python/cpython/pull/143924). On 2026-10-29 the
Mojo lock moved to Python 3.15.2, which also fixes CVE-2026-114583
(`tarfile.tar_filter` link bypass, blocked in 3.15.0). Grype does not report
CVE-2025-15367 for 3.15.2, so the record became unused and was removed. Its
acceptance and refusal rules stay tested on the recorded hosted Grype match
(`tests/fixtures/grype_conda_python_3_15_0_cve_2025_15367.json`) and the
immutable vendor source.

The additional security-packet OSV runner also treats every nonzero scanner
exit as failure. A partially written report cannot turn a service error green.
Audit evidence does not itself establish a release, hosted CI success or
eligibility to delete failed Actions history.

### Accepted in `tools/meep/pixi.lock`

This lock has 21 records. The environment runs the tests of the photonic adapter with the
real Meep; no part of it is shipped. Its Python stays on 3.14, because conda-forge has no
Meep for Python 3.15. An unreleased-fix record therefore waits for the next release of the
3.14 line alone.

Eleven records have the reason `recipe_patch_present`. conda-forge applies each fix to the
locked build as a patch of the recipe, and Grype compares the version number only. The tests
open no SSH connection.

- CVE-2025-15661 (Medium): libssh2 read out of bounds in `sftp_symlink()` on a malformed packet.
- CVE-2026-7598 (Critical): libssh2 did not bound the length of the user name.
- CVE-2026-55199 (High): libssh2 did not check a string of the `EXT_INFO` packet.
- CVE-2026-55200 (High): libssh2 lacked bounds on the length of a packet.
- CVE-2026-58050 (High): a multiplication in the public-key code of libssh2 overflowed on
  32-bit hosts.
- CVE-2026-58051 (High): the public-key code of libssh2 could free an arbitrary address.
- CVE-2026-66032 (High): libssh2 kept a dangling pointer in its SFTP code.
- CVE-2026-66033 (High): libssh2 read and wrote out of bounds with AES-GCM.
- CVE-2026-66034 (High): the public-key code of libssh2 read out of bounds.
- CVE-2026-66035 (High): libssh2 overflowed the heap when it decrypted an encrypt-then-MAC packet.
- CVE-2026-85091 (High): zlib before 1.4; the locked 1.3.2 carries the patch.

One record has the reason `affected_program_absent`:

- CVE-2023-37769 (Medium): a floating-point division by zero ends pixman's own program
  `stress-test`. The program asks the processor to trap such divisions; without the trap they
  end no program. The locked package holds the library, its headers and no program. pixman has
  released no fix.

Six records have the reason `backported_fix_present`. CPython 3.14.11 carries each fix, and
the installed file must equal the one of its release commit
`28de0e370c679378fe11ef1de8aecc6df1329e99`. They are the findings of the Mojo lock with the
same reason:

- CVE-2026-103995 (Low), proof `http/client.py`.
- CVE-2026-116566 (Medium), proof `socket.py`.
- CVE-2026-115559 (Medium), proof `imaplib.py`.
- CVE-2026-115791 (Medium), proof `gzip.py`.
- CVE-2026-16052 (Low), proof `http/cookies.py`.
- CVE-2026-107784 (Medium), proof `tarfile.py`.

Three records have the reason `vendor_fix_unreleased`. Python 3.14.11 has these faults, and the
tests of the adapter use none of the three modules:

- CVE-2026-19552 (Negligible): `ssl.get_server_certificate()` did not check the host name. The
  3.14 branch carries the fix, no release does.
- CVE-2026-147483 (Medium): `http.client` accepted conflicting `Content-Length` headers. The
  3.14 branch carries the fix, no release does.
- CVE-2025-15367 (Medium): `poplib` accepted control characters in commands. CPython fixed it
  in 3.15 and not on the 3.14 branch.
