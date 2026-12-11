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
| Pixi / Conda | Every `pixi.lock` | Locked installation, Syft package inventory bound to every artifact, then Grype CPE/NVD matching |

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

The Studio lock selects `source-map-js` 1.2.2 for
[GHSA-68fv-2mgg-jv7q](https://github.com/advisories/GHSA-68fv-2mgg-jv7q).
The update retains the remaining dependency graph. Its npm audit still includes
development, optional and peer dependencies; a passing npm result does not
qualify the other ecosystem jobs or the whole security packet.

### npm advisories on development-only packages without a released fix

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
the Python 3.11 NumPy branch and the platform-specific pytest dependencies. Regenerate it with:

```bash
uv pip compile --universal --python-version 3.11 --generate-hashes \
  --constraint requirements/ci-dev.txt \
  --output-file requirements/wheels-test.txt requirements/wheels-test.in
```

This profile includes the framework and shared-fixture dependency used by the
installed batch-encoding contracts. It remains part of the blocking Python
lock audit, including every marker branch.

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

### PyPI advisories on CI-only locks without a released fix

`tools/security_scan/python_advisory_exceptions.toml` names pip-audit advisories
that the Python lock audit and the security packet accept for at most two weeks
per review. An advisory is accepted only when all of the following hold:

- a record names its lock, package, locked version and advisory identifier
  (`PYSEC`, `GHSA` or `CVE`), with the reason `ci_only_fix_unreleased` and a
  review date no more than two weeks ahead;
- the record's lock is a CI-only `requirements/ci-*.txt` lock, and every lock
  that pins the package is one too, so no installation, release, build or
  workstation profile carries it;
- pip-audit reports that advisory, by identifier or alias, for that package and
  version, with no fixed version.

Every other finding still blocks the audit. A record that matches no finding, a
record whose advisory now lists a fixed version and a record whose package also
appears in a non-CI lock block it too, so a stale or widened record cannot stay.
An invalid table blocks the audit. The report lists each accepted finding with its
review date. Each record lapses at its review date and must be renewed or removed.

### Conda inventory and vulnerability matching

The Pixi lane installs its committed Mojo environment with `pixi install --locked`.
Syft 1.57.0 catalogs its installed `conda-meta/*.json` records. Each URL, SHA-256,
name, version and build must match the lock, with no omitted or additional package.
Metadata and lock bytes are checked again after scanning. The current adapter
requires one default `linux-64` environment and Conda artifact records; additional
platforms, environments or PyPI records fail until they have a maintained adapter.

Grype 0.121.2 reads that exact Syft SBOM and uses the public Anchore vulnerability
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

### Exact vendor-source exceptions

Each record in `tools/security_scan/advisory_exceptions.toml` names one advisory,
locked package version, artifact digest, vendor source path, source digest and
review-by date.
An exception applies only if its lock exists in the committed inventory, its
exact package and advisory match, and every audit re-establishes its proof.
Unused, expired or unavailable proofs block the audit; no finding is hidden from
the raw Grype output or the accepted/blocked decision.

Each reason admits only the advisories named in
`tools/security_scan/advisory_exceptions.py`, and each advisory is bound to its
own immutable CPython file. An unnamed advisory, another reason or another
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
  lock moves as soon as the vendor publishes. The review date may be at most
  14 days ahead.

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

The current records cover eight advisories for conda-forge Python 3.15.2 in the
Mojo lock. CPython fixed each on its main branch, which will become 3.16; some
fixes are merged into the 3.15 branch as well. CPython 3.15.3 carries the fix
of CVE-2026-124249, so that record's boundary is 3.15.3; no 3.15 release carries
the others, and conda-forge lists nothing newer than 3.15.2. A proof file may be at
most 128 KiB; the largest, `tarfile.py`, is 122,539 bytes.

- CVE-2026-103995 (Low, CVSS 4.0 base score 2.0): `http.client` accepted signed,
  underscored, padded and `0x`-prefixed Content-Length and chunk-size values
  (gh-150751). The installed `http/client.py` equals the CPython 3.15.2 release
  file, and the Mojo kernels and runner make no HTTP requests.
- CVE-2026-116566 (Medium, CVSS 4.0 base score 5.3): `socket.getaddrinfo()`
  accepted null bytes in its host and port arguments, which could silently
  truncate them (gh-160898). The fix changes the C module
  `Modules/socketmodule.c`. The installed `socket.py`, the module's Python front
  end, equals the CPython 3.15.2 release file; together with the locked package
  digest, this proves the unmodified release. The Mojo environment takes no host
  or port from untrusted input.
- CVE-2026-124249 (Medium, CVSS 4.0 base score 6.3): an expired `Set-Cookie`
  header could make `http.cookiejar` delete a stored cookie of another domain
  without consulting the cookie policy (gh-161569). The installed
  `http/cookiejar.py` equals the CPython 3.15.2 release file, and the Mojo
  environment keeps no cookie jar and makes no HTTP requests.
- CVE-2026-115559 (Medium, CVSS 4.0 base score 6.3): `IMAP4.starttls()` kept
  plaintext bytes read ahead of the handshake and returned them as responses
  on the protected channel (gh-160369). The installed `imaplib.py` equals the
  CPython 3.15.2 release file, and the Mojo environment opens no IMAP
  connection.
- CVE-2026-115791 (Medium, CVSS 4.0 base score 5.3): the `gzip`, `tarfile` and
  `zipfile` command lines left the working directory on `sys.path`, so an
  extracted file could shadow a standard module (gh-161705). The fix changes
  all three command lines; the installed `gzip.py`, one of its files, equals
  the CPython 3.15.2 release file. Nothing in the Mojo environment runs these
  command lines on an archive.
- CVE-2026-19552 (Negligible, CVSS 4.0 base score 0): `ssl.get_server_certificate()`
  did not check the host name when `ca_certs` was given (gh-161503). The
  installed `ssl.py` equals the CPython 3.15.2 release file, and the Mojo
  environment fetches no server certificate.
- CVE-2026-16052 (Low, CVSS 4.0 base score 2.3): `http.cookies.Morsel` accepted
  separator semicolons in attribute values and wrote them verbatim, so a
  caller-controlled value could relax a cookie's `Domain` or `SameSite`
  restriction (gh-161707). The 3.15 backport is still open. The installed
  `http/cookies.py` equals the CPython 3.15.2 release file, and the Mojo
  environment sets or parses no HTTP cookie.
- CVE-2026-107784 (Medium, CVSS 4.0 base score 6.3): on Windows, the `tarfile`
  `tar` and `data` extraction filters did not refuse member names or link
  targets with a drive but no root, such as `C:foo` (gh-161323). The 3.15
  backport is merged, but no 3.15 release carries it. The flaw is Windows-only,
  the Mojo lock resolves linux-64 packages only, the installed `tarfile.py`
  equals the CPython 3.15.2 release file, and the Mojo environment extracts no
  tar archive.

Each record lapses on its review date, when Grype stops reporting the finding,
or as soon as conda-forge lists a newer final release.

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
