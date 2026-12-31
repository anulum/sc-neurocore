<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — Release rollback -->

# Release rollback

A `v*` tag publishes to five channels at once: PyPI (`sc-neurocore` and `sc-neurocore-engine`), crates.io
(`sc_neurocore_engine`), GHCR (`ghcr.io/anulum/sc-neurocore`) and the GitHub Release. None of them can be undone
in place. A faulty release is withdrawn and then fixed forward with a new patch version.

## Rules

- **Never delete or move a release tag.** Release tags are immutable by repository ruleset, and users and
  archives refer to them.
- **Never reuse a version number.** PyPI and crates.io refuse a re-upload of the same version anyway.
- **Record every step**, with its time and the reason, in the release record of the coordination log.

## Partial publication

`publish.yml` (PyPI and crates.io), `docker.yml` (GHCR) and `release.yml` (GitHub Release) start independently on
the tag, so one can fail after another has published. First decide whether a published artefact is faulty or a
channel is only missing.

- **A channel is missing and the published artefacts are good.** Re-run the failed jobs of that tag run. The uploads
  are idempotent: both PyPI steps skip files PyPI already holds (`skip-existing`), and the crate job skips a version
  that crates.io already lists with the checksum of the same source. Choose *Re-run failed jobs*, because it keeps the files that the run has built. A
  full re-run builds them again and stops when a new file differs from the one PyPI holds under its name
  (`tools/pypi_release_digests.py`). A missing GitHub Release can also be published from the tag by dispatching
  `release.yml` with `tag` set to the release tag and `publish` set to true.
- **The release's documentation is missing under `/releases/`.** Dispatch `docs.yml` with `release_tag` set to the tag.
- **GHCR after a partial push.** The Docker job signs the image after it has pushed every tag. If it stopped before
  that, re-run it: the image under the pushed tags has no signature, no provenance and no bill of materials. The
  re-run builds the image again, and the tags move to the new one. If the image is signed and a tag is missing,
  create the tag from it without a rebuild, with the `alias_from` and `alias_to` inputs of `docker.yml`. That job
  verifies the signature and scans the image again before it gives the tag.
- **A published artefact is faulty.** Withdraw it as below, even when other channels never published, and fix
  forward.

Record the partial state and how it was completed in the release record.

## Withdraw the faulty version

Do only the steps that apply to the fault.

1. **PyPI.** Yank both packages for the faulty version in the PyPI web interface (project, release, *Options →
   Yank*), with the reason. Yanked files stay downloadable by exact pin but are no longer chosen by resolvers.
2. **crates.io.** Run `cargo yank --version <version> sc_neurocore_engine`. Existing lockfiles keep working; new
   resolutions skip the version.
3. **GHCR.** If `latest` points at the faulty image, re-point it at the previous good release:
   `docker buildx imagetools create --prefer-index=false -t ghcr.io/anulum/sc-neurocore:latest
   ghcr.io/anulum/sc-neurocore:<previous>`. Without `--prefer-index=false` the tag gets a digest of its own, under
   which nobody finds the signature. The `alias_from` / `alias_to` inputs of the Docker workflow do the same from
   GitHub Actions. That job refuses an image without a signature of the workflow, so 4.3.0 and earlier need the
   command. It also stops at a vulnerability that has a repair; set `alias_accept_findings` when the earlier image is
   still the better one. Keep the faulty version tag; it is referenced by digest.
4. **GitHub Release.** Edit the release body to begin with a warning that names the fault and the replacement
   version. Mark it as a pre-release if it must stop being *Latest*. Do not delete it.

## Fix forward

1. Fix the fault on `main` and add a `## [<version>.<patch+1>]` CHANGELOG section that names the withdrawn
   version.
2. Bump every version surface to the patch version; `tests/test_tools/test_release_metadata_versions.py` lists
   them.
3. Run the release gate on the new commit, including the pre-tag dry runs of the tag-triggered workflows.
4. Tag the patch version and follow the normal release.
