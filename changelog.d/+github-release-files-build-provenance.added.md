<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The GitHub Release files' build provenance reaches SLSA Build Level 3: the build, its checks and the
attestation move from `release.yml` into the reusable `release-build.yml`, which `release.yml` calls with exactly
`contents: read`, `id-token: write` and `attestations: write`, so the provenance is signed with the reusable
workflow's identity, which the caller cannot change. The attest job lists the files with the same step, from
the same verified checksum manifest, as the release job that attaches them, and the release job starts only
after the whole build workflow has finished; it now holds only `contents: write`. `SECURITY.md` shows the
`--signer-workflow` check, which applies from the first release after 4.3.0.
