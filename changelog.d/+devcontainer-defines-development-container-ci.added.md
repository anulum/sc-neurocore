<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`.devcontainer/` defines a development container with the CI toolchain: the deploy image's digest-pinned
Python base, Rust with rustfmt and Clippy, Node and Go in the versions of `tools/toolchain_manifest.toml`,
each download checked against a pinned SHA-256, and the dev extras installed as CI installs them.
`devcontainer.yml` builds the image and `tools/check_devcontainer_versions.py` holds the versions inside it
to that manifest.
