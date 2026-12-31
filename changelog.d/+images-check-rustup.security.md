<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The container images and the two UpCloud benchmark scripts check the Rust installer before they run it. They had piped
the current script of sh.rustup.rs into a shell. They use `tools/install_container_rust.sh` now, as the wheel builds do: a
fixed rustup with a reviewed SHA-256, and the Rust version of `tools/toolchain_manifest.toml`. The build argument
`RUST_VERSION` of the two container files is gone.
