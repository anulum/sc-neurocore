<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Every crate declares the oldest Rust it builds with in `rust-version`, and the engine workflow builds each
with exactly that toolchain (`tools/check_rust_msrv.py`): Rust 1.99.1 for the standalone and native crates
(the evolutionary-substrate crate, whose manifest bytes a benchmark record binds, joins when that benchmark
is measured again), 1.100.1 for the engine its toolchain file pins, 1.98.1 for the documentation-symbol tool.
The lint job installs the system HDF5 that the SHD reader crate links through pkg-config, so that crate is
built as well. The crates whose own code needs no unsafe code forbid it: the documentation-symbol tool, and
the spike statistics crate in every build without its PyO3 bindings.
