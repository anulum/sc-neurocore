<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

All 17 Rust packages maintained here declare the oldest compiler they support. The engine
workflow checks each locked dependency graph with that compiler. The native and standalone
packages, including the evolutionary substrate, use Rust 1.99.1. The engine and both packages
that exercise its parsers use Rust 1.100.1. The documentation symbol tool uses Rust 1.98.1.
The separate instrumentation runs still use the pinned nightly toolchain.

The workflow installs the system HDF5 library that the SHD reader links through pkg-config.
The documentation symbol tool forbids unsafe code. The spike statistics crate also forbids it
when built without the Python bindings.
