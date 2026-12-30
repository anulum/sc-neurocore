<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A two-waveguide bank could fail the 20 dB isolation test because the calculation
included a second neighbour that was absent. A small difference between core and
cladding indices could also make the Rust engine report a pass where Python
reported a failure. Repeat these analyses with the corrected model. It uses
Python for geometric crosstalk when an older engine is installed. Rebuild or
update the engine to restore acceleration.

The Rust functions `analyze_crosstalk_bank` and `analyze_crosstalk_pairs`
now panic on invalid inputs, including a core index at or below the
cladding index. To handle errors, use `WaveguideMaterial::new` and its
`analyse_bank` or `analyse_pairs` method. Each returns a `Result`.
