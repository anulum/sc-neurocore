<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`Population(..., substeps=K)` lets a model take `K` steps in one step of the network. The models have steps of
different lengths, from 0.02 ms to 1 ms, and a network that joined two of them ran one in slow motion. The Rust
backend, the export to Verilog and `Network.to_torch` take one step and refuse such a population by name.
