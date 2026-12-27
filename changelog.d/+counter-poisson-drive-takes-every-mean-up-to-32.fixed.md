<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`CounterPoissonDrive` and the Go, Julia, Rust and Mojo kernels of the working-memory network sample every mean of up
to 32 events for one timestep. In Python, Go, Julia and Rust about one mean in two hundred, for example 12765 Hz for 1
ms, was refused with "inverse CDF exceeded its bounded event range" or a like text; the exported counter function of
the Mojo library refused almost every mean above 0.35. Rounding held the sum of the probabilities just below the end
of the table. The table now also ends where a larger count no longer changes that sum. The network at its own external
rate was not affected, and every mean that was accepted keeps its counts.
