<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Spike statistics name an input they have no answer to. `phase_locking_value` could give 1, a perfect lock, for a
constant signal (0.7 did), and `surrogate_bin_shuffling` returned the train itself for a negative bin.
`earth_movers_distance` gave a distance between a train and a silent one; it is NaN now. A time step of zero in a
coherence, a shape of zero in `gamma_process` and a negative shift ended in errors of Python or NumPy, histograms
without bins were empty or NaN, and a gamma process with an infinite rate never ended. All of them now raise a
`ValueError` with the reason, as does a mean over a recording without an end. `pairwise_granger_causality` answers for
trains with large values that repeat each other.
