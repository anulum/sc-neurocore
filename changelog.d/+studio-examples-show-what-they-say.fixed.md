<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio's curated examples run and show what their texts say. "Subthreshold Resonance" named a model that does not exist, and "Neuromorphic Hardware" named one without a time step, so neither could run. The first is now a generalised integrate-and-fire model in equations whose membrane rings at about 16 Hz after a current step; the second runs the SpiNNaker neuron with its one-millisecond step. "Chaotic Spiking" gave no spike: it now uses `b = 0.18`, for which the Chialvo map is chaotic. The text of the threshold example no longer promises oscillations that the example does not have. A test runs all ten examples through the service and compares the results with the texts.
