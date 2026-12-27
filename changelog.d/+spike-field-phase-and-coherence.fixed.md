<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

In the source checkout `phase_locking_value` and `spike_phase_histogram` read the phase of the analytic signal. The
phase could only be 0 or pi before, so spikes that were locked to any other phase were placed wrongly.
`spike_field_coherence` and `spike_train_coherence` average the spectra over half-overlapping segments and take the
length in the new argument `segment`; from a single segment the coherence was 1 at every frequency for any two signals.
`noise_correlation` subtracts the mean over the trials of each neuron and takes one array of trials by steps per neuron.
It used to subtract the mean over the neurons, which gives -1 for any two; one train per neuron is refused now.
`signal_correlation` averages over the trials when it gets them.
