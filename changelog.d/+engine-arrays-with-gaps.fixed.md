<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Eleven functions of the Rust engine, among them `py_firing_rate`, `py_power_spectrum` and `py_tuning_curve`, raise
`ValueError` for an array with gaps such as `train[::2]`, where they ended in a panic. So does `py_bin_spike_train`
for bins without steps. The stimulus functions of the engine follow those of `sc_neurocore.analysis`, and a step
length that is negative or not finite is refused.
