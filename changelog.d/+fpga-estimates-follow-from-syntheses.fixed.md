<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
The FPGA estimates of `sc_neurocore.energy` follow from syntheses. `estimate` counted one look-up table
for a weight, 120 for a neuron and no multipliers, which made it many times too low, so that networks
"fitted" on devices too small for them. Look-up tables, flip-flops and multipliers of dense layers and
folded networks are now fitted to measured designs for iCE40, ECP5 and 7-series devices, and multipliers
count for `fits_on_target`. Both summaries name the fastest clock that a routed design reached beside the
clock of the estimate. A metrics object of your own for `estimate_folded_area` needs three more attributes:
`state_vars_per_neuron`, `fan_in_columns` and `weight_rom_bits`.
