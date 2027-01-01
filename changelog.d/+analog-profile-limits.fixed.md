<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`AnalogBridge.emit_analog_config` refuses a probability or threshold outside [0, 1], which the converter saturated
without a word. With a profile it also refuses a neuron whose `tau_mem_ms`, `tau_syn_ms` or `fan_in` the chip does not
offer; these limits of `AnalogSubstrateProfile` had no effect.
