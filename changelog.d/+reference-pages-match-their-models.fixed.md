<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The reference pages of `MartinottiNeuron` and `SSTNeuron` give the sodium deactivation rate that the code uses, with
the offset of 40 mV; they printed 17 mV, a value that the code no longer uses. Both pages also claimed rebound spikes
that the default parameters do not produce, and the first one named the wrong journal. The descriptors of
`CerebellarBasketNeuron`, `ChandelierNeuron`, `MartinottiNeuron` and `PVFastSpikingNeuron` name the pages that exist.
The page of `AlphaMotorNeuron` described an older form of the model: it lacked the inactivation of the persistent
inward current and the buffered calcium, and printed 0.5 and 0.15 for `g_pic` and `g_l` instead of 0.15 and 0.3. A test
compares every default that a page prints with the model.
