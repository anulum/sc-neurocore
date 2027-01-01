<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`SCRecurrentLayer(sampled=True)` draws the bitstreams of its inputs and its state in every step, so `length` sets the
noise of the reservoir. Without it the layer computes with the rates as before. A seed now also fixes these
bitstreams.
