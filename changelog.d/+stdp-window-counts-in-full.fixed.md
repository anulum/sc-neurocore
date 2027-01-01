<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

An input spike strengthens a `StochasticSTDPSynapse` during all `window_size` steps after it. The last step of the
window did not count, and with `window_size=1` the weight never grew. Learning runs give slightly other weights.
