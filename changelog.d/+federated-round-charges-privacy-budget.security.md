<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A federated round charges its privacy budget for every bit a client sends. It charged one stream, however many
gradients the client sent, and always took the noise of the first client. The parameter `bitstream_length` of
`PrivacyAccountant.consume_round` therefore takes the length of all streams of one client together.
