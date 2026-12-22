<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`SCAwareLinear` and `SCAwareLIFNet` train with the noise of a bipolar bitstream, a standard deviation of
`sqrt((1 - w**2) / L)`; they drew half of it. The noise no longer enters the gradient, where weights near -1 and 1 made
it grow without bound, and a weight outside the range can return into it. A bitstream length below 1 is refused.
