<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
The network that `sc-neurocore formal verify-network` generates had no floor under its leak. Without input the potential
fell until it wrapped around, and the outputs spiked with no input at all: after 1025 silent samples at the default
state width of 16 bits, after 17 at 10 bits. With a narrow state and many inputs the sum of one sample could overflow as
well. The potential now rests at zero, and the sum is computed wide enough for all inputs.
