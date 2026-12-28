<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Thirteen simulation benches now return a nonzero exit status when a comparison
fails or a required input cannot be read. The dense layer and SHD benches also
stop before writing results if a required weight or delay is missing. Each LIF
stimulus row must contain four decimal integers.
