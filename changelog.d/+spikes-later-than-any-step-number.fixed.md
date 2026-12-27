<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`load_shd` and `EventBinning` drop a spike whose step is above the largest 64-bit integer, like every other spike after
the window. Such a spike ended the call with an `IndexError`. `load_shd` refuses a time that has no finite step with
`ValueError`.
