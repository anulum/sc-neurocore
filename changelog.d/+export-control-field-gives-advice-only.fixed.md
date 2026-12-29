<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`score_supply_chain_risk` no longer states an export classification. It named one RAD750 profile `ITAR` and the other
one `EAR99`, without a source for either. The field `export_control` is now `check required` for radiation-hardened
and superconducting parts and `not assessed` for all others. The score of the radiation-hardened parts that were left
out before rises by 15.
