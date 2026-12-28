<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio now rejects unknown action IDs in `action_overrides` before running a
preset batch or default flow. The response names the unknown IDs and lists
the actions available for that preset. Previously, a typo could leave a
setting at its default even when a guarded or contract run reported success.
For a saved contract, supply `action_overrides` alongside `contract` in the
run request. Studio refuses settings embedded in the contract template.
