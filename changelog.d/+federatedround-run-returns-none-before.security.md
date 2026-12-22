<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`FederatedRound.run` returns `None` before a round that would pass the target ε. It checked the budget after the
clients had sent their data, so the last round went over it. `PrivacyAccountant.allows` answers the question for a
round of a given size.
