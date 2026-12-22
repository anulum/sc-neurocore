<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio's project handlers no longer act as the local administrator when a
request reaches them without a principal while route policies are enforced
(lab and server profiles). They answer 401 themselves, whatever the route's
own policy says, so a misclassified project route cannot open every
workspace. The local single-user profile is unchanged.
