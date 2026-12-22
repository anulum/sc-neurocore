<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`DPCertificate` calls a federated run compliant only when every round clipped its gradients. Without `clip_norm` a round
sends the smallest and the largest gradient as they are, and no ε covers that. `PrivacyAccountant.range_disclosed`
and `FederatedRound.status()` say so.
