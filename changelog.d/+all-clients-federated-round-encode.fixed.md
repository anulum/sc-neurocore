<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

All clients of a federated round encode their gradients over one range: ±`clip_norm`, or the common range when there is
no clipping. Each client used its own range, and the result was read over the common one, so it had the wrong scale as
soon as the clients differed. Results of a round change.
