<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio's workspace concurrency and review-refusal tests use only real conditions. Contention between two
browser saves comes from a third party really holding the workspace lock, not from a substituted clock, and every
busy refusal waits the product's own lock time instead of a shortened private one. The project root is set
through its public configuration, the thread runner keeps each outcome without a blind exception handler, and
the tests carry no lint or type suppressions.
