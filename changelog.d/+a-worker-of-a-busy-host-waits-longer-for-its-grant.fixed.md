<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
On a busy host a Studio job no longer fails because its worker was registered late. The worker waited 15 seconds for
its admission on every machine; now a host that started it slowly gets ten times as long as that start took, on top of
the wait for the job ledger. In the isolated storage mode a worker that does not ask for its grant in time ends its job
as one that the host was too busy to start (HTTP 503), and no longer as a failure of the server (HTTP 500).
