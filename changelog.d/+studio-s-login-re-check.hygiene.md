<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio's login re-check tests no longer swap the identity authenticator from inside a subclass: the store now
rotates for real while a login verifies, through another administrator's request to the identity routes, timed
from the login throttle's public reservation count, with a costly verifier in the store so that each verification
lasts long enough. The test of a second rotation during the re-verification calibrates itself to the machine's
hashing speed and retries a mistimed attempt at most three times.
