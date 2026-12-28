<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The tests of the Studio page take every limit from the load of the host. Cases, hooks and single waits get generous ones
from the test configurations instead of naming their own, and tests that paused for a fixed time before they looked for
a result now wait for the result itself. The servers that these tests start give a job an hour or more instead of
five minutes. The check of fixed limits also reads the limits of hooks.
