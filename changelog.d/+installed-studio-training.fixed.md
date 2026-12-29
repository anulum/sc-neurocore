<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
Studio release checks now exercise the same Python and engine wheels with and
without CPU training. They check the reason a trainer cannot start and compare
a run resumed from its first checkpoint with a continuous run. Both
browser reports must match their own interpreter and the wheel digests.
