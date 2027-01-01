<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`DormandPrinceSolver.integrate` ends exactly at the end of the span. The last time was a sum that could miss the end
by one rounding. The tiny rest was then refused as shorter than the least step and the run failed, or the run ended
one rounding behind the end. About one ordinary span in seventy failed.
