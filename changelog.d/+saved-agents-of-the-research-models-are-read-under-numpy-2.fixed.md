<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`DigitalSoul` in `research/` reads the files with arrays that it writes. Under NumPy 2 it refused each of them, because
its list of permitted names had those of NumPy 1. It holds copies now: until now its record changed with the agent that
it had captured. A file that holds no record is refused.
