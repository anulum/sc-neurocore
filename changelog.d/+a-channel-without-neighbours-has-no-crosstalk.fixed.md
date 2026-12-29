<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`CrosstalkAnalyzer.analyze` gives `None` for the crosstalk and the signal-to-noise ratio of a wavelength channel without
a neighbour. It had reported the crosstalk of one neighbour, -25 dB by default. `worst_xt_db` is `None` when no channel
has a neighbour; for an empty list it had been 0.0. The photonic co-design loop reads the new value.
