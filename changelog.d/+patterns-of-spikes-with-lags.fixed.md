<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`spade_detect` searches patterns with lags directly and repeats the whole search on each surrogate, in the source
checkout. It had looked for lags only among neurons that also fired in the same bin, and had fitted the lags to the
data and not to the surrogates, so 8 of 20 groups of independent trains gave a pattern at a level of 5 %. It refuses a
number of surrogates with which no pattern can be significant. The new parameter `max_lag` limits the window.
