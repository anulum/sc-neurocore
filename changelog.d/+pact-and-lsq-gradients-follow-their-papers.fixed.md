<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`PACTActivation` gives every input below its bound a gradient of one, and the bound a gradient from saturated inputs
only, as its paper says. Inputs that rounded to the lowest or the highest level had no gradient, which is a third of
the range with 2 bits, and the bound also moved with the rounding error of the other inputs. A bound above all inputs
shrinks through weight decay alone. `LSQQuantizer` treats a weight at either end of the grid as clipped.
