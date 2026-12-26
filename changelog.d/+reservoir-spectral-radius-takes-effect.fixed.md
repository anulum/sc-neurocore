<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`SCRecurrentLayer` ignored `spectral_radius` and `feedback_strength`. With 200 neurons its recurrent weights
had a spectral radius of about 20, every state stood at the upper limit, and the tutorial on reservoir
computing predicted no better than the mean of its series. The weights are scaled to the product of both
parameters now, and the same tutorial predicts with a normalised error of 0.001. A negative radius is refused.
The tutorial also measured the memory on future values and compared stream lengths, which the layer does not
use; both sections are corrected.
