<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The training form of the Studio takes a number as it is typed. A learning rate typed as `1e-3` reached the run as 3,
because `1e` is no number yet and the form wrote a 0 into the field at that moment; `2.5e2` became 2. The number of
epochs, the batch size, the timesteps and the threshold of a preregistered criterion had the same fault, and an emptied
field showed a 0 that nobody had typed. While a field holds no number, **Train** stays disabled, as before.
