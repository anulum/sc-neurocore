<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`ClopathSTDP` follows the rule of Clopath et al. (2010). The depression reads the presynaptic spike itself; it used to
read the average of earlier spikes, so a single spike never weakened the synapse. The potentiation is integrated over
the time step; it used to be added once for every step and was too strong, 15 times at a step of 1 ms and 150 times at
0.1 ms. The voltage averages start at the resting voltage `u_rest`, a new parameter, and not at 0 mV. Weights learnt
with this rule change.
