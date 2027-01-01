<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`MetaPlasticityEngine`: every rule set of the evolver is active for `evolve_interval` steps and is judged by the
metrics of these steps. All rule sets got the metrics of the same step before, so their fitness differed only by their
target rates. Neuromodulators scale the learning rate and the time constants of `effective_stdp()` and leave the rules
unchanged; they multiplied the learning rate in every step, which brought it to 0 or 0.1 within some hundred steps.
The homeostatic gain follows `mean_rate_hz`, `adopt_best()` makes the best rules active, a child without a trial is
never the best, and the rule sets of `inject_diversity` have usable learning rates.
