<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`evo_substrate`: settings that changed nothing have their effect.

- `FitnessEvaluator(fitness_type)` chooses the objective that selection follows; it always was the weighted one.
- `ResourceBudget.check` takes the power of a genome as `power_mw` and holds it against `max_power_mw`.
- `SafetyBounds.max_replications_per_gen` limits the offspring of a generation in industrial mode.
- `Organism.lifespan_steps` counts the evaluations that an organism has lived through.
- `HWFitnessReport.hw_composite` gives a clock that was not measured no score. It had the score of an infinite one.
