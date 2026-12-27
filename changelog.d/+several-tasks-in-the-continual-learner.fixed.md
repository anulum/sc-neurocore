<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`ContinualLearner` protects all tasks it was given: a second `compute_fisher` adds to the first one and no longer
replaces it. The new `ewc_gradient` gives the gradient of the penalty for training code without automatic
differentiation. Gradients that do not fit the weights are refused; missing layers counted as unimportant before.
Tutorial 58 runs from top to bottom. It called four functions that do not exist and showed an invented report.
