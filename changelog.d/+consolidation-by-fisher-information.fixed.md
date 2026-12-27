<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`EWC_SCLayer` protects the weights an earlier task depends on, as elastic weight consolidation does (Kirkpatrick et
al. 2017). `consolidate_task` takes the gradients of the task's samples and computes the Fisher information; before, the
size of a weight stood for its importance. `apply_ewc_penalty` changes the bitstreams the layer computes with, and not
only the number beside them, it cannot overshoot, and it returns the penalty of the paper. A second task joins the first
one and no longer replaces it. Without gradients all weights count alike.
