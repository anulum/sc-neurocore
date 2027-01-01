<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`TemporalDistillationLoss` compares the student with the teacher step by step, as it always said. It compared the
means over all steps, so a student with the right answers at the wrong time had no loss. The teacher may have another
number of steps.

`SelfDistiller.student_loss` runs the model at `T_student` steps, a setting that did nothing. Logits of several steps
give one distribution for each step. The tutorial no longer names accuracies without a measurement.
