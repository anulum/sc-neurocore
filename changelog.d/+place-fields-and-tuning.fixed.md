<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`place_field_detection`, `spatial_information` and `tuning_curve` treat a place or value that never occurred as
unknown and leave out steps whose position is NaN. An animal that stayed in the two ends of a track gave a neuron with
an even rate several place fields, one missing position gave no fields and no information at all, and with values in
the millions the highest one was lost. The tuning curve holds NaN where it held 0 Hz. `spatial_information` of a
silent train is NaN and no longer 0, and no bins or a step length of 0 are refused.
