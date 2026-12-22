<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The Studio catalogue now shows the time step and parameter values that a run uses when the request sets
none. A descriptor describes a model's source profile, and for two models that profile is not the
constructor's: the catalogue showed `LapicqueNeuron` at Lapicque's 0.01 ms step while a run that set no step
used the constructor's 1 ms, 100 times longer, and showed `QuadraticIFNeuron` at 0.05 ms with Latham's reset
and peak voltages (−3 and 10.33) while its run used 0.01 ms, −1 and 1. The list also gave 16 map and
discrete models their iteration interval of 1 instead of the 0.1 ms clock their runs use. `dt` and each
parameter's `default` now come from the run that sets nothing; the descriptor's values stay as `source_dt` and
`source_default`. A client that submits the values it shows runs exactly the default run, and a test holds this
for every registered model.
