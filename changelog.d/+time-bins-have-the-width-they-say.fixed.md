<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A duration in milliseconds holds all the time steps that it says. A quotient such as 0.3 / 0.1 falls just short of 3 in
floating point and was cut to 2: a generated spike train of 0.7 s lost its last step, and time bins, lags, windows and
dithers could be a step too short. This concerned the spike-train statistics, the trace encoder, the NDT-3 decoder, the
TCBO scenarios and the population rate of the PING circuit.

`psth` and `PINGCircuit.population_rate` divided by the width that was asked for, also when the bins were narrower. Ten
spikes in ten steps of 1 ms with bins of 2.5 ms gave 800 Hz in place of 1000 Hz, and the last centre lay behind the end
of the data. The rates, the centres and `dominant_frequency` now follow the whole steps that a bin really has. `psth`
also ended in an error for trials of different length. Each bin is now the mean of the trials that last to its end;
before, a trial that had ended counted as silent.
