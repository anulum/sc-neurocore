<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`Network.run` computes the same network in the Rust engine as in Python, or refuses to use the engine. A population of
`QuadraticIFNeuron` got the voltages of another model from the engine, because the engine means the profile of Latham et
al. by that name: -0.8696 after three steps without input where Python gives -0.9709, and -0.0066 after 3000 steps where
Python gives -0.0323, also with the automatic choice of a backend. The ranks of an MPI run, which step their populations
through the engine, had the same fault. `PerfectIntegratorNeuron` and `TrueNorthNeuron` name different models on the two
sides as well. The three names are refused by the engine run now, as `LapicqueNeuron` was, and a rank steps them in
Python. So it is with `FractionalLIFNeuron`, whose memory of earlier voltages a run in the engine did not bring back.

A spike that was still in the delay of a projection when a run in the engine ended was lost. The next run delivers it
now.
