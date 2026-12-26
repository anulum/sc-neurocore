<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
Under `Network.run(backend="mpi")` a model that draws from the process-wide NumPy generator (`GalvesLocherbachNeuron`,
`StochasticIFNeuron` and others) saw the same numbers in every run of a network, because each run seeded the
generator anew. A later run now goes on where the last one stopped, as on the Python backend. The state of the
caller's own generator is put back after the run. The rank takes its stream from the seed with
`numpy.random.SeedSequence`, so these models give other numbers than before for the same seed. A seed at the upper
end of 32 bits no longer leaves the other ranks waiting for ever, and a larger one is taken as on the Python backend.
