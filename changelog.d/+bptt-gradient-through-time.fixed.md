<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`BPTTLearner` and `TBPTTLearner` follow the gradient back through the steps. They only used the input that arrived in
the step of the error, so `k` decided how often the weights changed and nothing else; they also took the slope of a
spike from the voltage after the reset and always assumed a threshold of 1. The gradient now has the scale of the
membrane, so a learning rate chosen for an earlier version has to be chosen again. Output neurons other than
`StochasticLIFNeuron` and `SCLapicqueLIFNeuron` are refused. `MetaLearner`, which uses the same gradient, is described
as the method Reptile and `EligibilityTrace` as a trace of coincident spikes; neither was what its page said.
