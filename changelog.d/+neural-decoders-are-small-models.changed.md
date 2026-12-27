<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The page and the texts of the neural population decoders say what the four classes are: small NumPy models that share
an idea with POYO, POSSM, NDT3 and CEBRA. They had been called publication-exact. Three have random weights and no
training, and none reaches the accuracy of its paper. In the source checkout `POSSMDecoder.encode_causal` uses its
`dt`, which it had ignored, and `CEBRAEncoder` refuses a temperature that is not above zero and data for fewer than
two pairs.
