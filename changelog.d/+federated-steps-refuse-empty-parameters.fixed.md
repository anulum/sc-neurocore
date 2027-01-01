<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

In `sc_neurocore.federated`, `sparsify_topk` with `k=0` keeps nothing; it kept everything. `stochastic_quantize` needs
two levels, `SecretShare` two parties, and `trimmed_mean` takes a fraction from 0, which is the plain mean, to below
one half.
