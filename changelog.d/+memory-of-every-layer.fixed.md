<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`estimate_memory` counts every layer of the package by the arrays it holds: sparse connections with their indices, the
shared weights of `SCDenseLayer`, the synapses of `SCLearningLayer`, convolution kernels and both paths of
`SCRecurrentLayer`. These layers counted nothing before. It knows the unit `GB`, and another unit raises `ValueError`,
where the number of bytes was printed with the name of the unit.
