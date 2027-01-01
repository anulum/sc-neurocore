<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
`CognitiveOrchestrator.execute_pipeline` passes on an output that is a list, a number or a `TensorStream`. Before, the
input went on in its place. A module with neither `forward` nor `step`, and one that returns nothing, raise a
`TypeError`.
