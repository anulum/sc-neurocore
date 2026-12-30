<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Twenty-five neuron models go on with their next backend when `juliacall` is installed and Julia does not start or does
not take the source of the model. `simulate` with the default `backend="auto"` ended there with an error of the bridge;
`ExpIFNeuron` met it on every such host, because it asks Julia first. A request for `backend="julia"` is refused by
name as before.
