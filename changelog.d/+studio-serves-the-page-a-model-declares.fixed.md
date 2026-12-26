<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The Studio shows the reference page that the descriptor of a model names. It looked for a page with the name of the
Python module before, so `SCInclusivePerfectIntegratorNeuron`, `SCLapicqueLIFNeuron` and `SCSymmetricQuadraticIFNeuron`
showed the page of another model of the same module, and five map models with a page of their own answered that they had
none. When the descriptor of a model cannot be read, `GET /api/models/{name}/doc` answers 500 as the details of the
model do.
