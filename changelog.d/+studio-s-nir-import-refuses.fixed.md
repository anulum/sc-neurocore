<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio's NIR import refuses a file whose `nir.Linear` or `nir.Delay` does
not join two populations, such as a weight between `nir.Input` and the first
population. It used to drop that weight and answer success, so two files
that differed only in their input weight imported as the same network. The
refusal names the node and what feeds it, and the import route answers 422
without a graph, so the open workspace stays as it was.
