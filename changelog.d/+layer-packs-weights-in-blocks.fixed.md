<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`VectorizedSCLayer` draws and packs its weight streams block by block. It drew all of them at once before
and needed 9 bytes for every bit: 374 MB for a layer of 200 inputs, 200 neurons and 1024 bits, whose packed
streams take 5 MB. The same layer needs 16 MB now. The streams that belong to a seed are unchanged.
