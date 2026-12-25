<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`SCOnnxExporter.export` raises a `ValueError` that names the layer, before it opens a file, for a network that a file
cannot hold: no layers, a layer that states no size, length or weights (it was written with `n_neurons` -1 and `length`
256), arrays of another size or with values that are not finite, or layers that do not fit together. Code that wrote
such networks has to give the missing values or leave the layer out.
