<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`to_nir` hands the window of a pooling node on as arrays, as NIR declares them, also when the kernel, the stride or the
padding was changed after the import. Before, such a node held plain tuples. A convolution whose bias was taken away is
exported with a bias of zeros; before, it held none, which NIR does not declare.
