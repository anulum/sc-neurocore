<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The engine refuses a matrix that is stored by columns (Fortran order). Before, seventeen functions and methods, among
them `DenseLayer.forward_batch_numpy` and the encoders of rasters and waveforms, read the memory of such a matrix by
rows and gave the answer for another matrix. So did `py_scc_batch` of the stochastic doctor's core. The codecs and layers
of the Python package put a matrix into row order first and were right. Pass `numpy.ascontiguousarray(x)`.
