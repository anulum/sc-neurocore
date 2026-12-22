<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A Studio training run no longer ends without a result on some processors without AVX-512. The MKL library in
PyTorch picks its vector code at the first call. When several threads made that call at once, one of them could
enter the AVX-512 code, and the system ended the training process. The run now computes one number on one thread
first. On such a processor 15 of 492 first calls ended the process before, and none of 492 after.
