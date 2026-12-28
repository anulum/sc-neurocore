<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The fast stream encoders of the engine hold the full probability. Up to 4.3.0 they cut it down to a multiple of
1/256, so 0.0039 gave a stream without a single one, 0.999 gave 0.9961, and a stream held up to 0.0039 of its
length too few ones. This concerns `batch_encode_numpy`, the packed weights of `DenseLayer` with `forward_fast`,
`forward_fused` and the batch and NumPy calls, the rate-coded attention and graph layers, and `GpuDenseLayer`.
Results of a fixed seed change unless every probability is a multiple of 1/256; the scalar encoders are as before.
A stream of 1,024 bits now takes 1.1 to 1.7 times as long, one of 256 bits up to three times.
