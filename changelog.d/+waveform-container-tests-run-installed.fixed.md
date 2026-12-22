<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The waveform container tests run in the installed environment instead of replacing `zstandard` and `pywt` in
`sys.modules`. The round trip, section-geometry and snippet-metadata tests now check that the Python and Rust
writers agree with the real section writer and background denoising, and read residuals through the public
`waveform_compression.inflate`.
