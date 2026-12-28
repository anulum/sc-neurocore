<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Under Python 3.15 the recording readers could interpret a WAV file marked
as 16-bit IEEE float as signed 16-bit PCM. If you encoded such a file,
check the original and regenerate the recording from a signed PCM16
export. Check the scale and peaks for clipping before encoding.

Studio, the command line and both benchmark readers now reject floating-point
WAV input. Studio and the command line explain which format to export.
The readers also reject a PCM16 header whose byte rate disagrees with
the sample rate and frame size. They report a damaged header when the
valid bit count of a floating-point sample differs from its width.
