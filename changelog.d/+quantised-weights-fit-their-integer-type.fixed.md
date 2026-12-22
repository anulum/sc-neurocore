<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`QuantizedLinear` and `QuantizedLIFNet` export weights of 9 to 24 bits as `int16` or `int32`. They stored all widths as
`int8`, which overflowed above 8 bits. The exports of `QuantizedLIFNet` and `SCAwareLIFNet` are copies that further
training does not change, and refuse weights and biases that are not finite.
