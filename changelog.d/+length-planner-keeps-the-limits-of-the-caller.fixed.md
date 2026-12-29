<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
`compiler.adaptive_precision.assign_lengths` keeps the limits that it is given. With `max_length` above 65,536 it still
stopped there. With a smaller limit it cut a stream without a word: at a target of 0.01 a layer with one input needs
18,445 bits and received 1,024. It warns now, with the error that the longest allowed stream keeps. Limits that are no
powers of two ended in an unrelated refusal; the lengths between them are used. With a `min_length` below 64,
as by default (32), a stream is that short where the target allows it; 64 bits had been the least.
