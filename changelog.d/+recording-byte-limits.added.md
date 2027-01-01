<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`sc-neurocore codec encode` accepts `--max-output-bytes` for the complete encoded file.
`decode`, `verify` and `verify-many` accept `--max-decoded-bytes` per recording.
Like `decode_recording(max_decoded_bytes=...)` and Studio, they check all decoded arrays
together before reading packets, even when exporting just one field.
For packet readers, `make_file_decoder` accepts the same limit and exposes
the checked layout in `FileDecoder.fields`.

The codec file header, command output and simulation recording descriptor
reject nonfinite numbers when writing JSON. Valid recordings keep their wire format.
