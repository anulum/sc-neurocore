<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

On a CPython build that links zlib-ng, such as CPython 3.14 on Windows, the Python waveform writer now writes
Zstandard level-19 sections through the standard library's `compression.zstd` and asks the Rust writer for the
same. zlib-ng writes different DEFLATE bytes at level 9 than the classic zlib the Rust writer uses, so the
installed-codec acceptance found native `full` packets that differed from the Python reference on Windows 3.14.
Python reads Zstandard sections with `zstandard` or `compression.zstd`. The section writers and readers are public
in `sc_neurocore.spike_codec.waveform_compression`, whose `section_method()` reports the writer in use.
