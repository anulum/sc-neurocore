<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Every published image and PDF carries the project's metadata: PNG files
their title, author, description, rights and source as text chunks, JPEG
files an XMP packet, SVG files the rights comment, a title, a description
and an XMP block, and PDF files a matching Info dictionary and XMP stream.
Tool names, Exif and editor traces are gone; what each file shows is
unchanged. The brand masters gain their rights and metadata, and
`scripts/generate_header.py` ignores them when it reads the masters, so its
output stays the same. `tests/test_asset_metadata.py` keeps it that way.
