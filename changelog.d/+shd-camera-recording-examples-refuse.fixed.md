<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The SHD and camera recording examples refuse a saved report nested deeper than 16 brackets by their own
count, made outside JSON strings. They relied on the interpreter's recursion guard, whose depth differs between
Python versions: 16,000 nested brackets were refused on Python 3.12 and parsed on 3.14, where the camera
command then answered with a different refusal and the SHD limit of 64 KiB could not reach the guard at all.
