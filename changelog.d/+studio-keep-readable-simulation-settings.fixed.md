<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio 4.0.0 through 4.3.0 could save a fractional simulation seed and then refuse to open the project or browser
session. Studio now checks the seed, frequency and trial before saving. If a setting is invalid, the editor explains
what to correct and keeps your changes on screen. The previous revision and saved sessions stay intact.

If the server refuses a save because another editor changed the project, **Keep refused edit** still recovers the
submitted version even if a later draft contains a broken equation or an invalid seed. The newer draft stays in the editor.
