<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The coverage exclusion ratchet accepts a line added to an omitted file only under an owner licence that the base
revision already holds. Such licences wait under `omit_licences_pending` of
`tests/fixtures/coverage_exclusions.json`, with the same fields as the licences for pragmas: the file, the
enclosing function or `<module>`, the SHA-256 of the line without surrounding whitespace, the ruling and its UTC
time. A licence covers that line in that function only, is read from the base only, must be removed once the line
is written, and lapses after fourteen days. Every other added line of an omitted file is still refused. The
inventory records the owner's ruling of 2026-12-18 and five such licences: the Python 3.14 switch moves the
Studio desktop runtime path from `python3.12` to `python3.14` in `bundle.py`, `archive.py` and
`installation_registration.py`. No CI lane measures these three modules on push; the desktop installation
workflow that holds them to 100 % runs only by hand.
