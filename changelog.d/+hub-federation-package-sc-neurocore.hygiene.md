<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The Hub federation package (`sc_neurocore.federation`, five modules) is measured in the coverage union: the run
omit rule `*/federation/*` is removed, and its own tests hold all five at 100 % statements and branches. The
federation manifest reads the package version at import, as the desktop backend does. Its version resolver kept
an import fallback and an installed-distribution fallback that could never run: `sc_neurocore` itself imports
its version module first. Both fallbacks and their two coverage pragmas are removed. The package docstring names
the platform SDK without a Python version.
