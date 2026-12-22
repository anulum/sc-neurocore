<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The complete Linux desktop bundle can now be built from the repository alone. `tools/compose_studio_bundle.py` adds
`install.sh` and the menu icon to an assembled runtime and seals the result. The manual told users to run
`./install.sh`, but the repository did not hold that file; it is now part of the package. Every CI run builds two
bundles from its own source and installs, updates, rolls back and removes them. The five delivery and installer
modules are now measured by the full-suite coverage gate.
