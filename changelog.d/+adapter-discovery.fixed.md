<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`discover_adapters` no longer leaves out a broken adapter of an installed package without a word. It warns with the name
of the package and the reason, whatever error the import raised, and finds the others. A name that another class holds
is not given away; the function formerly returned one class and kept another in the registry.
