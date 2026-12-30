<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The owners of native learning rules refuse every call after `close()`. Before, the weights of a closed layer were
whatever its memory held, a closed rule had the weight 0, and steps were dropped without a word.
A number that is infinite or zero in the 32 bits of the native library is refused by name; the library ignored such a
step, and a constructor only said that it failed. A `RustRuleLayer` that would take more than half of the memory of the
host is refused before it is built, where the system had promised the memory and then ended a program for want of it.
