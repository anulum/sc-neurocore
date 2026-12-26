<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The NIR import, the lowering and the circuit compiler raise `NirRefusal`, a `ValueError`, for every graph they refuse,
so a service can show its text without repeating messages that Python or NIR generated. A node type without a model
raises `UnsupportedNirNode`, which is a `NotImplementedError` as before. A recorded node order that is no JSON text is
named as such.
