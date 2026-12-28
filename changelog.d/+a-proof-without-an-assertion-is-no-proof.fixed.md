<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`prove_property` reported a proof when no assertion was part of the design, for example when the checker module was
attached with `bind`, which Yosys 0.33 ignores. Such a run now raises a `RuntimeError` that says what is missing, and the
documentation says how to instantiate the checker.
