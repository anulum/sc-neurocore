<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The hosted Rust documentation job keeps a cache for the check it runs now, and builds the engine's dependencies in
a step of its own. Since the measurement checks the engine instead of compiling it, the former cache no longer held
the dependencies it needs, so every run built Z3 again: 25 minutes instead of one, 5 below the limit.
