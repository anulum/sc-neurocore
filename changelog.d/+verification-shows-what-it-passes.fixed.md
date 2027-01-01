<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
Three checks of `sc_neurocore.verification` no longer pass without showing anything. Evidence that fits liveness and
deadlock-freedom alike has to name in `requirement_ids` what it shows, and a passing external proof its artefact and
digest. The temporal checks refuse counts that are negative or not finite and neurons named twice, and two spikes in one
step break a minimum gap. `CodeSafetyVerifier` refuses a built-in such as `eval` also where it is only passed on, and
attributes that lead to an object's class or globals.
