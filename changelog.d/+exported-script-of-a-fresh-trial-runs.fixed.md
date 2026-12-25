<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The Python script that the Studio exports runs unchanged when the request asked for a fresh trial or left its seed to
the default. The script carried the request with the seed written in, but the digest of the request without it, so it
stopped with "This installation resolves a different experiment" on the very installation that had written it. Script
and answer of `POST /api/codegen` carry the digest of the pinned request now. `generate_experiment_script` refuses a
request that does not resolve to its specification, and the new
`sc_neurocore.studio.replay_pack.pinned_experiment` returns both parts that belong together.
