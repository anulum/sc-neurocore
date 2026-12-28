<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Seven Studio files leave the coverage omit list and are measured by the
main coverage union at 100 % of lines and branches: `network_nir.py`,
`workspace_store.py`, `workspace_lifecycle.py`, `api/design.py`,
`api/security.py`, `platform/identity.py` and `platform/bootstrap.py`. The
omit globs are narrowed to the files they already excluded, and
`tests/test_studio_released_coverage_paths.py` reaches their refusals, races
and error paths.
