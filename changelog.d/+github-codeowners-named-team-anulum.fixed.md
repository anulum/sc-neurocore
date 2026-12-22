<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`.github/CODEOWNERS` named the team `@anulum/maintainers` on every rule, but the repository belongs to the
personal account `anulum`, which cannot have teams, so GitHub reported each rule as an unknown owner and
ignored it. Every rule now names `@anulum`, `GOVERNANCE.md` no longer describes the team, and
`tests/test_maintainers.py` keeps each owner a user handle that `MAINTAINERS.md` lists.
