<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`MAINTAINERS.md` lists the maintainers with their GitHub accounts, and `SECURITY-INSIGHTS.yml` gives the
project's security metadata in the OpenSSF Security Insights 2.2.0 form: contacts, the vulnerability-reporting
route, the governance and policy documents, the distribution points and the security tools with where each
runs. `tests/test_security_insights.py` checks the record against the 2.2.0 schema, closed as `cue vet` reads
it, and checks every claim against the repository: each link names a tracked file, the licence and links match
`pyproject.toml`, and each tool's `ci`, `adhoc` and `release` flags match the workflows that run it.
