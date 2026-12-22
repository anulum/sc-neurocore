<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The `python-api` job of `ci.yml` compares the public Python API with its release baseline, beside the
engine's `engine-semver`: `tools/python_api_check.py` runs `griffe check` (2.4.1, hash-locked in
`requirements/griffe.txt`) against the release this tree carries, or at a release bump against the highest
lower release, and refuses a breaking change unless the bump is a major one. Compared with 4.2.0, the 4.3.0
API has 58 breaking changes that this check would have refused in a minor release.
