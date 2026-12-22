<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The CI build checks every distribution before it installs it: `validate-pyproject` validates
`pyproject.toml`, `twine check --strict` the metadata PyPI renders, `check-wheel-contents` the wheel contents
(only the declared top-level packages `sc_neurocore` and `scpn_neurocore`, and `sc_neurocore_engine` for the
engine wheel), and `tools/check_manylinux_tag.py` refuses an engine wheel whose manylinux tag promises an
older glibc than `auditwheel` measures in its symbols. The tools are hash-locked in
`requirements/packaging-check.txt`.
