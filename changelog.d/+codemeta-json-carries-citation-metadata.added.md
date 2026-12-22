<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`codemeta.json` carries the citation metadata in CodeMeta 2.0 form for software harvesters: name, version,
licence, repository, DOI and author from `CITATION.cff`, description and keywords from `.zenodo.json`, links
and the Python requirement from `pyproject.toml`. `tests/test_codemeta.py` checks every shared field, and
`tools/version_surface_audit.py` holds its version to the project version.
