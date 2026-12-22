<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

deptry 0.25.1 checks on every change that each third-party module the package imports is declared in
`pyproject.toml` and that each declared dependency is imported: the `dependency-declarations` job of `ci.yml`
runs it in an environment holding only the hash-locked `requirements/deptry.txt`, and the build gate requires
it. `[tool.deptry]` maps the distributions whose import names differ and lists the findings that stand on
purpose; `docs/development/dependency_review.md` gives the verdict on all 170 findings of the first run, and
`tests/test_tools/test_dependency_declarations.py` holds every exception to a verdict. The `studio` extra now
declares `anyio`, `pydantic` and `starlette`, which Studio imports directly, and the `nir` and `sonata` extras
declare `h5py`, which their readers open directly.
