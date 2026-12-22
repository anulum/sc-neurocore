<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A weekly workflow checks the repository on the pre-release of CPython 3.16. It compiles every Python file with
warnings as errors, and it runs the tests of the repository's tools that need pure Python only on 3.14 and 3.16 and
names those that pass on 3.14 alone. NumPy and SciPy have no wheels for 3.16 yet; the workflow fails when they
appear, so that the tests of the package join it.
