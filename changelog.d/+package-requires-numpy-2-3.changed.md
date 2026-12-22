<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The package requires NumPy 2.3.2 and SciPy 1.16.1, the first releases with wheels for CPython 3.14. The former bounds,
NumPy 1.24 and SciPy 1.10, admitted releases that have no wheel for a supported Python. CI now runs the numerical
tests of the base package on exactly the oldest versions it admits.
