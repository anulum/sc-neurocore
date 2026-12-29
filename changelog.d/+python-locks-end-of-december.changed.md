<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The Python locks take the releases that came out in the last week of December, among them NumPy 2.6.0, FastAPI 0.170.1,
annotated-types 0.9.0, HTTPX2 2.18.4, coverage 7.18.1, Hypothesis 6.179.0, maturin 1.17.3 and juliacall 0.9.38. The
snapshot tests run with syrupy 8.0.2. No package is lowered. FastAPI answers a HEAD request with the headers of the GET
route now; a Studio that enforces its route policies still refuses HEAD where no policy names it.
