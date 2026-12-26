<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Twenty-five neuron models whose Julia kernels share one start of Julia go on with their next backend when `juliacall` is
installed and its Julia does not start, for example because the configured executable is missing. The question whether
the Julia backend is available, and an automatic selection that came as far as Julia, ended with the exception of
`juliacall` before. The kernels that are loaded on their first call try the start of Julia once in a process, and a
source that the installed Julia does not take leaves the backend unavailable as well.
