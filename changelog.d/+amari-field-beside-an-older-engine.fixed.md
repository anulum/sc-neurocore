<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The automatic choice of a backend for the Amari neural field took an engine package older than 4.0, whose field has
fixed parameters, and then ended with an error. Such an engine counts as an absent backend now: the choice goes on to
the next one, and `backend="rust"` says that it is unavailable.
