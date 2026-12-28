<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The Studio page no longer calls an analysis or a scan of the catalogue failed when the service refuses to tell its state,
or its answer cannot be read. It says that the state could not be read, and why, names the job and says that it may still be
running. After a fault of the service itself (HTTP 500 and above) the page goes on asking, as it does when nobody answers.
