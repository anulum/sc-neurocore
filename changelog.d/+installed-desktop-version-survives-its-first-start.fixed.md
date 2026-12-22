<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

An installed desktop application can be updated, rolled back and removed after it has been started. Qt WebEngine 6.12
creates a directory in its own installation when it shows the first page, and the installer refused the version as
changed from then on. The bundle now holds that directory from the beginning.
