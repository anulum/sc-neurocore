<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The SHD event wrapper reports completion on the first CTRL read after busy
falls. Boards running the 4.3.0 event image need a rebuilt bitstream. A second
read cannot establish which run completed after another start or reset.
