<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`RankMapper.assign` spreads the partitions evenly over the ranks: no rank holds more than one partition above another. The
last rank used to take the whole remainder, for example four of seven partitions on four ranks. Fewer than one rank is
refused with a `ValueError` when the mapper is made.
