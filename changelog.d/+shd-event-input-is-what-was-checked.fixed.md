<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The SHD driver copies the spike raster at the call and sends the copy it has checked. Before, a boolean or `int64`
array that changed during the run reached the board as it was then, and a count above 15 was cut to four bits.

The SHD event wrapper ignores a write without an active byte lane; before, such a write could commit a frame or a load
word, or take the seal away. An accepted start clears the frame store, so words written before it no longer stand in the
first frame. Boards running the 4.3.0 event image need a rebuilt bitstream for both.
