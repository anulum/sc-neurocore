<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
`DesignParams.reset_active_low` selects the edge of the reset that `reset_release_ns` times: the rising one of an
active-low reset, the falling one of an active-high reset. The window was applied to both edges. `aspect_ratio` and `io_margin_um`, which had
no effect, are demands on the floor plan, and one that misses them is refused. Their defaults are now `None`.
