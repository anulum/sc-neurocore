<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`MeepAdapter.run_simulation` measures what it returns. `reflection` and `field_decay` were always zero, `transmission`
was a raw flux instead of a share, the substrate index was ignored, and the cell of `build_waveguide_geometry` was
filled by its absorbers. A second run without an end of the waveguide is now the reference for both shares. Requests
with a `ContinuousSource`, or without a way for the light between the absorbers, are refused. A folder called `meep` on
the import path no longer counts as an installed Meep.
