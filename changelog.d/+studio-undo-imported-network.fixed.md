<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Undo in the network editor of the Studio brings back the network that an imported file replaced, with the timestep, the
duration and the seed it had. The import was not recorded as an edit: Undo went to the state before the last edit of the
replaced network and left the settings of the file, at which that network could be refused, and a Redo from before the
import put it in the place of the file. The import also ends the selection, which kept naming populations that had left.
