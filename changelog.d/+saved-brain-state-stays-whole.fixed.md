<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`GOTMBrain.save_state` replaces the state file as a whole. It wrote into the file itself, so a full device or a stopped
process left a cut file and everything learned until then was lost. The file keeps its permissions. `load_state`
restores the spin pool and the counters of the neurons as well, where only the entanglement map and the membrane values
came back, and it refuses a file with fewer neurons than the brain has. A file that is refused leaves the brain as it
was.
