<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
Studio says that the drive of a McCulloch-Pitts neuron has to be a whole number. The model counts active inputs and
refuses 1.5, but its `step` did not declare that, so the run failed with "model step could not produce a finite result".
