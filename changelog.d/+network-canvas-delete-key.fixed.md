<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`Backspace` on the network canvas of the Studio deletes the chosen populations with their projections, as the page
about the canvas says. In 4.3.0 the key deleted nothing: the canvas did not keep which populations were chosen. One
deletion is one edit: one Undo returns all of it, and one Redo deletes it again. The key leaves the network alone while
a dialogue is open and in the table view.
