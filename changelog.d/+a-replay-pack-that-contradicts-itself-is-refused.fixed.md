<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
A Studio replay pack that contradicts itself is refused before it runs. Until now a pack whose list of spike
events, trace summaries or run statistics had been changed still replayed with the verdict `match`, because only
the digest of the events and their number were compared. A pack with a number that a double cannot hold, or with
another kind of value where a trace or a state belongs, is refused with a reason too; it ended in a Python error.
