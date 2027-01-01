<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`DVSInputLayer.process_events`: an event decays from its own time on. Every event of a batch counted as if it had come
at the end of the batch, so the same recording gave another surface for every way of cutting it into batches.
