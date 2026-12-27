<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`Checkpoint.merge` refuses files of substrates with different connections and names the file. It averaged the weights
by their position alone, so such files gave an error about array shapes, or a mean over unrelated synapses when the
counts happened to agree. Notebook 24 shows a merge that works.
