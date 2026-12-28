<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio now measures firing rates over the completed steps without rounding slow spikes to silence. Classification and
simulation report the same rate. Replay recomputes rates and mean spike intervals at full precision, so older
summaries can differ. Studio rejects observation windows or rates outside the finite range.
