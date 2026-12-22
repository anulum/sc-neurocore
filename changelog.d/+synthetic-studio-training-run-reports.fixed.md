<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A synthetic Studio training run no longer reports a loss of zero for data it never saw. With a batch size above
103 the run validated on no samples, and above 409 it also trained on none, yet it ended as completed; the page
offers sizes up to 512. A split smaller than one batch is now served whole. Runs with smaller batches give the
same results as before. A conversion run also refuses a training split that serves no samples, as it already
refused such a validation split.
