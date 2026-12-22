<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`snn_optimizer.redundancy_elimination` and `snn_optimizer.layer_fusion` compute in double precision and store the new
weights in it. Integer and half-precision weights overflowed without a warning, and the network put out something else.
