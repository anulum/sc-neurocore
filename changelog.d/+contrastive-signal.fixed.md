<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`CSDPRule` has the contrastive signal of its paper: a real sample changes the weights by how far the layer is from
taking it for a real one, a spoilt sample by how far it is from refusing it. The new parameter `threshold` (10.0) is
the goodness between the two. Before, every real sample strengthened the weights however good its answer was, so they
grew until the neurons ran into their limit. In the tutorial the goodness of real and spoilt samples after 1000 steps
is now 13.7 and 2.8; it was 23.0 and 19.0. `sc_neurocore.accel.contrastive_ssl.csdp_update` takes `threshold` too.
