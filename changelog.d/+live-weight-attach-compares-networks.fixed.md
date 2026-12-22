<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A live weight attach compares the two networks from the job records. It used to look the configurations up in the
memory of the Studio process that answers, so after a restart, or with a second Studio on the same job root, a
network of another shape was accepted at the route and refused only by the worker, and a correct attach was recorded
with the fingerprint of the default network. A running job of another kind is no longer accepted as the target.
