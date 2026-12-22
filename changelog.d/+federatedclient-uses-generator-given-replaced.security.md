<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`FederatedClient` uses the generator it is given. It replaced `rng` by one made from the number of the client, so
anybody could repeat its noise and remove it. Without `rng` the client still makes that generator: it repeats a
simulation, and it protects nothing.
