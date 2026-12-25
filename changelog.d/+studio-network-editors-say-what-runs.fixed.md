<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The editor of a population or a projection in the Studio shows what the network holds. A field kept the number typed
into it after another edit had changed it: with the input set to `none` and back to `constant`, the editor still showed
the former current while the population ran with 0, and a rule changed to `all_to_all` and back still showed a
probability the projection no longer had. The editor also says what the service refuses of several fields together, such
as parameters the model cannot accept with each other; that refusal stood only in the line above the network.
