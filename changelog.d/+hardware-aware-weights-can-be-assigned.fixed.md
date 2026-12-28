<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`weights` of `HardwareAwareSCLayer` can be assigned, so that `SCBridge.load_from_state_dict` works with the layer; it
ended with an `AttributeError`. The values are programmed into the devices: a healthy one shows its value with its own
error, a stuck one keeps 0 or 1. A matrix of another shape or outside 0 to 1 is refused and changes nothing.
