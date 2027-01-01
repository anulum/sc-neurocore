<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
`Deployer` checks `DeviceSpec.axons_per_core`. A mapping in which more neurons reach a core than it has input axons was
reported as fitting; now `fits` is `False` and `validate` refuses it. The new function `input_axons` counts them for
every core.
