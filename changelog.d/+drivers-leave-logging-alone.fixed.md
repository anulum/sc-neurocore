<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Importing `sc_neurocore.drivers` no longer sets up the root logger of the program that imports it. A handler
and the level INFO appeared for every library in the process before. The programs
`python -m sc_neurocore.drivers.verify_hardware_link` and `python -m sc_neurocore.drivers.sc_neurocore_driver`
still show the messages of the driver.
