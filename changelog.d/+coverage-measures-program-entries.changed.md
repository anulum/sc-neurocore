<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The coverage gate measures the programs behind `if __name__ == "__main__"`, and the lines that refuse an
unfinished function or an encoding error. Started as a module, `drivers/sc_neurocore_driver.py` prints
`No connection to the hardware.` with the reason on a computer without the board, where it announced a
passed check before; `connect()` prints the same text and returns the driver,
or `None`.
