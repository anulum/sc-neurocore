<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The FPGA estimate and the platform comparison say what their numbers are. `energy.estimate` claimed to be calibrated
against Yosys and within 20 % of a synthesis; its block costs are assumptions, and a dense layer on an iCE40 needs
seven to nine times the look-up tables. `profiler.compare` claimed to measure Python and Rust and multiplies fixed
times. The API page sets the costs beside a synthesis of the shipped modules, and tutorials 41 and 43 are written
again around code that runs. The numbers themselves are unchanged; the notes of the processor rows name the
assumption.
