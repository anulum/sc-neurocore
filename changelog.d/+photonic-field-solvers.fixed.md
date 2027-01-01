<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`FDTD2DSolver` keeps the field of an injected source. The split components stayed empty, so the source vanished in the
first step and the simulation went on with a rest of less than a thousandth. `wavelength_nm` of both solvers had no
effect; a pulse now carries its wavelength in the medium. The propagation loss of `FDTDSolver` follows the way of the
wave instead of the number of steps, the absorbing layers match every material and cells of any shape, and
`field_energy` weighs both fields by the medium, so that it is conserved. `PhotonicCompiler` simulates a pulse of the
mean optical power in silicon; it derived the refractive index from the wavelength before.
