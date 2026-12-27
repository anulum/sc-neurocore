<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

In the compiled engine `py_conditional_intensity`, `py_isi_hazard_function` and `py_renewal_density` give the values
of the Python functions. The window of the intensity had been centred and knew later spikes, the hazard divided by the
intervals that reach the end of a bin, and the renewal density counted only the next spike. They and
`py_isi_survivor_function` refuse a time step without a meaning with `ValueError`.
