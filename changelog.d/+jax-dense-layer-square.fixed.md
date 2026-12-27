<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
`JaxSCDenseLayer.step` and `run` no longer leave the weights out of a layer with as many inputs as neurons. The layer
decided by the number of values whether they are inputs or currents, and took them for currents there, whatever the
weights were. It refuses such a call now until `values="inputs"` or `values="currents"` says which of the two is meant;
code that passed currents to such a layer adds `values="currents"`. Other layers work as before.
