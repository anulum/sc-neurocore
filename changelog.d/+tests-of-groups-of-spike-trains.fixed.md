<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Three tests of groups of spike trains compare with chance as their papers do, in the source checkout. `unitary_events`
tests the number of coincidences against a Poisson law; the number had not entered the test, and 30 % of independent
groups gave events. `cell_assembly_detection` separates assemblies by independent components and finds groups of a
quarter of the neurons and more, which its default threshold of 2 excluded; the default is 1.
`synfire_chain_detection` links two neurons only when their delay is more frequent than chance; it had found a chain
in every group of independent trains.
