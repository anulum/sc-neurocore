<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`SpikeTracer` records the run that the network makes. It stepped the network in a loop of its own, which left the clock
of the network at 0, lost the spikes of the last step between two runs, counted the steps of every run from 0 in the
monitors, and passed over step observers, `fim_lambda` and spike gating. A step observer with the method
`observe_currents` gets the input of every step (`network.step_observer.CurrentObserver`).
