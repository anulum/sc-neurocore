<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`sc_neurocore_engine.py_rk4_neuron_simulate` ends with a `FloatingPointError` that names the sample when the state stops
being finite or, for Hodgkin-Huxley, leaves the physical bounds of the Python model. It returned NaN, an impossible
potential or, after the reset, an ordinary spike of an infinite potential. The Go, Mojo and Julia backends refuse such a
run with the same words. A Hodgkin-Huxley step of `1e-300` ms, which asks for more sub-steps than 64 bits can count, is
refused; the call did not return. The Rust types `IzhikevichRk4`, `AdExRk4` and `HodgkinHuxleyRk4` have a checked
`try_step`; their `step` is unchanged.
