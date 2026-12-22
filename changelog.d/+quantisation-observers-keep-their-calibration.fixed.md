<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A calibrated `PerChannelMinMaxObserver` can be stored and loaded: `load_state_dict` failed for every new observer.
`MinMaxObserver`, `PerChannelMinMaxObserver` and `fake_quantize` name the fault and refuse what gave wrong numbers or
an unrelated error: tensors that are empty or not finite, another number of channels, a scale that is not positive,
and negative values on a symmetric unsigned grid, which became zero. A range narrower than 2.55e-6 keeps the full
resolution of an affine 8-bit grid.
