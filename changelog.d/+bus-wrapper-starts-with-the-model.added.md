<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`generate_bus_wrapper` takes `reset_values`: the words that the parameter registers hold after a bus reset. With the
words of `neuron_ports` a neuron runs its model as soon as software enables it. Before, every register started at zero,
and a model that divides by a parameter had no defined result until software had written it. The guides for SoC
integration, hardware profiles, deployment and RISC-V paired the wrapper with a neuron that lacks its ports; their
examples now build, and a test runs each circuit with the driver of its guide.
