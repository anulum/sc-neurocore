<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The behaviour tags of 39 catalogue models were out of date and are measured again.
Fifteen models that declare no time step cannot run in Studio and carry no tag any
more, among them `TrueNorthNeuron` and `Loihi2Neuron`. Population, field and rate
models no longer count as firing. `tools/populate_behavior_tags.py --models` measures
single models, and the job `behaviour-tags` compares the whole catalogue on every push.
