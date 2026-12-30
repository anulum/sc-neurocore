<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The evolution runners report the field and generation when a calculation overflows.
The Python binding raises `RuntimeError`. The Julia, Go and Mojo commands exit with a
diagnostic on standard error and no partial JSON on standard output. The Python
replication engine also checks fitness and diversity before recording a generation.

The offspring check previously ignored the layer limit and the minimum
neuron and bitstream counts. It now enforces all three limits before a
child enters the population. Large counts can no longer wrap into a
smaller topology during mutation. A rejected child leaves a vacancy.
