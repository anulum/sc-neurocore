<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`benchmarks/bench_fault_injection.py` measures all five fault models again. Since `FaultInjector.inject` refuses
Boolean streams for `GAUSSIAN_NOISE`, the program had ended at that row without writing a result. It now also compares
the number of bits that Gaussian noise changes with its expectation; before, that row was always marked as fitting.
