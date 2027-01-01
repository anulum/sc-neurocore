<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The quantum noise model uses T2 and the gate times. Qubits that wait for a CNOT in `HybridQuantumClassicalPipeline`
relax with T1 and T2 for the time of that gate, so the noisy value of three or more qubits changes. New methods:
`HeronR2NoiseModel.thermal_relaxation(time_ns)` and `coherence_limit(qubits)`, the error that relaxation alone causes
in a gate. Times that no device can have are refused.
