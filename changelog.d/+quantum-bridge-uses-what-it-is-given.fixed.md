<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
`FisherPosnerQuantumBridge` refuses a backend it does not know; a misspelt name was emulated and
reported under the misspelt name. The emulation computes the Bell pair circuits exactly: pairs that
share qubits could get the expectation 0 where PennyLane gives 1 or -1. `optimize_phases` turns the
phases of all qubits instead of the first alone, and `apply_orchestrator_bias` starts from the
phases it is given, which it had ignored. A pair must name two different qubits of the bridge; -1
was taken for the last one. When IBM Quantum refuses a connection or a run, the error is a fixed
sentence and the message of the client stays its cause. A backend whose package is missing is an
`ImportError` when the bridge is built; for Qiskit Aer and the client of IBM Quantum it was a
`RuntimeError`, for Aer only with the first circuit. The channel `local` of the client simulates a
device without an account, and the metadata say in `hardware` whether a device of IBM Quantum ran.
`execute_posner_circuit` finds the tool of the source checkout and leaves the import path as it was.
`GOTMBrain` keeps the bridge phases from step to step and in its saved state, and passes its seed to
the bridge; each step had started from new random phases.
