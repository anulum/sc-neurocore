<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
`sc-neurocore formal verify-network --run-symbiyosys` could not check any contract. The job did not find its files,
Yosys could not read the network or the `bind` statements, the solver was one that the tool kit does not hold, and a
proof would have started from states that the network never reaches. Every run was reported as `failed`. The job now
starts from a module that holds the network and its assertion modules, assumes the reset in the first cycle and counts
the assertions that were read. The command prints each refuted contract with its cycle and trace, and leaves a folder
alone that has the name of the job and was not written by SymbiYosys. An induction without a result and a fault of the
tools have the status `no_verdict`, only a refuted contract is `failed`. `--formal-engine` names the solver,
`--formal-mode cover` asks for a spike of every output, and `compile_network_proof_top` gives the module to callers from
Python.
