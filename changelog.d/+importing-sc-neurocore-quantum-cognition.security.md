<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Importing `sc_neurocore.quantum_cognition` no longer changes `sys.path`. The GOTM brain put
`<SC_NEUROCORE_GOTM_ROOT>/agentic-shared` first on the path, the bare `/agentic-shared` when the variable was
unset, and then imported a module named `llm` from it; the command line did the same for `--model`. A module
placed on such a path could replace any later import of the process. Local language-model guidance now uses
an `llm` module only when the caller's environment can already import it.
A test holds every module that the wheel ships to leaving `sys.path` unchanged.
