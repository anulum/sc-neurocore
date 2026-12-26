<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`python -m sc_neurocore.neurons list` names all bundled models. It ended with a traceback at the first model that is
a description only; such models are marked now, and `info` shows them with the reason. An unknown model or target, a
file that is no schema, a file that cannot be written and a refused run end with one sentence and status 1.
`simulate` refuses a number of steps below 1, `compile` counts the bytes it writes and refuses `--target` together
with `--precision`, which it ignored before, and `precision` judges a schema without a time step at 0.1, the step
the model runs with. `validate` accepts the path of a file, which it reported as missing before, and a named model
that is no mere description must also build.
