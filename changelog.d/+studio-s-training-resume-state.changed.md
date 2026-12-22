<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio's training resume state, `training_resume.py`, leaves the coverage omit list and is measured by the
full-suite gate. A saved position whose completed-epoch count is not an integer, or whose configuration,
optimiser or generator state is not a table, is refused as a resume mismatch naming the field and the type
found, instead of being converted or failing with a type error; four `type: ignore` comments go with it. The
resume tests carry docstrings and are held by the docstring policy, and the dataset fingerprint of plain values
is tested through a real data loader.
