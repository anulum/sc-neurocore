<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`deploy` names a PyTorch file that it cannot load and says to save the model's `state_dict()`. A whole saved model,
a damaged file and an empty one ended the command with a traceback, whose text explained how to load the file with
code execution. `safe_load_checkpoint` raises `CheckpointContentError`, a `ValueError`, for all of them; the error of
PyTorch is its cause.
