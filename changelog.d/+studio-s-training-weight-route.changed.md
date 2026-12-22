<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio's training-weight route failure tests no longer replace the job manager, the status reader or the attach
paths; each restore refusal now comes from a real training job and its real artefacts, including weights damaged
on disk after publication and a restore worker that outlives its job timeout. The answers no real record or
worker produces are documented as guards in the test module.
