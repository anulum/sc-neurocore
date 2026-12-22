<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Stop on a Studio training run whose record is purged in the same moment now answers that the run was not found. The
Studio answered with a server error. It happened when the state of the run was unknown, so the storage service refused
the cancellation, and an administrator purged the run before Stop asked how it had ended.
