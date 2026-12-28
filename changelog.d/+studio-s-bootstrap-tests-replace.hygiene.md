<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio's bootstrap tests no longer replace `os.fdopen` or `os.replace`: a child whose files may not grow past 640
bytes bootstraps a record with a long principal id, so the kernel refuses its write with `EFBIG` inside the create
or the replace step, and each step is checked to clean up after itself.
