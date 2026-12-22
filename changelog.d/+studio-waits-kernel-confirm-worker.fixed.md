<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio now waits for the kernel to confirm that a worker group is gone
before releasing its slot during recovery. A live replacement could escape
a process listing. An unreaped zombie now holds the slot until reaped.
Studio also rechecks supervisor departure when process metadata cannot be read.
