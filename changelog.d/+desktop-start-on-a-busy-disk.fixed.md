<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The desktop application starts on a slow or busy disk. It gave its backend 30 seconds for the whole start,
and on a computer that had just been switched on, with another program using the disk, that was not enough:
the window said "The Studio backend did not become ready" and left nothing in the log. It now waits as long
as the backend gets on, shows after ten seconds how long that has been, and gives up only when the backend
does nothing for 30 seconds or ends. The log then holds what it had done, and a slow start is noted there too.
