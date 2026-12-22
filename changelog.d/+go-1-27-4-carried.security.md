<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Go 1.27.4 carried six standard-library advisories published on 2026-12-10 (GO-2026-7037, GO-2026-7038,
GO-2026-7039, GO-2026-7049, GO-2026-7051 and GO-2026-7052: allocation, memory and CPU exhaustion in `net/http`,
`encoding/json` and `mime/multipart`, and HTTP/2 proxy connection reuse). Every Go module, workflow, the
development container and the toolchain manifest now pin Go 1.27.5, and the hardware-in-the-loop debugger
module moves `golang.org/x/net` to 0.64.0, which carries the same IDNA and reverse-proxy fixes.
