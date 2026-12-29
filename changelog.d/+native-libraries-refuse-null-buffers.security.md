<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The Go and the Mojo library of the DCLS-max tent kernel return status 3 for a NULL buffer and status 1 for a shape
whose product exceeds the address range; a NULL buffer ended the calling process before. They check every half-width
before the first write, so a refused batch leaves all outputs unchanged. The Go library for dense integrate-and-fire
replay returns its status for refused resources when C has no memory for the result handle, and its release function
ignores an address that holds no live handle.
