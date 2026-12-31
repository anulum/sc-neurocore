<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A NIR file in a newer HDF5 layout is refused when the sizes in the headers of its
trees and heaps are not the ones that HDF5 writes. Such a file could end the
process or take gigabytes of memory, although its checksums were right.
