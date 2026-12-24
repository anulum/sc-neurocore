<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The Studio's NIR export wrote a wrong connection when a population had the
name of one of the nodes that the export adds: beside a population `pilot`, a
population called `output_pilot` was joined to it in the file, or the file could
not be read back. This could happen with networks from the API or from a graph
file; names that the Studio gives itself were never affected. The added node
gets the next free number now, for example `output_pilot_0`, and the notes of
the export name it. Files with such a wrong connection are refused when they
are read; export the network again.
