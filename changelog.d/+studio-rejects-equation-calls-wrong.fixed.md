<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio now rejects equation calls with the wrong argument count before creating a compile job.
For example, `min()` reports that it needs at least two arguments. The Verilog and C emitters
use the same argument counts for empty calls.
