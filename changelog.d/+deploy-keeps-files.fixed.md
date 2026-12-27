<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`sc-neurocore deploy` no longer deletes or replaces files of yours. It removed a folder `hdl` that lay in the output
directory with all it held, and wrote over a `README.md`, `Makefile` or `project.tcl` there, so `--output .` in a
project of your own cost you these files. It now stops before it writes when such a file has another text than its
own, and names it. `--overwrite` replaces these files, and nothing is deleted.
