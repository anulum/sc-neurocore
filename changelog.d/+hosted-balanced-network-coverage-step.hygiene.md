<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The hosted balanced-network coverage step gives each of its native, Python-only and legacy-engine runs its own
data directory, names the step's coverage configuration on every run and combines every data file each run
wrote, named or parallel; before, it read only the named files, which can stay empty while the data sits in a
parallel file beside them. Right after each run it checks that the run's own data holds the lines only that run
can reach and prints every data file with its counts, and it prints which network module the engine-free
interpreter imports and whether the legacy engine has the decimal clock.
