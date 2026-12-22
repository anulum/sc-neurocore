<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The 228 literal coverage omit rules, each of which names one file, are written with the checkout prefix as
the variable the ratchet now reads: `${SC_NEUROCORE_SOURCE_ROOT-*}/src/.../name.py`. The instrumented Linux
shards of the hosted run set the variable to the checkout, where each rule is one absolute path; everywhere
else it is unset and the rule is the `*/src/...` rule as before. The omitted files are the same 540 in both
readings. A child process that only runs `pass` under coverage takes 0.7 s with the variable set, against
3.1 s before. `tools/coverage_scope.py` reads the variable form, and the report's configuration is now also
held to carry no `exclude_also` list.
