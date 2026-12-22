<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The coverage exclusion ratchet accepts a pinned omit rule written with the checkout prefix as a variable,
`${SC_NEUROCORE_SOURCE_ROOT-*}/src/.../name.py`, and reads it as its `*/src/.../name.py` form; any other
variable in an omit rule is refused. A literal rule (`*/.../name.py`, no other wildcard) that matched exactly
one file may be respelled as the pin of that file without the measured scope growing. The ratchet also holds
two lists it did not read before: the report's `omit` may name only rules of the run's `omit`, and an added
`exclude_also` pattern is refused like an added `exclude_lines` pattern. The variable exists because coverage
tries every omit rule on every source file each time a process saves its data, and a rule that begins with a
wildcard is retried from every character of the path: the 281 rules, 228 of them literal, cost 3.1 s per
process, so a child process that only ran `pass` took 3.1 s under coverage and hosted tests that allow a
child three to five seconds failed. With the variable set to the checkout root the same child takes 0.75 s
and the omitted files are the same 540; with it unset nothing changes. The rules themselves are respelled in
the next change, because the hosted run judges a change with the ratchet of the commit before it.
