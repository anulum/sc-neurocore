<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The coverage union leaves out the 228 one-file omit rules of the run when it reports. The hosted union gate
fell to 82 % after those rules were written with the checkout variable: with the variable set a rule is the
absolute path of the checkout's file, and tests that run a child inside a copy of the source tree then
measured the copy's files, which `relative_files` records under the real files' names.
`tools/run_full_cov.sh` reads the rules from `pyproject.toml` and passes them to each report command. A first
remedy kept them in the report table of `pyproject.toml`; that made the configuration, which coverage hands
to every child process in one environment entry, 39,928 characters long, over the 32,767 Windows allows, so
the native Windows job failed and the test matrix that needs it was skipped. The configuration is 22,820
characters, and a test now holds it under 30,000.
