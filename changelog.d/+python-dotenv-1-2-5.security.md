<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The locks move python-dotenv to 1.2.5. From 0.21.0 to 1.2.4, `dotenv list --format=shell` prints variable names
unescaped, so a prepared `.env` file can put shell commands into its output (CVE-2026-142609). SC-NeuroCore does not
call this command. If you run it on files from others, install python-dotenv 1.2.5 or newer.
