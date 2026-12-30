<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The plans of the security packet say whether the scanner itself is there. They looked for the first word of its
command, so mypy, pip-audit, Semgrep, OSV-Scanner and Syft counted as available where only `python` was, and
cargo-audit and cargo-deny where only `cargo` was. The scanner manifest names the `program` of each scanner now, and
a plan refuses a manifest that lost one of its scanners, which was planned without inputs before.
