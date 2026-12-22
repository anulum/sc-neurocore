<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The pre-push hook runs `tools/preflight.py --light`. It checks the light gates of the change on the workstation
and leaves Clippy, the Rust documentation ratchet, bandit and mypy over the package, the docstring policy suite,
the frontend gate and the pre-commit range to the hosted runners, which run each on every push to `main` and
every pull request. `LEFT_TO_CI` names the workflow of each, and `tests/test_tools/test_preflight_light.py` holds
the workflow's triggers, its path filter and the command there. The engine Clippy step in `v3-engine.yml` now
covers `--all-targets`, as the local gate did, and the workflow also runs when the workspace `Cargo.toml`, the
`Cargo.lock`, the `.cargo` configuration or a rustfmt or Clippy configuration changes, every input the local
gate guarded. Without `--light`, a preflight run by hand still runs every gate the change touches.
