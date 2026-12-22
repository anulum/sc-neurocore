<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`tools/capability_manifest.py --check` can run as a pre-commit hook in a linked Git worktree. Git gives such a hook its
folder and not the tree, so the check took every package for absent and refused each commit.
