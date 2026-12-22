<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`tools/commit_subject_check.py` holds commit subjects to the Conventional Commits form, `type(scope)!: summary`,
with the project's `bench`, `evidence` and `release` types besides the standard ones. It runs as the
`commit-msg` hook of `.githooks` and of pre-commit, as the `commit-subjects-range` gate of the pre-push
preflight and in `change-review.yml`. Git's merge subjects are kept as Git writes them; `fixup!`, `squash!`
and `amend!` subjects pass the hook but not a push.
