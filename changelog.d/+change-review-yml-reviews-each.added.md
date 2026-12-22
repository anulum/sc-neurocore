<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`change-review.yml` reviews each push to `main` and each pull request. Its `dependency-review` job runs
GitHub's dependency review (v5.0.1, pinned by commit) on the change, so a dependency version with a known
vulnerability of any severity fails it. Its `commit-subjects` job checks the Conventional Commits subject of
every commit the change adds. Each push runs in its own concurrency group, so no push cancels the review of
another.
