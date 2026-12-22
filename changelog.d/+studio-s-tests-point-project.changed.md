<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio's tests point the project root at their own directory through the public
`SC_NEUROCORE_STUDIO_PROJECT_ROOT` configuration, as an operator sets it before launch, instead of replacing a
private module attribute. The reserved-name refusal is checked through the public save, which writes nothing
under the configured root, instead of a private helper. The replay-pack command-line tests lose four lint
suppressions they never needed, and the workspace revisions tests a lint and a type suppression; the revisions
tests now carry docstrings and are held by the docstring policy.
