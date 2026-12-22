<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio's training job tests no longer record Torch or torchvision as absent in ``sys.modules``: each runs its job
in a real virtual environment, made with the standard ``venv`` module, whose installed packages are this
interpreter's except the withheld distribution and every distribution that requires it, so the package is
genuinely not installed there. The new test helper that makes such environments serves any test of an optional
dependency's absence.
