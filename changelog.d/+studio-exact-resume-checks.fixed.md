<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
An exact resume of a Studio training is refused when the data are not those of the stored run, when another kind of
device trained it, or when a part of the saved position is missing or damaged. It used to compare only the first and
the last sample, so a run on changed MNIST labels could pass as a continuation, and it accepted a position without the
state of the Torch generator. The job now says what is wrong, and nothing is changed before the checks have passed. A
training no longer fails at its end when the surrounding process has set another global NumPy generator. Checkpoints
saved by earlier versions support a warm start only.
