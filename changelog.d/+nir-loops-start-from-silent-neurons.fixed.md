<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A recurrent NIR network computes its first step like the equation it stands for. The edge that closes a loop started
from zero, so the bias of a recurrent `Affine` arrived one step late whenever the walk cut the loop behind the weight,
and `step()` ended in a `ValueError` when it cut the loop in front of the weight. The first step now reads what silent
neurons send around the loop, in every order of the nodes and through nested graphs. An input that is left out of
`step()` is zero in its whole width.
