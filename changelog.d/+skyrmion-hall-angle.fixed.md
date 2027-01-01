<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`SkyrmionHallCorrector`: the drift angle follows the Thiele equation, arctan(|Q| / (α η)), and the DMI strength,
anisotropy and exchange stiffness give the size of the skyrmion. The damping stood in the numerator, so a film without
damping had no drift; it has the largest. The sign of the topological charge is the side of the drift, `from_material`
takes a `MaterialParams`, and a film that holds no single skyrmion is refused.
