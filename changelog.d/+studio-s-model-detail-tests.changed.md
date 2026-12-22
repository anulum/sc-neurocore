<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio's model detail tests no longer remove a model module from `sys.modules` or point the descriptor table at an
absent file: real installations lack the Poisson model's module, or their own copy of the AdEx or GLM descriptor,
so the import or the read fails for real and the detail route still answers with what it can read.
