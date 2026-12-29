<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The equation compiler and Studio now show where a fixed-point product wraps
or a state saturates on the first step at zero input. In Python and the CLI
you can check an input range and require every conversion to fit before
writing RTL. The report distinguishes a concrete failure from a conservative
bound and keeps coefficient rounding separate.
