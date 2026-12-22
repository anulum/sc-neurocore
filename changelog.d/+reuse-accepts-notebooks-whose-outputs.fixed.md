<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

REUSE accepts the two notebooks whose outputs print generated Verilog. The Python 3.14 switch executed them again,
and the equation compiler now heads its Verilog with an `SPDX-License-Identifier` line, so REUSE read notebook
08's output as the notebook's own, invalid, licence expression and the security packet failed on `f182e0a91`.
`notebooks/08_equation_to_verilog.ipynb` and `notebooks/27_python_to_proven_silicon.ipynb` join the REUSE
override annotation that already covers files embedding such text.
