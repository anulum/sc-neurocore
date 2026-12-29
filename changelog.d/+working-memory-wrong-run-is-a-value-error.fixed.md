<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`run_sc_compte_wm_network` refuses a wrong duration, statistics window or stimulus with the same `ValueError` for every
backend and before it starts a tool. Before, Rust, Julia and Go reported it as an unavailable backend. The modes
`structured_ei`, `modulated` and `allow_recurrent_autapses` of `SCCompteWMNetworkSpec` take only `True` or `False`; a
number such as 2 was a mode for Python and an error for Mojo.
