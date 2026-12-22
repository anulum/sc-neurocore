<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

SC-NeuroCore supports Python 3.15 besides 3.14. CI runs the complete test suite on both, and the wheel and release
builds make engine wheels for both on Linux, macOS and Windows. The base package and most extras install from wheels.
On 3.15, `pip` builds `h5py` (extras `studio`, `nir`, `sonata`, `interop-snntorch`, `interop-sinabs`, `full`) and
`numexpr` (extra `neuroml`) from source until they publish wheels for it.
