<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The Mojo kernel of `CorticalColumn` compiles with the pinned Mojo 1.0.0 and gives the results of SciPy; it was written
for an older Mojo and never compiled, so `backend="mojo"` was refused on every host. A backend that the host does not
have is refused with its cause, and for Go and Mojo with the command that builds the library. A column that SciPy
computes no longer starts Julia when it is built. A native backend named for a column without stacked matrices, which
SciPy computes, gives a `RuntimeWarning`; it used to be silent.
