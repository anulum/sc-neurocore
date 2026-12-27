<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A McKean batch whose voltage or recovery leaves the bound of 1e6 ends with a `ValueError` on every backend. The Mojo
kernel checked neither the state nor the parameters and returned a voltage of 9.5e7 for a current of 1e9, and Julia
raised a `FloatingPointError`. The `ImportError` of the Go or Mojo wrapper tells a missing library, a damaged one and
one of other sources apart and names the command that builds it. A Go library of other sources ended the import of its
wrapper, and with it the automatic choice of a backend, with an `AttributeError`.

The SC triangular McKean recurrence takes a Julia that does not start for an absent backend. Where `juliacall` was
installed without a working Julia, the automatic choice of a backend ended with the error of `juliacall`.
