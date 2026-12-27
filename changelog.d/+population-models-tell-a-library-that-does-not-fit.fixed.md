<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A Go or Mojo library of the Wilson-Cowan, Jansen-Rit, Wong-Wang or MPR population model that was built from other
sources is an absent backend. It ended the import of its wrapper, and with it the automatic choice of a backend, with
an `AttributeError`. The `ImportError` of the wrapper tells a missing library, a damaged one and one of other sources
apart, and its command builds the Mojo libraries for the processors the loader expects. The Go kernels count their
steps in 32 bits: a longer drive of the Jansen-Rit and Wong-Wang models reached them as another number and is refused
now, and Wilson-Cowan refuses it before it copies the drive. The Mojo kernels of three of the models read the count as
64 bits and receive 64 bits now.
