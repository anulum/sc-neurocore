<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A Benda-Herz or SC stochastic rate adaptation batch whose adaptation or phase leaves the range of the model ends with a
`ValueError` on the Python, Julia, Go and Mojo backends, as Python did before. The Julia, Go and Mojo kernels of the
Benda-Herz model and the Mojo kernel of the stochastic one returned a trace after a stage of the Runge-Kutta step below
zero. The Mojo kernel of the Benda-Herz model reported one event where more than one belongs into a step. The Julia and
Go lanes of the stochastic model kept the old state without a word. The other refusals of the Julia and Mojo lanes were
a `FloatingPointError`. The Mojo lane of the stochastic model no longer rounds the probability of a tiny hazard to zero.

The wrappers of both models refuse a table and a value that is not finite, and those of the stochastic model traces of
different lengths, which the Mojo wrapper read beyond their end. The `ImportError` of a Go or Mojo wrapper tells a
missing library, a damaged one and one of other sources apart and names the command that builds it. A Go library of
other sources ended the import of its wrapper, and with it the automatic choice of a backend, with an `AttributeError`.
