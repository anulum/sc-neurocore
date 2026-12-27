<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The MAT(1), MAT*, resetting-MAT, adaptive non-resetting, sigma-delta and sigma-delta-accumulator models refuse the same
thing in the same way on every backend. A computed state that leaves its range is a `FloatingPointError`. Python and
Rust raised a `ValueError` for it, and Julia a `JuliaError`. A refused state, parameter or input stays a `ValueError`.

A Julia source that does not load is an absent backend, and a direct call says so in an `ImportError`. The question
whether the backend is there ended with a `JuliaError` before. A direct call of a Go or Mojo wrapper without its
library raises an `ImportError` with the reason and the command that builds the library, in place of a `RuntimeError`
that said only that it is unavailable. These wrappers take their arguments by name too and refuse a surplus one, which
they ignored.

Called directly, the Go and Mojo kernels of the MAT(1), sigma-delta and accumulator models returned a result for an
empty batch with a refused configuration, for example a time constant of zero, and the Mojo kernel of the MAT(1) model
accepted a threshold baseline and an increment beyond the range that every other backend checks. Both are refused. The
Mojo wrappers of the sigma-delta and accumulator models laid a two-dimensional input out as one row and ran it; they
refuse it now, as the other backends did.
