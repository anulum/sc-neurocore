<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The Go and Mojo wrappers of the energy-based LIF, normalised energy LIF, Brunel-Wang, Compte and Amari models raise an
`ImportError` with the build command when their library is missing, damaged or built from other sources; a direct call
raised a `RuntimeError` that named no command. They check the shape, length and values of every input trace before the
kernel reads it. The Brunel-Wang and Compte wrappers read beyond the end of a trace that was shorter than the first one,
and the Amari wrappers read 32-bit or non-contiguous input as if it were contiguous doubles. An argument too many is a
`TypeError`; all but the Amari wrappers ignored it. Called directly, the Brunel-Wang and Compte wrappers raise a
`ValueError` for a refused configuration, where they raised a `FloatingPointError` with a status number.

The Compte batch refuses an event that is a fraction; it was cut off to zero, and the batch ran without the event. The
Brunel-Wang and Compte batches refuse a negative `ref_remaining` also without steps, where the Python lane returned it
as the final state. The Julia kernel of the normalised energy model refuses a transition that leaves the range of the
model; it returned a trace with an event of -1. A computed state out of range is a `FloatingPointError` on every lane of
the five models; the Rust lane raised a `ValueError` in the Brunel-Wang, Compte and Amari batches, and so did the Python
lane in the last two. The Julia lane raised a `JuliaError`, except in the normalised energy model.
