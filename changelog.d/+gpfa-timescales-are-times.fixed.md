<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`gpfa` and `gpfa_transform` read the timescale `tau` in ms, as `gpfa` returns it. They took it as a number of bins: at
bins of 20 ms the timescale of 40 ms was one of 800 ms, neighbouring bins had the correlation 0.9997 and not 0.88, and
the prior of the trajectories was far too smooth. `gpfa_em` counts `tau` in bins, as before. Its M step solves the
loadings `C` and the offsets `d` together. It set `d` to the mean of the counts, which is right only for trajectories
with the mean 0. The Rust, Julia, Go and Mojo code follows, and `py_gpfa` of the Rust engine starts from the principal
components as Python does, not from random numbers.
