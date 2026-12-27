<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`phi_star` and `phi_from_spike_trains` compute the integrated information that Barrett and Seth (2011) define: the
information lost at the cut that loses least in relation to the entropy of the parts. They took the cut that loses
most, and only cuts between neighbouring channels. A channel that follows another with a correlation of 0.6 and a
third one of its own gave 0.22 nats; the third can be cut off without a loss, so the value is 0. The order of the
channels does not matter now. Two channels give the same value as before. All `2^(n - 1) - 1` cuts of n channels are
tried, at most 32 channels are taken, and a lag below 1, values that are not finite and channels whose entropy is not
above zero (a variance below 0.0585) are refused. The Rust, Julia, Go and Mojo code follows.
