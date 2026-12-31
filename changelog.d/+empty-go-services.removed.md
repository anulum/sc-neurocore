<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The folder `accel/go/services` no longer holds 74 Go files whose 771 functions had no body, nor the 72 Python packages
that only marked their folders. Nothing called them, and a name such as `ApiSimulate` suggested a Go implementation that
did not exist. The Go code that computes something is unchanged, among it the router of address events, the readers of
recordings and the neuron models.
