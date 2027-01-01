<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A failure inside the native learning library no longer ends the Python, Go or Julia program that called it, for example
when the system can start no worker thread. The call raises an error that names the function, and the object refuses
further calls until it is reset, as it may be half advanced. Steps, resets and readings answer with a status now, so the
library cannot drop one without a word. A batch of spikes with a byte that is neither 0 nor 1 is refused before a rule
moves; such a byte had no defined meaning. The Go and Julia bridges need the library of this version.
