<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A Studio recording job that fails because of the recording, the codec file or the chosen codec
says why: a damaged header, a checksum that does not match, events out of order, samples or
options the codec does not accept, a missing sample rate, a size above the limit. It used to
fail with "Studio job failed." only. The same holds for a stored recording that is not the
admitted one, and for an export of a signed DVS dataset that did not succeed.

`sc-neurocore codec` reports a NumPy file with a damaged header as a JSON error with exit status
1. Some of these headers used to end the command with a traceback.
