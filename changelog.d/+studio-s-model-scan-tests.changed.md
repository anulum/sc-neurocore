<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio's model scan tests no longer replace the catalogue list, the simulator or the classifier, nor clear the
scan cache by hand; each test sweeps the whole catalogue with the real simulator at an operating point of its
own, and the cache, its keying and cancellation are observed through the public stop callback.
