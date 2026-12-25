<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The Python recording writer now rejects Boolean counts and sample rates
before replacing a file. Earlier versions could write those values into
a header that the reader refused.
The reported codec options also retain their original values if a progress
callback changes the input settings during a recording.
