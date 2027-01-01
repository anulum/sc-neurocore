<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`CSVCallback` writes every metric. It took the columns from the first row, so a metric that came later was dropped
without a word, and a row without one of them ended `close` with a `KeyError` before the file was complete. Names with
commas or quotation marks are quoted.
