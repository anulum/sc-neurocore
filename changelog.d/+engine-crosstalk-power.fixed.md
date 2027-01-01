<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
`py_ph_analyze_crosstalk` of the engine weighs the crosstalk of a channel with the power of each neighbour, as
`CrosstalkAnalyzer` in Python does. `osnr_db` was the absolute power of the channel minus a relative crosstalk, so more
power in every channel improved it. A channel without a neighbour now has `None` for both figures, where it had the
crosstalk of one neighbour, and channels that share an id count as neighbours.
