<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio refuses a benchmark contribution whose `speedup_over_python` is not a number, or that holds NaN or infinity.
Before, it stored such a contribution, and every later request for the leaderboard ended in an internal error. A row of
this kind in an existing store is left out of the leaderboard.
