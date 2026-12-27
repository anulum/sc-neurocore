<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

An evidence bundle of Studio can hold an earlier bundle. When the earlier one held the action evidence of a job, the
export ended with HTTP 500 and said that the evidence was damaged, because the copy was compared with the bundle and
not with the job that made it. A job that a request names more than once is refused with HTTP 422 and its place in the
list; before, the bundle held both copies under the same paths, and the page could download only two of seven files.
