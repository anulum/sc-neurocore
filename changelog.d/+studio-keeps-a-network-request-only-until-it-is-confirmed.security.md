<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The Studio page no longer leaves the network of a background job in the storage of the browser after the service has confirmed
the job; it keeps the number of the job. Before, the last network of each workspace and account stayed there, also after
signing out, where the next user of the same browser profile could read it. Saved sessions and projects no longer carry a second
copy of the network for its job either. A copy that an older version left goes when the page next reads that job.
