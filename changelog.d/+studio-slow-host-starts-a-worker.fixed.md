<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio no longer fails sound work on a host that is slow to start a process. The guard of a job's worker had three
seconds to start on every host; it has ten times as long now as the worker itself needed, and never less than three
seconds. A worker that still cannot start in time ends its job with a reason of its own, “The host of the service was
too busy to start this work in time. Nothing was computed; try again.”, in place of “Studio job failed.”. A route that
waits for its job answers HTTP 503 with the code `studio_host_too_busy` then, also the import of a NIR file, which
blamed the file.
