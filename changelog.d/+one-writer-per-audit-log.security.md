<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio processes that write to one audit log keep its chain whole. Without an identity store nothing stopped a second
Studio on the same log, and the storage service can be configured with it as well; their events then named the same
predecessor. A lock beside the log, which only its account can open, now lets one process write at a time. Studio must
be allowed to write to the folder of the log for that; a writable log file in a read-only folder is refused. An event is
refused when others hold the log for more than ten seconds or when the lock cannot be written; the status and the log of
the server name the reason. Only requests that are recorded wait: decisions no longer run on the event loop, and the
health check needs no worker thread.
