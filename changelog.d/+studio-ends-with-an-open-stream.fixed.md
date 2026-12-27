<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`sc-neurocore studio` ends after Ctrl-C or SIGTERM also when a page holds a live event stream open: a request that is
still open gets five seconds and is then cancelled. Until now the Studio waited for the stream, which lasts as long as
the page is open, and a service manager had to kill it. The Studio service of the self-hosted hub bundle gets the same
grace.
