<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

New tests hold Studio's storage seed receipt and worker seed staging to their refusals on real sockets,
directories and files: invalid identities, directories and manifests, a received recording whose name or length
differs from its declaration, and a later seed whose transfer breaks after an earlier one was staged, whose file
is closed with the channel. A staging file widened to 0644 by another process of the service identity between its
creation and its privacy check is refused; the change is made with a real `chmod` while the receipt's own `fstat`
is held. A received recording larger than one copy block is staged byte for byte with the seed file mode and
group. The held-call test support can also hold `fstat` and `newfstatat`.
