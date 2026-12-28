<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio's workspace lock tests start each third-party lock holder in a `with` block, so its output pipe is
closed and no unclosed-file warning is left for a later test. The test of two clients saving one new workspace
now asserts that both saves were sent and that neither finished while the workspace was held, instead of only
waiting, and its description states exactly that.
