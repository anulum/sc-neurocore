<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`DelayLinear.step` delays each sample of a batch by its own inputs. Every sample received the output of the first
one. The gradient reaches earlier inputs and the layers in front, and delays at either end of the range are trained.
A changed batch size, a wrong input shape and an `init_delay` outside `[0, max_delay]` are refused.
`detach_history()` serves truncated backpropagation.
