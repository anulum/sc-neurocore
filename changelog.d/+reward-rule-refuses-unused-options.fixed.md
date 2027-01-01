<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`RewardModulatedSTDPSynapse` refuses a `window_size` or an `ltd_ratio` other than the default. The rule never read
them, so a changed value had no effect; `anti_hebbian_scale` sets the size of a depression.
