<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`SSGFEngine.get_audio_mapping()` gives `binaural_hz` as the mean turning rate of the second oscillator in hertz. Before,
the change of its phase over a whole cycle was divided by the time of a single integration step and not converted to
hertz, so the default settings gave the upper limit of 40.0 in every step. The range of 0.5 to 40 Hz is unchanged.
