<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — Sleep stages and session reports
-->

# Sleep

Closed-loop sleep entrainment: circadian rhythm optimisation, protocol library,
session report generation, multi-objective sleep optimisation, and EEG-based stage detection.

## Circadian Optimiser

::: sc_neurocore.sleep.circadian_optimizer

## Protocol Library

::: sc_neurocore.sleep.protocol_library

## Report Generator

The session report counts intervals before calculating durations and
stage percentages. Its efficiency component contributes up to 25 points. It
reaches that maximum at 85% of the session spent outside WAKE. A session
with 50% efficiency earns 14.71 of those points.

Stage agreement contributes up to 40 points, onset time up to 20 and
uninterrupted sleep up to 15. The grade uses the exact sum before rounding
the displayed score. The minimum scores for A, B, C and D are 90, 75, 60
and 40 respectively. A score below 40 receives an F.

Earlier reports could award all 25 points at 0.85% efficiency. Adding
fractions of a minute could also flag an onset of exactly 20 minutes or
a stage share of exactly 70% of the target. Regenerate affected reports
from the recorded samples before comparing scores or grades.

::: sc_neurocore.sleep.report_generator

## Sleep Optimiser

::: sc_neurocore.sleep.sleep_optimizer

## Sleep Stage Detector

The detector compares the shares of five frequency bands with one signature per stage.

*Correction, 26 December 2026.* In releases up to 4.3.0 the detector took the mean over the
frequencies of a band in place of the sum, so a wide band such as gamma counted for much
less than its signature says. For signals with exactly the shares of a signature it found
944 of 1500 stages; with the sum it finds 1255. The rest lies between stages with similar
signatures. Reports from an earlier release may name other stages for the same recording.

::: sc_neurocore.sleep.sleep_stage_detector
