# Sleep

Closed-loop sleep entrainment: circadian rhythm optimisation, protocol library,
session report generation, multi-objective sleep optimisation, and EEG-based stage detection.

## Circadian Optimiser

::: sc_neurocore.sleep.circadian_optimizer

## Protocol Library

::: sc_neurocore.sleep.protocol_library

## Report Generator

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
