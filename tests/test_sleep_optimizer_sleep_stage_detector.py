# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Public behaviour of the stage detector

"""Exercise sample ingestion, spectral classification and reset through the detector."""

from __future__ import annotations

import unittest

import numpy as np

from sc_neurocore.sleep import (
    SleepStage,
    SleepStageDetector,
)
from sc_neurocore.sleep.sleep_stage_detector import (
    EEG_BANDS,
    STAGE_SIGNATURES,
    DetectorConfig,
)
from tests.sleep_optimizer_support import generate_stage_eeg


class TestSleepStageDetector(unittest.TestCase):
    """The EEG sleep-stage detector and its band powers."""

    def test_default_construction(self) -> None:
        """A fresh detector has neither a stage nor a previous spectrum."""
        det = SleepStageDetector()
        self.assertEqual(det.config, DetectorConfig())
        self.assertIsNone(det.detect())
        self.assertIsNone(det.get_band_powers())

    def test_detect_without_enough_samples(self) -> None:
        """Fifty samples leave the detector below its first decision."""
        det = SleepStageDetector(DetectorConfig(min_samples=128))
        for _ in range(50):
            det.add_sample(0.0)
        self.assertIsNone(det.detect())

    def test_add_samples_bulk(self) -> None:
        """A block of 100 samples needs exactly 28 more before the first decision."""
        det = SleepStageDetector()
        signal = np.sin(2 * np.pi * 2 * np.arange(128) / 256)
        det.add_samples(signal[:100])
        det.add_samples(signal[100:127])
        self.assertIsNone(det.detect())
        det.add_sample(float(signal[-1]))
        self.assertEqual(det.detect(), SleepStage.N3)

    def test_detect_wake(self) -> None:
        """The noisy two-tone signal gives a WAKE decision."""
        det = SleepStageDetector(DetectorConfig(sample_rate=256, fft_window=512))
        det.add_samples(generate_stage_eeg(SleepStage.WAKE, n_samples=512))
        result = det.detect()
        self.assertIsNotNone(result)
        self.assertEqual(result, SleepStage.WAKE)

    def test_detect_n3(self) -> None:
        """The noisy slow signal gives an N3 decision."""
        det = SleepStageDetector(DetectorConfig(sample_rate=256, fft_window=512))
        det.add_samples(generate_stage_eeg(SleepStage.N3, n_samples=512))
        result = det.detect()
        self.assertIsNotNone(result)
        self.assertEqual(result, SleepStage.N3)

    def test_band_powers_computed(self) -> None:
        """The 10 Hz and 20 Hz tones dominate the power in the other bands."""
        det = SleepStageDetector(DetectorConfig(sample_rate=256, fft_window=256))
        det.add_samples(generate_stage_eeg(SleepStage.WAKE, n_samples=256))
        det.detect()
        powers = det.get_band_powers()
        assert powers is not None
        for band in ["alpha", "beta", "delta", "theta", "gamma"]:
            self.assertIn(band, powers)
            self.assertGreaterEqual(powers[band], 0.0)

        floor = max(powers["delta"], powers["theta"], powers["gamma"])
        self.assertGreater(min(powers["alpha"], powers["beta"]), floor)

    def test_wake_signature_from_samples(self) -> None:
        """The five tones with WAKE power shares lead to WAKE."""
        det = SleepStageDetector()
        tones = np.sin(2 * np.pi * np.outer([2, 6, 10, 20, 44], np.arange(512) / 256))
        det.add_samples(np.sqrt([0.05, 0.10, 0.35, 0.35, 0.15]) @ tones)
        self.assertEqual(det.detect(), SleepStage.WAKE)

    def test_n3_signature_from_samples(self) -> None:
        """The five tones with N3 power shares lead to N3."""
        det = SleepStageDetector()
        tones = np.sin(2 * np.pi * np.outer([2, 6, 10, 20, 44], np.arange(512) / 256))
        det.add_samples(np.sqrt([0.60, 0.20, 0.10, 0.07, 0.03]) @ tones)
        self.assertEqual(det.detect(), SleepStage.N3)

    def test_seeded_signals_have_the_requested_stages(self) -> None:
        """Check each input used by the session tests without an earlier smoothing vote."""
        for stage in SleepStage:
            for length in (256, 512):
                with self.subTest(stage=stage, length=length):
                    detector = SleepStageDetector(DetectorConfig(fft_window=length))
                    detector.add_samples(generate_stage_eeg(stage, n_samples=length))
                    self.assertEqual(detector.detect(), stage)

    def test_single_transient_and_sustained_change(self) -> None:
        """An isolated change loses until it has two of the three most recent votes."""
        direct = SleepStageDetector(DetectorConfig(fft_window=256, smoothing_window=1))
        smoothed = SleepStageDetector(DetectorConfig(fft_window=256, smoothing_window=3))
        slow, wake = SleepStage.N3, SleepStage.WAKE
        observed = []
        for stage in (slow, slow, slow, wake, slow, wake, wake, slow, slow):
            samples = generate_stage_eeg(stage, n_samples=256)
            direct.add_samples(samples)
            self.assertEqual(direct.detect(), stage)
            for sample in samples:
                smoothed.add_sample(float(sample))
            observed.append(smoothed.detect())
        self.assertEqual(observed, [slow, slow, slow, slow, slow, wake, wake, wake, slow])

    def test_reset(self) -> None:
        """Reset clears the samples, last spectrum and previous majority."""
        det = SleepStageDetector()
        for _ in range(3):
            det.add_samples(generate_stage_eeg(SleepStage.N3))
            self.assertEqual(det.detect(), SleepStage.N3)
        self.assertIsNotNone(det.get_band_powers())
        det.reset()
        self.assertIsNone(det.get_band_powers())
        self.assertIsNone(det.detect())
        det.add_samples(generate_stage_eeg(SleepStage.WAKE))
        self.assertEqual(det.detect(), SleepStage.WAKE)

    def test_stage_signatures_complete(self) -> None:
        """Every stage defines one nonnegative fraction per band summing to unity."""
        self.assertEqual(set(STAGE_SIGNATURES), set(SleepStage))
        for signature in STAGE_SIGNATURES.values():
            self.assertEqual(signature.shape, (len(EEG_BANDS),))
            self.assertTrue(np.all(signature >= 0))
            self.assertAlmostEqual(float(signature.sum()), 1.0)

    def test_eeg_bands_defined(self) -> None:
        """Every expected EEG band is defined."""
        for band in ["delta", "theta", "alpha", "beta", "gamma"]:
            self.assertIn(band, EEG_BANDS)
            low, high = EEG_BANDS[band]
            self.assertLess(low, high)
