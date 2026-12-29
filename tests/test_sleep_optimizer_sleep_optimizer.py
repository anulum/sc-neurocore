# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Sleep optimiser sessions and their detected stages

"""Check each tick against the samples and the public session state."""

from __future__ import annotations

import unittest

from sc_neurocore.sleep import (
    SleepOptimizer,
    SleepOptimizerConfig,
    SleepStage,
)
from sc_neurocore.sleep.protocol_library import StageAudioParams
from tests.sleep_optimizer_support import generate_stage_eeg


class TestSleepOptimizer(unittest.TestCase):
    """The sleep optimiser's sessions, ticks, audio parameters and stage durations."""

    def setUp(self) -> None:
        """Create the shared optimiser configuration."""
        self.cfg = SleepOptimizerConfig(sample_rate=256, fft_window=256, stage_check_interval=256)

    def test_start(self) -> None:
        """Starting a session activates the selected protocol with no pending samples."""
        opt = SleepOptimizer("insomnia_relief", config=self.cfg)
        self.assertFalse(opt.get_state()["active"])
        opt.start_session()
        state = opt.get_state()
        self.assertTrue(state["active"])
        self.assertEqual(state["protocol"], "insomnia_relief")
        self.assertEqual((state["sample_count"], state["tick_count"]), (0, 0))
        self.assertEqual(state["elapsed_min"], 0.0)
        self.assertIsNone(state["current_stage"])
        self.assertIsNone(state["target_stage"])
        self.assertEqual(opt.get_history(), [])
        self.assertIsNone(opt.check_and_adapt())

    def test_restart_forgets_the_previous_vote_and_partial_interval(self) -> None:
        """A new recording waits for its own interval and starts a new vote."""
        opt = SleepOptimizer("insomnia_relief", config=self.cfg)
        opt.start_session()
        for _ in range(3):
            opt.add_samples(generate_stage_eeg(SleepStage.N3, n_samples=256))
            tick = opt.check_and_adapt()
            assert tick is not None
            self.assertEqual(tick.current_stage, SleepStage.N3)
        opt.add_sample(1.0)
        prior = opt.stop_session()
        opt.start_session()
        samples = generate_stage_eeg(SleepStage.WAKE, n_samples=256)
        opt.add_samples(samples[:-1])
        self.assertIsNone(opt.check_and_adapt())
        opt.add_sample(float(samples[-1]))
        first = opt.check_and_adapt()
        assert first is not None
        self.assertEqual((first.tick, first.current_stage), (1, SleepStage.WAKE))
        self.assertEqual(opt.get_history(), [first])
        self.assertEqual(len(prior), 3)
        self.assertEqual(opt.get_state()["sample_count"], 256)

    def test_protocol_from_string(self) -> None:
        """Selecting a protocol by name carries its name into the active recording."""
        opt = SleepOptimizer("deep_sleep_boost", config=self.cfg)
        opt.start_session()
        self.assertEqual(opt.protocol.name, "deep_sleep_boost")

    def test_check_none_without_samples(self) -> None:
        """One sample cannot fill a 256-sample interval."""
        opt = SleepOptimizer("insomnia_relief", config=self.cfg)
        opt.start_session()
        opt.add_sample(0.1)
        self.assertIsNone(opt.check_and_adapt())

    def test_check_with_samples(self) -> None:
        """With enough samples a check returns a tick."""
        opt = SleepOptimizer("insomnia_relief", config=self.cfg)
        opt.start_session()
        opt.add_samples(generate_stage_eeg(SleepStage.N2, n_samples=256))
        result = opt.check_and_adapt()
        assert result is not None
        self.assertEqual((result.tick, result.current_stage), (1, SleepStage.N2))
        self.assertIsNone(opt.check_and_adapt())

    def test_tick_increments(self) -> None:
        """Three checks give tick 3."""
        opt = SleepOptimizer("insomnia_relief", config=self.cfg)
        opt.start_session()
        for i in range(3):
            opt.add_samples(generate_stage_eeg(SleepStage.N2, n_samples=256, seed=i))
            r = opt.check_and_adapt()
        assert r is not None
        self.assertEqual(r.tick, 3)

    def test_audio_params(self) -> None:
        """A tick carries stage audio parameters with a positive binaural frequency."""
        opt = SleepOptimizer("insomnia_relief", config=self.cfg)
        opt.start_session()
        opt.add_samples(generate_stage_eeg(SleepStage.N2, n_samples=256))
        r = opt.check_and_adapt()
        assert r is not None
        self.assertIsInstance(r.audio_params, StageAudioParams)
        self.assertEqual(r.audio_params, opt.protocol.get_audio_for_stage(SleepStage.N2))
        self.assertGreater(r.audio_params.binaural_hz, 0)

    def test_stage_durations(self) -> None:
        """Five one-second N3 intervals contribute five seconds to that stage alone."""
        opt = SleepOptimizer("insomnia_relief", config=self.cfg)
        opt.start_session()
        for i in range(5):
            opt.add_samples(generate_stage_eeg(SleepStage.N3, n_samples=256, seed=i))
            opt.check_and_adapt()
        durations = opt.get_stage_durations()
        self.assertAlmostEqual(durations[SleepStage.N3], 5 / 60)
        self.assertAlmostEqual(sum(durations.values()), 5 / 60)

    def test_history(self) -> None:
        """Three checks leave three ticks in the history."""
        opt = SleepOptimizer("deep_sleep_boost", config=self.cfg)
        opt.start_session()
        for i in range(3):
            opt.add_samples(generate_stage_eeg(SleepStage.N3, n_samples=256, seed=i))
            opt.check_and_adapt()
        history = opt.get_history()
        self.assertEqual([entry.tick for entry in history], [1, 2, 3])
        history.clear()
        self.assertEqual(len(opt.get_history()), 3)

    def test_hypnogram(self) -> None:
        """The hypnogram keeps the stage of every interval in order."""
        opt = SleepOptimizer("insomnia_relief", config=self.cfg)
        opt.start_session()
        for i in range(5):
            opt.add_samples(generate_stage_eeg(SleepStage.N2, n_samples=256, seed=i))
            opt.check_and_adapt()
        self.assertEqual(opt.get_hypnogram(), [int(SleepStage.N2)] * 5)

    def test_stop(self) -> None:
        """Stopping a session returns its history list."""
        opt = SleepOptimizer("insomnia_relief", config=self.cfg)
        opt.start_session()
        opt.add_samples(generate_stage_eeg(SleepStage.N2, n_samples=256))
        tick = opt.check_and_adapt()
        assert tick is not None
        result = opt.stop_session()
        self.assertEqual(result, [tick])
        opt.add_sample(5.0)
        opt.add_samples(generate_stage_eeg(SleepStage.WAKE, n_samples=256))
        self.assertIsNone(opt.check_and_adapt())
        self.assertEqual(opt.get_state()["sample_count"], 256)
        self.assertFalse(opt.get_state()["active"])
        self.assertEqual(opt.get_history(), result)

    def test_state(self) -> None:
        """The state dictionary names the protocol."""
        opt = SleepOptimizer("insomnia_relief", config=self.cfg)
        opt.start_session()
        opt.add_samples(generate_stage_eeg(SleepStage.REM, n_samples=256))
        opt.check_and_adapt()
        s = opt.get_state()
        self.assertEqual(s["protocol"], "insomnia_relief")
        self.assertEqual(s["current_stage"], "REM")
        self.assertEqual(s["tick_count"], 1)
        self.assertAlmostEqual(s["elapsed_min"], 1 / 60)

    def test_tick_has_current_stage(self) -> None:
        """The first N2 signal need not agree with the initial target."""
        opt = SleepOptimizer("insomnia_relief", config=self.cfg)
        opt.start_session()
        opt.add_samples(generate_stage_eeg(SleepStage.N2, n_samples=256))
        tick = opt.check_and_adapt()
        assert tick is not None
        self.assertEqual(tick.current_stage, SleepStage.N2)
        self.assertEqual(tick.target_stage, SleepStage.WAKE)
        self.assertFalse(tick.stage_match)
