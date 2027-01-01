# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Photonic co-design blocker evidence

"""Explicit feasibility blocker evidence for stochastic photonic co-design."""

import numpy as np

from sc_neurocore.bridges import PhotonicCoDesignConfig, StochasticPhotonicCoDesignLoop


def test_codesign_loop_reports_blockers_without_hiding_bad_margins() -> None:
    """A margin and a crosstalk beyond their limits are both named as blockers."""
    adjacency = np.ones((4, 4), dtype=np.float64) - np.eye(4, dtype=np.float64)
    config = PhotonicCoDesignConfig(
        bitstream_length=256,
        min_power_margin_db=100.0,
        max_crosstalk_db=-80.0,
        run_fdtd=False,
    )

    report = StochasticPhotonicCoDesignLoop(config).compile(
        adjacency,
        probabilities=[0.2, 0.4, 0.6, 0.8],
    )

    assert report.feasible is False
    assert any("worst optical margin" in blocker for blocker in report.blockers)
    assert any("worst crosstalk" in blocker for blocker in report.blockers)


def test_a_single_channel_has_no_crosstalk_to_block() -> None:
    """One channel has no neighbour, so the strictest crosstalk limit does not block it."""
    config = PhotonicCoDesignConfig(bitstream_length=1024, max_crosstalk_db=-80.0, run_fdtd=False)

    report = StochasticPhotonicCoDesignLoop(config).compile(np.zeros((1, 1)), probabilities=[0.5])

    assert report.crosstalk["worst_xt_db"] is None
    assert not any("crosstalk" in blocker for blocker in report.blockers)


def test_codesign_loop_flags_density_outside_its_tolerance() -> None:
    """A realised density outside its tolerance blocks the design."""
    # With alpha near one the tolerance is small, and seed 77 begins with a run of ones.
    config = PhotonicCoDesignConfig(
        bitstream_length=256, seed=77, density_alpha=0.999999, run_fdtd=False
    )
    report = StochasticPhotonicCoDesignLoop(config).compile(np.zeros((1, 1)), probabilities=[0.05])
    assert report.bitstreams[0].density_error > report.density_tolerance
    assert report.feasible is False
    assert any("bitstream density outside" in blocker for blocker in report.blockers)


def test_sound_channels_rarely_block_a_design() -> None:
    """Thirty designs of 24 channels at alpha 0.01 have less than one false alarm."""
    probabilities = np.linspace(0.03, 0.97, 24)
    for seed in range(1, 31):
        config = PhotonicCoDesignConfig(bitstream_length=1024, seed=seed, run_fdtd=False)
        report = StochasticPhotonicCoDesignLoop(config).compile(
            np.zeros((24, 24)), probabilities=probabilities
        )
        assert not any("density" in blocker for blocker in report.blockers)


def test_codesign_loop_flags_optical_paths_below_detector_margin() -> None:
    """A path that ends below the detector margin blocks the design."""
    # A densely connected 40-node fabric exhausts the WDM split budget, pushing
    # optical paths below the detector margin.
    n = 40
    adjacency = np.ones((n, n), dtype=np.float64) - np.eye(n, dtype=np.float64)
    config = PhotonicCoDesignConfig(bitstream_length=64, run_fdtd=False)
    report = StochasticPhotonicCoDesignLoop(config).compile(adjacency, probabilities=[0.5] * n)
    assert report.feasible is False
    assert any("below detector margin" in blocker for blocker in report.blockers)


def test_codesign_loop_flags_zero_energy_fdtd_pulse() -> None:
    """A representative pulse without field energy blocks the design."""
    adjacency = np.ones((4, 4), dtype=np.float64) - np.eye(4, dtype=np.float64)
    config = PhotonicCoDesignConfig(bitstream_length=256, run_fdtd=True, fdtd_steps=4)
    # All-zero probabilities encode unmodulated streams, so the representative
    # FDTD pulse carries no field energy.
    report = StochasticPhotonicCoDesignLoop(config).compile(
        adjacency, probabilities=[0.0, 0.0, 0.0, 0.0]
    )
    assert report.feasible is False
    assert any("zero field energy" in blocker for blocker in report.blockers)
