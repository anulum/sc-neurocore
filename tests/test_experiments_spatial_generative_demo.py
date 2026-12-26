# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Planning and generation demonstration

"""Plan, voxels, sound and points follow from their definitions."""

from __future__ import annotations

import json
from contextlib import chdir
from pathlib import Path

import numpy as np
import pytest

from sc_neurocore.experiments.spatial_generative_demo import (
    attended_voxels,
    main,
    plan_distances,
    run_spatial_gen_demo,
)
from sc_neurocore.world_model.predictive_model import PredictiveWorldModel


def test_the_plan_takes_the_nearest_of_ten_actions() -> None:
    """Draw the candidates of both steps here once more and follow the best."""
    np.random.seed(12)
    distances = plan_distances(horizon=2)

    np.random.seed(12)
    model = PredictiveWorldModel(state_dim=4, action_dim=2)
    state, expected = np.full(4, 0.1), [1.6]
    for _ in range(2):
        states = [model.predict_next_state(state, np.random.uniform(0, 1, 2)) for _ in range(10)]
        state = min(states, key=lambda reached: float(np.linalg.norm(reached - 0.9)))
        expected.append(float(np.linalg.norm(state - 0.9)))
    np.testing.assert_allclose(distances, expected)


def test_the_attention_averages_the_occupied_voxels() -> None:
    """Voxels of 1 and 0.5 weigh themselves: (1 + 0.25) / 1.5."""
    voxels = attended_voxels()
    assert np.argwhere(voxels).tolist() == [[4, 4, 4], [4, 4, 5]]
    np.testing.assert_allclose(voxels[4, 4, 4:6], 1.25 / 1.5)


def test_the_demonstration_returns_what_it_prints(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Text, sound and points have the size and the values that they announce."""
    np.random.seed(13)
    result = run_spatial_gen_demo(tmp_path)
    words = result.text.split()
    assert len(words) == 4
    assert set(words) <= {"move", "fire", "detect", "human"}
    times = np.linspace(0.0, 0.1, 4410)
    np.testing.assert_allclose(result.waveform, 0.5 * np.sin(2 * np.pi * 440 * times), atol=1e-9)
    stored = json.loads(result.points.read_text(encoding="utf-8"))
    assert stored["n_points"] == len(stored["intensities"]) == 10
    assert np.array(stored["points"]).shape == (10, 3)
    assert result.goals == {"Lead": ["Navigation_subtask"], "Support": ["Navigation_subtask"]}
    assert capsys.readouterr().out.splitlines() == [
        "[1] Distance to the goal: " + " -> ".join(f"{value:.3f}" for value in result.distances),
        "[2] Voxels after the attention: 0.833 and 0.833",
        f"[3] Text '{result.text}', 4410 samples of sound, points in test_points.json",
        f"[4] Goals of the agents: {result.goals}",
    ]


def test_the_program_creates_its_folder(tmp_path: Path) -> None:
    """The points are in the folder that the option names."""
    main(["--output", str(tmp_path / "new")])
    assert [path.name for path in (tmp_path / "new").iterdir()] == ["test_points.json"]


def test_the_points_go_to_the_current_folder_by_default(tmp_path: Path) -> None:
    """A call without a folder works as it did before the option."""
    with chdir(tmp_path):
        assert (tmp_path / "test_points.json").samefile(run_spatial_gen_demo().points)
