# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Spatial Generative Demo

"""Plan, attend to a voxel grid and generate text, sound and points.

A planner searches actions in a linear world model, a transformer block works on a voxel
grid, three generators write their formats, and two agents take a mission. The text is
drawn at random from its vocabulary; no language model takes part.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from sc_neurocore.core.orchestrator import CognitiveOrchestrator
from sc_neurocore.ensembles.orchestrator import EnsembleOrchestrator
from sc_neurocore.generative.audio_synthesis import SCAudioSynthesizer
from sc_neurocore.generative.text_gen import SCTextGenerator
from sc_neurocore.generative.three_d_gen import SC3DGenerator
from sc_neurocore.spatial.representations import VoxelGrid
from sc_neurocore.spatial.transformer_3d import SpatialTransformer3D
from sc_neurocore.world_model.planner import SCPlanner
from sc_neurocore.world_model.predictive_model import PredictiveWorldModel

Array = NDArray[np.float64]


@dataclass(frozen=True)
class SpatialDemoResult:
    """Results of the four parts.

    Attributes
    ----------
    distances : Array
        Distance to the goal at the start and after each planned action.
    voxels : Array
        Voxel grid after the attention.
    text : str
        Four random words of the vocabulary.
    waveform : Array
        A tenth of a second of a tone at 440 Hz.
    points : Path
        File with ten random points.
    goals : dict[str, list[str]]
        Goals of each agent.
    """

    distances: Array
    voxels: Array
    text: str
    waveform: Array
    points: Path
    goals: dict[str, list[str]]


def plan_distances(horizon: int = 3) -> Array:
    """Plan towards a goal and follow the plan in the model.

    Parameters
    ----------
    horizon : int, default=3
        Actions to plan.

    Returns
    -------
    Array
        Distance to the goal before the first and after each action.
    """
    model = PredictiveWorldModel(state_dim=4, action_dim=2)
    state, goal = np.full(4, 0.1), np.full(4, 0.9)
    distances = [np.linalg.norm(state - goal)]
    for action in SCPlanner(model).plan_sequence(state, goal, horizon=horizon):
        state = model.predict_next_state(state, action)
        distances.append(np.linalg.norm(state - goal))
    return np.array(distances)


def attended_voxels() -> Array:
    """Put two voxels into an empty grid and apply the attention.

    Returns
    -------
    Array
        Grid of 8 x 8 x 8 values. Each occupied voxel holds the mean of both, weighted by
        their size; the empty ones stay empty.
    """
    grid = VoxelGrid(resolution=8)
    grid.set_voxel(4, 4, 4, 1.0)
    grid.set_voxel(4, 4, 5, 0.5)
    return np.asarray(SpatialTransformer3D(resolution=8, dim_k=4).forward(grid.data))


def run_spatial_gen_demo(folder: Path = Path()) -> SpatialDemoResult:
    """Run the four parts and print their results.

    Parameters
    ----------
    folder : Path, default=Path()
        Existing folder for the file with the points, by default the current one.

    Returns
    -------
    SpatialDemoResult
        What the lines show.
    """
    distances = plan_distances()
    print("[1] Distance to the goal: " + " -> ".join(f"{value:.3f}" for value in distances))

    voxels = attended_voxels()
    print(f"[2] Voxels after the attention: {voxels[4, 4, 4]:.3f} and {voxels[4, 4, 5]:.3f}")

    text = SCTextGenerator(vocab=["move", "fire", "detect", "human"]).generate_sequence(4)
    waveform = SCAudioSynthesizer().synthesize_tone(440.0, duration_ms=100, probability=0.5)
    points = folder / "test_points.json"
    SC3DGenerator().export_point_cloud_json(np.random.rand(10, 3), np.random.rand(10), str(points))
    print(f"[3] Text {text!r}, {waveform.size} samples of sound, points in {points.name}")

    ensemble = EnsembleOrchestrator()
    for name in ("Lead", "Support"):
        ensemble.add_agent(name, CognitiveOrchestrator())
    ensemble.coordinated_mission("Navigation")
    goals = {name: agent.active_goals for name, agent in ensemble.agents.items()}
    print(f"[4] Goals of the agents: {goals}")
    return SpatialDemoResult(distances, voxels, text, waveform, points, goals)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the demonstration in a folder of the reader's choice.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Command-line arguments without the program name. By default those of the process.
    """
    parser = argparse.ArgumentParser(description="Plan, attend and generate.")
    parser.add_argument("--output", type=Path, default=Path(), help="folder for the points")
    arguments = parser.parse_args(argv)
    arguments.output.mkdir(parents=True, exist_ok=True)
    run_spatial_gen_demo(arguments.output)


if __name__ == "__main__":
    main()
