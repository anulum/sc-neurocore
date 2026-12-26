# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Swarm demonstration

"""The comparison runs in fixed arenas, and the lines show its values."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.experiments.demo_swarm_control import AGENTS, mean_fitness, run_demo
from sc_neurocore.swarm import EnvConfig, SwarmAgent, SwarmEnvironment, SwarmFitness


def test_the_mean_is_that_of_fixed_arenas() -> None:
    """Without a step the score is that of the first positions, whatever the weights are."""
    arenas = [
        SwarmEnvironment(EnvConfig(n_agents=10, agent_config=AGENTS, seed=seed))
        for seed in (1000, 1001, 1002)
    ]
    expected = np.mean([SwarmFitness.composite(arena) for arena in arenas])
    zeros = np.zeros(SwarmAgent(AGENTS).n_weights)
    assert mean_fitness(zeros, steps=0, arenas=3) == pytest.approx(expected)
    assert mean_fitness(zeros + 1.0, steps=0, arenas=3) == pytest.approx(expected)


def test_the_weights_reach_every_agent() -> None:
    """Zero weights drive all agents at half speed along their first heading."""
    arena = SwarmEnvironment(EnvConfig(n_agents=10, agent_config=AGENTS, seed=1000))
    headings = arena.get_headings()
    moves = 5 * 0.5 * AGENTS.max_speed * np.column_stack((np.cos(headings), np.sin(headings)))
    for agent, move in zip(arena.agents, moves, strict=True):
        agent.position = (agent.position + move) % 100.0
    zeros = np.zeros(SwarmAgent(AGENTS).n_weights)
    assert mean_fitness(zeros, steps=5, arenas=1) == pytest.approx(SwarmFitness.composite(arena))


def test_the_demonstration_returns_what_it_prints(capsys: pytest.CaptureFixture[str]) -> None:
    """Every generation has a line, and the last one compares both vectors."""
    result = run_demo(generations=2, population=4, steps=5)
    assert len(result.history) == 2
    assert result.random != result.evolved
    assert capsys.readouterr().out.splitlines() == [
        "4 vectors of 608 weights, 5 steps each",
        f"Generation 1: best score {result.history[0]:.3f}",
        f"Generation 2: best score {result.history[1]:.3f}",
        f"In the same arenas: random {result.random:.3f}, evolved {result.evolved:.3f}",
    ]
