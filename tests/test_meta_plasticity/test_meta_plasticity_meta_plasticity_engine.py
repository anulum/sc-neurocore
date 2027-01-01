# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestMetaPlasticityEngine from former test_meta_plasticity.py

"""Focused suite: TestMetaPlasticityEngine from former test_meta_plasticity.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sc_neurocore.meta_plasticity.meta_plasticity import (
    EngineConfig,
    MetaPlasticityEngine,
    PlasticityRuleSet,
    RuleEvolver,
)
from tests.studio_linked_installation import linked_installation, run_in_installation


class TestMetaPlasticityEngine:
    """Steps, control and evolution of the meta-plasticity engine."""

    def test_single_step(self) -> None:
        """One step reports step one."""
        engine = MetaPlasticityEngine()
        result = engine.step({"novelty": 0.5, "surprise": 0.1, "gci": 0.7})
        assert result["step"] == 1

    def test_meta_control_fires(self) -> None:
        """Meta-control changes the rules."""
        cfg = EngineConfig(meta_interval=5, evolve_interval=1000)
        engine = MetaPlasticityEngine(config=cfg)
        for i in range(10):
            engine.step({"novelty": 0.9, "surprise": 0.5, "gci": 0.5})
        assert engine.rule_changes > 0

    def test_evolution_fires(self) -> None:
        """Evolution advances a generation."""
        cfg = EngineConfig(meta_interval=10, evolve_interval=5, enable_evolution=True)
        engine = MetaPlasticityEngine(config=cfg)
        for i in range(10):
            engine.step({"novelty": 0.5, "surprise": 0.1, "gci": 0.8, "gci_std": 0.02})
        assert engine.evolver.generation > 0

    def test_performance_log(self) -> None:
        """Each step is logged with its STDP rate."""
        engine = MetaPlasticityEngine()
        for _ in range(5):
            engine.step({"novelty": 0.5})
        assert len(engine.performance_log) == 5
        assert "stdp_lr" in engine.performance_log[0]

    def test_status(self) -> None:
        """The status reports steps, rule changes and dopamine."""
        engine = MetaPlasticityEngine()
        engine.step({"novelty": 0.5})
        st = engine.status()
        assert "step" in st
        assert "rule_changes" in st
        assert "neuromod_dopamine" in st

    def test_neuromodulation_changes_lr(self) -> None:
        """Neuromodulation changes the STDP learning rate."""
        cfg = EngineConfig(meta_interval=1, evolve_interval=10000, enable_neuromodulation=True)
        engine = MetaPlasticityEngine(config=cfg)
        initial_lr = engine.rules.stdp.lr
        for _ in range(100):
            engine.step({"novelty": 0.9, "surprise": 0.9, "gci": 0.3})
        # LR should have been modulated
        assert engine.rules.stdp.lr != initial_lr

    def test_tone_scales_the_rules_and_leaves_them(self) -> None:
        """A thousand quiet steps halve the learning rate once, not at each step."""
        engine = MetaPlasticityEngine(
            config=EngineConfig(meta_interval=10**6, evolve_interval=10**6)
        )
        for _ in range(1000):
            entry = engine.step({"novelty": 0.5, "surprise": 0.0, "gci": 0.5})["current_rules"]
        assert engine.rules.stdp.lr == 0.01
        assert entry["stdp_lr"] == engine.status()["current_stdp_lr"] == 0.005
        assert entry["stdp_tau_plus"] == pytest.approx(24.0)
        assert engine.effective_stdp().tau_minus == pytest.approx(24.0)
        engine.config.enable_neuromodulation = False
        assert engine.effective_stdp() == engine.rules.stdp

    def test_the_gain_follows_the_rate(self) -> None:
        """A silent network gets a higher gain."""
        engine = MetaPlasticityEngine()
        gains = [
            engine.step({"mean_rate_hz": 0.0})["current_rules"]["homeostatic_gain"] for _ in "ab"
        ]
        assert gains == pytest.approx([1.005, 1.01])

    def test_every_rule_set_is_judged_by_its_own_turn(self) -> None:
        """Evolution finds the learning rate with which the network fires at its target."""
        engine = MetaPlasticityEngine(
            config=EngineConfig(
                meta_interval=10**6, evolve_interval=4, enable_neuromodulation=False
            ),
            evolver=RuleEvolver(mutation_rate=0.5, mutation_scale=0.3),
        )
        tried = []
        for _ in range(4 * 8 * 40):
            lr, member = engine.rules.stdp.lr, engine.rules
            rate = member.homeostatic.target_rate_hz + 1000.0 * abs(lr - 0.03)
            engine.step({"gci": 0.5, "surprise": 0.1, "mean_rate_hz": rate})
            if engine.rules is not member:
                tried.append(member)
                wanted = 0.5 - 0.03 - 0.2 * min(100.0 * abs(lr - 0.03), 1.0)
                assert member.fitness == pytest.approx(wanted)
        assert len(tried) == engine.evolution_events == 8 * 40
        assert engine.evolver.generation > 30
        best = engine.adopt_best()
        assert engine.rules is best
        assert abs(best.stdp.lr - 0.03) < 0.002

    def test_rules_of_the_caller_take_part(self) -> None:
        """The first turn belongs to the given rules, which then compete with the population."""
        rules = PlasticityRuleSet()
        rules.stdp.lr = 0.05
        engine = MetaPlasticityEngine(config=EngineConfig(evolve_interval=2), rules=rules)
        evolved = [
            engine.step({"gci": 0.9 if engine.rules.stdp.lr == 0.05 else 0.1})["evolved"]
            for _ in range(4)
        ]
        assert evolved == [False, False, False, True]  # the other seven sets are equal
        assert engine.evolver.best.stdp.lr == 0.05
        assert engine.evolver.best.fitness == pytest.approx(0.9)

    def test_a_generation_of_elites_keeps_its_best_active(self) -> None:
        """Without children there is nothing left to try."""
        engine = MetaPlasticityEngine(
            config=EngineConfig(evolve_interval=1),
            evolver=RuleEvolver(population_size=4, elite_count=4),
        )
        assert engine.step({})["evolved"]
        assert engine.rules is engine.evolver.best

    def test_the_engine_steps_without_the_learning_bridge(self, tmp_path: Path) -> None:
        """An installation without the bridge to the native rules gives the same step.

        Parameters
        ----------
        tmp_path : Path
            Folder of the test, for an installation without the bridge.
        """
        source = linked_installation(
            tmp_path, real_files=[], withheld=["_native/learning_bridge.py"]
        )
        answer = run_in_installation(
            source,
            "import json\n"
            "from sc_neurocore.meta_plasticity.meta_plasticity import MetaPlasticityEngine\n"
            "step = MetaPlasticityEngine().step({'novelty': 0.5, 'surprise': 0.1, 'gci': 0.7})\n"
            "print(json.dumps(step, default=str))",
        )
        here = MetaPlasticityEngine().step({"novelty": 0.5, "surprise": 0.1, "gci": 0.7})
        assert answer == json.loads(json.dumps(here, default=str))
