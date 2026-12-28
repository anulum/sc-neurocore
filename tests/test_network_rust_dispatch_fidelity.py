# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - The native network bridge may only run the network it was given

"""The native network dispatch may only take a network it can reproduce.

The Rust runner receives a model name and a neuron count. It therefore builds
default neurons, and a population carrying constructor parameters, independently
derived seeds, or state from an earlier run cannot be reproduced there. Before
this gate, ``backend='auto'`` dispatched such a network anyway: the run returned
results for the defaults while every Python object went on reporting the
caller's parameters.

Every case here fails on that former behaviour. The central one is the
equivalence test — a parameterised network run under ``'auto'`` must land on the
same state as the same network run under ``'python'`` — because that is the
guarantee a caller actually depends on, and it is the one that was broken.

Models that the catalogue does not have (one without a step, one with slots, one
that needs arguments) are in ``test_network_rust_dispatch_probe_edges``, and runs
in which the engine computes spikes in ``test_network_native_run_results``.
"""

from __future__ import annotations

import importlib
import math
from typing import Any

import numpy as np
import pytest

from sc_neurocore.network import (
    Network,
    PoissonInput,
    Population,
    Projection,
    SpikeMonitor,
    StepCurrent,
    TimedArray,
)
from sc_neurocore.network.rust_dispatch import (
    BRIDGE_CONSTRUCTOR_ARGUMENTS,
    network_divergences,
    population_divergence,
    projection_divergences,
)
from sc_neurocore.neurons import models as model_registry
from tests.engine_requirement import require_engine
from tests.network_loop_choice import loop_of_a_run

# A model whose whole state is v: the runner returns voltages only, so a model
# with any other state (AdEx's w) is refused (see TestStateAndIdentity).
MODEL = "SCLapicqueLIFNeuron"
STOCHASTIC_MODEL = "PoissonNeuron"
VECTOR_MODEL = "GLMNeuron"
OVERRIDES = {"v_threshold": 1.5, "v_rest": 0.1}
#: Models whose state is an array, which a population cannot hold.
WITHOUT_A_POPULATION = {"LeakyCompeteFireNeuron", "RallCableNeuron"}


def _network(params: dict[str, Any] | None) -> tuple[Network, Population, Population]:
    """Return a two-population network wired source to target."""
    source = Population(MODEL, 12, params=params, label="src")
    target = Population(MODEL, 12, params=params, label="tgt")
    projection = Projection(source, target, weight=50.0, probability=0.5, seed=7)
    network = Network(source, target, projection, SpikeMonitor(target), seed=3)
    return network, source, target


def _final_voltages(population: Population) -> np.ndarray[Any, Any]:
    """Return every neuron's membrane voltage after a run."""
    return np.array([neuron.v for neuron in population.neurons], dtype=np.float64)


class TestPopulationDivergence:
    """Whether one population is what the bridge builds from its name."""

    def test_a_default_population_is_what_the_bridge_builds(self) -> None:
        """A population built with no parameters matches the bridge's own neurons."""
        assert population_divergence(Population(MODEL, 4)) == ""

    def test_constructor_parameters_are_named(self) -> None:
        """A parameterised population reports the parameters the bridge cannot receive."""
        reason = population_divergence(Population(MODEL, 4, params=dict(OVERRIDES)))
        assert "v_rest" in reason and "v_threshold" in reason
        assert "cannot receive" in reason

    def test_derived_per_neuron_seeds_are_a_divergence(self) -> None:
        """A stochastic population's own streams are not the bridge's single default."""
        reason = population_divergence(Population(STOCHASTIC_MODEL, 4))
        assert "seed" in reason

    def test_a_neuron_changed_in_place_is_a_divergence(self) -> None:
        """The check reads the neurons, so a parameter set after construction counts."""
        population = Population(MODEL, 4)
        assert population_divergence(population) == ""
        population.neurons[2].v_threshold = 3.0
        assert "v_threshold" in population_divergence(population)

    def test_an_empty_population_is_dispatchable(self) -> None:
        """Zero neurons are zero neurons on either side."""
        assert population_divergence(Population(MODEL, 0)) == ""

    def test_a_model_outside_the_registry_cannot_be_built_from_its_name(self) -> None:
        """The bridge resolves a name; a class that no name resolves to is refused."""

        class LocalOnlyNeuron:
            """A model the public registry does not export."""

            def __init__(self) -> None:
                self.v = 0.0

            def step(self, current: float) -> int:
                """Consume one input sample and never spike."""
                self.v += current
                return 0

        reason = population_divergence(Population(LocalOnlyNeuron, 2))
        assert "cannot build from its name alone" in reason

    def test_a_name_that_is_a_file_of_the_catalogue_is_refused(self) -> None:
        """A name that resolves to something uncallable answers no question.

        The catalogue keeps each model in a file with a lower-case name. A class of the
        caller with such a name resolves to the file, which builds no neuron.
        """
        importlib.import_module("sc_neurocore.neurons.models.adex")

        class adex:
            """A model of the caller, named as the file of AdExNeuron."""

            def __init__(self) -> None:
                self.v = 0.0

            def step(self, _current: float) -> int:
                """Never spike."""
                return 0

        assert not callable(model_registry.adex)
        assert "cannot build from its name alone" in population_divergence(Population(adex, 2))

    def test_a_different_constructor_behind_the_same_name_is_refused(self) -> None:
        """A class of the caller with the name of a catalogue model is not that model.

        The constructor is checked before any attribute, so a class without an instance
        dictionary, which has none to compare, is refused as well.
        """

        class SCLapicqueLIFNeuron:
            """A model of another type carrying one of the same attributes."""

            __slots__ = ("v",)

            def __init__(self) -> None:
                self.v = 0.0

            def step(self, _current: float) -> int:
                """Never spike."""
                return 0

        population = Population(SCLapicqueLIFNeuron, 2)
        assert population.model_name == MODEL
        assert "different constructor" in population_divergence(population)

    def test_many_differing_attributes_are_summarised(self) -> None:
        """A long divergence names the first few attributes and counts the rest."""
        population = Population(MODEL, 2)
        for index, name in enumerate(("v", "v_rest", "v_threshold", "tau", "dt")):
            setattr(population.neurons[0], name, float(index) + 0.5)
        reason = population_divergence(population)
        assert "and 1 more" in reason

    def test_an_attribute_only_one_side_carries_is_a_divergence(self) -> None:
        """An attribute the bridge's neuron does not have is still a difference."""
        population = Population(MODEL, 2)
        population.neurons[0].extra_register = 1.0
        assert "extra_register" in population_divergence(population)

    def test_a_comparison_that_raises_counts_as_a_divergence(self) -> None:
        """A value whose equality raises is treated as different, not as an error."""

        class Unequal:
            """A value whose comparison raises rather than answering."""

            def __eq__(self, other: object) -> bool:
                raise RuntimeError("comparison refused")

        population = Population(MODEL, 2)
        population.neurons[1].profile = Unequal()
        assert "carries profile," in population_divergence(population)

    def test_a_nan_parameter_is_a_divergence(self) -> None:
        """A non-finite value never equals itself, so it is never the default."""
        population = Population(MODEL, 2)
        population.neurons[0].v = math.nan
        assert "v" in population_divergence(population)

    def test_a_number_that_passed_through_an_array_still_matches(self) -> None:
        """A parameter is its value, not the scalar type it arrived in."""
        population = Population(MODEL, 2)
        population.neurons[0].v_rest = np.float64(population.neurons[0].v_rest)
        assert population_divergence(population) == ""

    def test_a_number_replaced_by_a_non_number_is_a_divergence(self) -> None:
        """A parameter that stopped being a number is not the default value."""
        population = Population(MODEL, 2)
        population.neurons[0].v_rest = "-65.0"
        assert "v_rest" in population_divergence(population)

    def test_equal_arrays_match_and_a_changed_element_does_not(self) -> None:
        """A model carrying arrays is compared element by element, not by identity.

        GLM holds four arrays and an RNG object. A default population diverges
        on the RNG alone, which is exactly the evidence that the four arrays —
        distinct objects with equal contents — compared as equal. Changing one
        element of one of them adds that array to the reason.
        """
        population = Population(VECTOR_MODEL, 2)
        assert "carries _rng," in population_divergence(population)

        kernel = np.array(population.neurons[0].k, dtype=np.float64)
        kernel[0] += 1.0
        population.neurons[0].k = kernel
        assert "_rng, k," in population_divergence(population)

    def test_an_array_against_a_scalar_is_a_divergence(self) -> None:
        """One side holding an array and the other a scalar is not a match."""
        population = Population(MODEL, 2)
        population.neurons[0].v = np.zeros(3, dtype=np.float64)
        assert "v" in population_divergence(population)

    def test_a_comparison_that_answers_with_a_non_bool_is_a_divergence(self) -> None:
        """Only a plain True settles a comparison; anything else is a difference."""

        class Undecided:
            """A value whose comparison answers with something other than a bool."""

            def __eq__(self, other: object) -> Any:
                return "maybe"

        population = Population(MODEL, 2)
        population.neurons[1].profile = Undecided()
        assert "carries profile," in population_divergence(population)

    def test_an_object_that_compares_equal_is_not_a_divergence(self) -> None:
        """An object that answers a plain True settles as a match."""

        class ProfileName:
            """A value that compares equal to the text it stands for."""

            def __init__(self, text: str) -> None:
                self.text = text

            def __eq__(self, other: object) -> bool:
                return other == self.text

        population = Population(MODEL, 2)
        population.neurons[1].profile = ProfileName(population.neurons[0].profile)
        assert population_divergence(population) == ""
        population.neurons[1].profile = ProfileName("another")
        assert "carries profile," in population_divergence(population)

    @pytest.mark.parametrize(
        ("name", "changed"), [("excited", True), ("excited", 0), ("profile", "extended")]
    )
    def test_flags_and_names_are_compared_by_kind_and_value(
        self, name: str, changed: object
    ) -> None:
        """A string or a boolean is not a number, however it compares, and is compared as itself.

        Parameters
        ----------
        name : str
            An attribute of the model: a flag that is False, or a name.
        changed : object
            Another value for it; 0 equals False but is no flag.
        """
        population = Population(MODEL, 2)
        kept = getattr(population.neurons[1], name)
        setattr(population.neurons[1], name, changed)
        assert f"carries {name}," in population_divergence(population)
        setattr(population.neurons[1], name, kept)
        assert population_divergence(population) == ""


class TestNetworkDivergences:
    """One reason per population the bridge cannot build."""

    def test_a_default_network_reports_nothing(self) -> None:
        """Every population matching the bridge leaves the list empty."""
        _, source, target = _network(None)
        assert network_divergences([source, target]) == []

    def test_one_reason_per_diverging_population(self) -> None:
        """Each population that cannot be reproduced is named separately."""
        _, source, target = _network(dict(OVERRIDES))
        reasons = network_divergences([source, target])
        assert len(reasons) == 2
        assert "'src'" in reasons[0] and "'tgt'" in reasons[1]

    def test_the_bridge_arguments_are_the_documented_pair(self) -> None:
        """The constant states exactly what crosses the boundary."""
        assert BRIDGE_CONSTRUCTOR_ARGUMENTS == ("model_name", "n")


class TestNetworkDispatch:
    """Auto and forced dispatch follow the divergences."""

    def test_a_default_network_still_dispatches_to_rust(self) -> None:
        """The gate must not cost the dispatch it was added to protect."""
        require_engine()
        network, _, _ = _network(None)
        assert loop_of_a_run(network) == "native"

    def test_a_parameterised_network_does_not_dispatch_to_rust(self) -> None:
        """A network the bridge cannot build is not eligible for it."""
        require_engine()
        network, _, _ = _network(dict(OVERRIDES))
        assert loop_of_a_run(network) == "python"

    def test_auto_reproduces_the_python_run_for_a_parameterised_network(self) -> None:
        """The guarantee that was broken: 'auto' must not change the model."""
        expected_network, _, expected_target = _network(dict(OVERRIDES))
        expected_network.run(0.05, dt=0.001, backend="python")

        actual_network, _, actual_target = _network(dict(OVERRIDES))
        actual_network.run(0.05, dt=0.001, backend="auto")

        np.testing.assert_array_equal(
            _final_voltages(actual_target), _final_voltages(expected_target)
        )
        assert actual_target.neurons[0].v_threshold == OVERRIDES["v_threshold"]

    def test_auto_reproduces_the_python_run_for_neurons_changed_in_place(self) -> None:
        """State set on the neurons before a run is part of the model too."""
        results = []
        for backend in ("python", "auto"):
            network, source, target = _network(None)
            for neuron in source.neurons:
                neuron.v = neuron.v_threshold - 0.1
            network.run(0.05, dt=0.001, backend=backend)
            results.append(_final_voltages(target))
        np.testing.assert_array_equal(results[1], results[0])

    def test_a_second_run_does_not_discard_the_state_of_the_first(self) -> None:
        """After a run the neurons have moved, so the bridge can no longer stand in.

        The symmetric quadratic neuron drifts from -1 towards 0 without input:
        ``v = -1 / (1 + 0.01 * steps)``. The second run is refused, and Python continues.
        """
        require_engine()
        population = Population("SCSymmetricQuadraticIFNeuron", 3)
        network = Network(population)
        assert loop_of_a_run(network, 20, backend="rust") == "native"
        np.testing.assert_allclose(population.voltages, -1.0 / 1.2, rtol=1e-12)
        with pytest.raises(NotImplementedError, match="carries v,"):
            network.run(0.02, dt=0.001, backend="rust")
        assert loop_of_a_run(network, 20) == "python"
        np.testing.assert_allclose(population.voltages, -1.0 / 1.4, rtol=1e-12)

    def test_forced_rust_raises_and_names_the_population(self) -> None:
        """A caller who forces the backend is told which population and which values."""
        network, _, _ = _network(dict(OVERRIDES))
        with pytest.raises(NotImplementedError) as excinfo:
            network.run(0.01, dt=0.001, backend="rust")
        message = str(excinfo.value)
        assert "'src'" in message
        assert "v_threshold" in message
        assert "backend='python'" in message


class TestStateAndIdentity:
    """RIGOR review 279: the runner returns voltages only, and one name, two models."""

    def test_a_model_with_state_besides_v_is_refused(self) -> None:
        """NEURO-RUST-DISPATCH-STATE-01: AdEx's w stayed 0 after a native run."""
        reason = population_divergence(Population("AdExNeuron", 3))
        assert "evolves w besides v" in reason
        reason = population_divergence(Population("RulkovMapNeuron", 3))
        assert "evolves" in reason and "x" in reason and "y" in reason

    def test_auto_runs_adex_in_python_and_keeps_w(self) -> None:
        """Auto falls back, so w after 1000 zero-input steps is the Python value."""
        expected = Population("AdExNeuron", 1)
        Network(expected).run(1.0, dt=0.001, backend="python")
        actual = Population("AdExNeuron", 1)
        Network(actual).run(1.0, dt=0.001, backend="auto")
        assert actual.neurons[0].w == expected.neurons[0].w != 0.0

    def test_forced_rust_refuses_adex(self) -> None:
        """A forced run is refused before the runner starts."""
        with pytest.raises(NotImplementedError, match="evolves w"):
            Network(Population("AdExNeuron", 2)).run(0.01, dt=0.001, backend="rust")

    def test_lapicque_names_another_model_in_the_engine(self) -> None:
        """NEURO-RUST-DISPATCH-PROFILE-01: the engine's LapicqueNeuron is the 1907 profile."""
        reason = population_divergence(Population("LapicqueNeuron", 2))
        assert "1907" in reason and "SCLapicqueLIFNeuron" in reason
        assert population_divergence(Population("SCLapicqueLIFNeuron", 2)) == ""

    @pytest.mark.parametrize("backend", ["auto", "python"])
    def test_the_quadratic_neuron_is_the_one_that_python_builds(self, backend: str) -> None:
        """The engine's QuadraticIFNeuron takes steps of 0.05, Python's default steps of 0.01.

        Without input ``v = -1 / (1 + dt * steps)``.

        Parameters
        ----------
        backend : str
            Backend of the run.
        """
        population = Population("QuadraticIFNeuron", 2)
        Network(population).run(3.0, dt=0.001, backend=backend)
        np.testing.assert_allclose(population.voltages, -1.0 / 31.0, rtol=1e-9)

    @pytest.mark.parametrize(
        ("model", "difference", "same"),
        [
            ("QuadraticIFNeuron", "Latham", "SCSymmetricQuadraticIFNeuron"),
            ("PerfectIntegratorNeuron", "Naud", "SCInclusivePerfectIntegratorNeuron"),
            ("TrueNorthNeuron", "threshold of 256", None),
        ],
    )
    def test_a_name_for_two_models_is_refused(
        self, model: str, difference: str, same: str | None
    ) -> None:
        """The refusal says what the engine builds, and which name means Python's model there.

        Parameters
        ----------
        model : str
            A name for one model in Python and another in the engine.
        difference : str
            Part of the refusal.
        same : str | None
            The name for Python's model in the engine, if there is one.
        """
        with pytest.raises(NotImplementedError, match=difference) as refusal:
            Network(Population(model, 2)).run(0.01, dt=0.001, backend="rust")
        if same is not None:
            assert f"use {same}" in str(refusal.value)
            assert population_divergence(Population(same, 2)) == ""

    def test_the_engine_steps_every_accepted_model_as_python_does(self) -> None:
        """Side by side under one drive, both neurons give the same events and voltages.

        The drive has whole numbers, which reach thresholds exactly, and fractions of both signs,
        which do not reach them. The McCulloch-Pitts neuron takes whole counts only.
        """
        runner_class = require_engine().NetworkRunner
        rng = np.random.default_rng(5)
        counts = rng.integers(0, 30, 300).astype(np.float64)
        drive = np.concatenate([counts, rng.normal(0.4, 1.0, 300)])
        compared = set()
        for model in sorted(set(model_registry.__all__) - WITHOUT_A_POPULATION):
            population = Population(model, 1)
            if population_divergence(population):
                continue
            runner = runner_class()
            try:
                index = runner.add_population(model, 1)
            except ValueError:
                continue  # The engine does not know the name.
            compared.add(model)
            for current in counts if model == "McCullochPittsNeuron" else drive:
                spikes = population.step_all(np.array([current]))
                native = runner.step_population(index, np.array([current]))
                assert native["spikes"].tolist() == spikes.tolist(), model
                # Python and Rust may round an exponential differently in the last place.
                np.testing.assert_allclose(
                    native["voltages"], population.voltages, rtol=0.0, atol=1e-12, err_msg=model
                )
        assert compared >= {MODEL, "SCSymmetricQuadraticIFNeuron", "McCullochPittsNeuron"}


def _edge(**options: Any) -> tuple[Network, Population]:
    """Return a one-source, three-target network with weights 0.1, 0.5 and 1.0."""
    source = Population(MODEL, 1, label="src")
    target = Population(MODEL, 3, label="tgt")
    csr = (np.array([0, 3]), np.array([0, 1, 2]), np.array([0.1, 0.5, 1.0]))
    projection = Projection(source, target, 1.0, topology=csr, **options)
    return Network(source, target, projection), target


class TestWhatTheRunnerCannotCarry:
    """RIGOR reviews 267 and 268: stimuli and projection features the runner drops."""

    @pytest.mark.parametrize(
        "stimulus",
        [
            lambda: StepCurrent(10, 40, 2.0),
            lambda: TimedArray(np.full(50, 2.0)),
            lambda: PoissonInput(2, rate_hz=500.0, weight=2.0, seed=1),
        ],
    )
    def test_embedded_stimuli_are_refused(self, stimulus: Any) -> None:
        """NEURO-STIM-FORCED-RUST-01: forced Rust ran as if there were no input."""
        require_engine()
        network = Network(Population(MODEL, 2), stimulus())
        assert loop_of_a_run(network) == "python"
        with pytest.raises(NotImplementedError, match="embedded stimuli"):
            network.run(0.01, dt=0.001, backend="rust")

    @pytest.mark.parametrize(
        ("options", "named"),
        [
            ({"delay": np.array([0.0, 3.0, 1.0])}, "per-synapse delays"),
            ({"weight_threshold": 0.5}, "weight_threshold"),
            ({"plasticity": "stdp"}, "plastic"),
        ],
    )
    def test_projection_features_the_runner_drops_are_refused(
        self, options: dict[str, Any], named: str
    ) -> None:
        """NEURO-PROJ-RUST-DELAY/THRESHOLD/FORCED-STDP-01: each was silently dropped."""
        require_engine()
        network, _ = _edge(**options)
        assert any(named in reason for reason in projection_divergences(network.projections))
        assert loop_of_a_run(network) == "python"
        with pytest.raises(NotImplementedError, match=named):
            network.run(0.01, dt=0.001, backend="rust")

    def test_a_uniform_delay_still_dispatches(self) -> None:
        """The runner takes one uniform delay, so that projection is not refused."""
        require_engine()
        network, _ = _edge(delay=2.0)
        assert projection_divergences(network.projections) == []
        assert loop_of_a_run(network) == "native"


def test_the_threshold_prunes_per_synapse_delays_in_python() -> None:
    """NEURO-PROJ-THRESHOLD-DELAY-01: weights [.1, .5, 1], threshold .5 gave [.1, .5, 1].

    With per-synapse delays the threshold was ignored; the scalar-delay control
    already gave [0, 0, 1]. Both paths now prune the same synapses.
    """
    _, target = _edge()
    source = Population(MODEL, 1)
    csr = (np.array([0, 3]), np.array([0, 1, 2]), np.array([0.1, 0.5, 1.0]))
    delayed = Projection(
        source, target, 1.0, topology=csr, delay=np.array([1.0, 1.0, 1.0]), weight_threshold=0.5
    )
    scalar = Projection(source, target, 1.0, topology=csr, delay=1.0, weight_threshold=0.5)
    spike = np.array([1], dtype=np.int8)
    quiet = np.array([0], dtype=np.int8)
    delayed_out = [delayed.propagate(spike), delayed.propagate(quiet)]
    scalar_out = [scalar.propagate(spike), scalar.propagate(quiet)]
    assert delayed_out[1].tolist() == scalar_out[1].tolist() == [0.0, 0.0, 1.0]
