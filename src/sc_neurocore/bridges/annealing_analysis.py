# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Quantum-annealing analysis and metrics

"""Energy-landscape, embedding, sampling, and TTS analysis."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from sc_neurocore.bridges import annealing_backends as backends
from sc_neurocore.bridges.annealing_models import (
    BackendChoice,
    IsingModel,
    validate_backend_choice,
)
from sc_neurocore.bridges.annealing_validation import finite_real


def _validated_sample(sample: Mapping[int, int], *, spins_only: bool = True) -> dict[int, int]:
    """Validate and copy a spin or binary sample."""
    allowed = {-1, 1} if spins_only else {-1, 0, 1}
    normalized: dict[int, int] = {}
    for index, value in sample.items():
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ValueError("sample indices must be non-negative integers")
        if value not in allowed:
            raise ValueError("sample values are outside the supported domain")
        normalized[index] = value
    return normalized


def _energy_rounding(model: IsingModel) -> float:
    """Return how far apart rounding can put two energies of the same value.

    An energy is a sum of the offset, the biases and the couplings with changing signs. Each
    addition and each decimal weight is off by at most half a unit in the last place.
    """
    terms = [abs(term) for term in (model.offset, *model.h.values(), *model.J.values())]
    return len(terms) * sum(terms) * float(np.finfo(np.float64).eps)


def _state(sample: Mapping[int, int], n_qubits: int) -> int:
    """Return the number whose bits are the spins of ``-1``; a missing spin stands for ``+1``."""
    return sum(1 << index for index, spin in sample.items() if spin == -1 and index < n_qubits)


class EnergyLandscape:
    """Compute energy statistics and spectral gaps for an Ising model.

    Parameters
    ----------
    backend : BackendChoice, default="auto"
        Implementation that computes the energies; "auto" takes the best one that is there.
    random_sample_count : int, default=10000
        Number of spin states that are drawn when a model is too large to visit all of them.
    seed : int, default=42
        Seed of the random numbers, an integer.

    Raises
    ------
    ValueError
        If ``random_sample_count`` is not a positive integer, or ``seed`` is no integer.
    """

    def __init__(
        self,
        *,
        backend: BackendChoice = "auto",
        random_sample_count: int = 10_000,
        seed: int = 42,
    ) -> None:
        self._backend = validate_backend_choice(backend)
        if (
            isinstance(random_sample_count, bool)
            or not isinstance(random_sample_count, int)
            or random_sample_count <= 0
        ):
            raise ValueError("random_sample_count must be a positive integer")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an integer")
        self._random_sample_count = random_sample_count
        self._seed = seed

    def analyze(
        self,
        model: IsingModel,
        samples: Sequence[Mapping[int, int]] | None = None,
    ) -> dict[str, Any]:
        """Analyse exhaustive, supplied, or deterministic random samples.

        Energies that differ by no more than the rounding of their sums belong to one level.

        Parameters
        ----------
        model : IsingModel
            The model, with at least one qubit.
        samples : Sequence[Mapping[int, int]] | None, default=None
            Spin assignments to measure. Without them, every assignment of up to 20 qubits, and a
            random sample of a larger model.

        Returns
        -------
        dict[str, Any]
            The smallest, largest and mean energy with their standard deviation;
            ``n_unique_energies``, the number of levels; ``spectral_gap``, the distance of the two
            lowest levels, or zero when there is one; ``degeneracy``, the number of different
            states found in the lowest level; and ``n_samples``.

        Raises
        ------
        ValueError
            The model is empty, or the samples are none or no spin assignments.
        RuntimeError
            The engine was asked for and is not there, or gave another number of energies.
        """
        if not isinstance(model, IsingModel) or model.n_qubits <= 0:
            raise ValueError("model must be a non-empty IsingModel")
        if samples is None:
            if model.n_qubits <= 20:
                normalized_samples = self._enumerate_all(model.n_qubits)
            else:
                rng = np.random.default_rng(self._seed)
                normalized_samples = [
                    {index: int(rng.choice((-1, 1))) for index in range(model.n_qubits)}
                    for _ in range(self._random_sample_count)
                ]
        else:
            if isinstance(samples, (str, bytes)):
                raise ValueError("samples must be a sequence of spin mappings")
            normalized_samples = [_validated_sample(sample) for sample in samples]
            if not normalized_samples:
                raise ValueError("samples must not be empty")

        use_rust = self._backend == "rust" or (
            self._backend == "auto" and backends.HAS_RUST_QA and len(normalized_samples) > 100
        )
        if use_rust:
            h_indices = list(model.h)
            j_pairs = list(model.J)
            raw_energies = backends.require_rust_batch_energy()(
                h_indices,
                [model.h[index] for index in h_indices],
                [pair[0] for pair in j_pairs],
                [pair[1] for pair in j_pairs],
                [model.J[pair] for pair in j_pairs],
                [
                    [sample.get(index, 1) for index in range(model.n_qubits)]
                    for sample in normalized_samples
                ],
                model.offset,
            )
            energies = [
                finite_real(f"energies[{index}]", value) for index, value in enumerate(raw_energies)
            ]
            if len(energies) != len(normalized_samples):
                raise RuntimeError("native batch backend returned the wrong energy count")
        else:
            energies = [model.energy(sample, backend="python") for sample in normalized_samples]

        ordered = np.sort(np.asarray(energies, dtype=np.float64))
        starts = np.flatnonzero(np.diff(ordered) > _energy_rounding(model)) + 1
        lowest = int(starts[0]) if starts.size else len(energies)
        ground = ordered[lowest - 1]
        return {
            "min_energy": float(ordered[0]),
            "max_energy": max(energies),
            "mean_energy": float(np.mean(energies)),
            "std_energy": float(np.std(energies)),
            "spectral_gap": float(ordered[lowest] - ordered[0]) if starts.size else 0.0,
            "degeneracy": len(
                {
                    _state(sample, model.n_qubits)
                    for sample, energy in zip(normalized_samples, energies, strict=True)
                    if energy <= ground
                }
            ),
            "n_unique_energies": int(starts.size) + 1,
            "n_samples": len(normalized_samples),
        }

    @staticmethod
    def _enumerate_all(n_qubits: int) -> list[dict[int, int]]:
        """Enumerate every configuration for at most 20 qubits."""
        if isinstance(n_qubits, bool) or not isinstance(n_qubits, int) or not 0 <= n_qubits <= 20:
            raise ValueError("n_qubits must be an integer between zero and 20")
        return [
            {index: 1 if (bits >> index) & 1 else -1 for index in range(n_qubits)}
            for bits in range(2**n_qubits)
        ]


class EmbeddingAnalyzer:
    """Estimate logical-to-physical embedding requirements."""

    def analyze(self, model: IsingModel) -> dict[str, Any]:
        """Return graph density, degree, and Pegasus chain estimates."""
        if not isinstance(model, IsingModel) or model.n_qubits <= 0:
            raise ValueError("model must be a non-empty IsingModel")
        size = model.n_qubits
        coupling_count = len(model.J)
        max_possible = size * (size - 1) // 2
        degree = {index: 0 for index in range(size)}
        for first, second in model.J:
            degree[first] += 1
            degree[second] += 1
        max_degree = max(degree.values())
        mean_degree = sum(degree.values()) / size
        chain_length = max(1, math.ceil(max_degree / 15))
        estimated_physical = size * chain_length
        return {
            "n_logical_qubits": size,
            "n_couplers": coupling_count,
            "density": coupling_count / max(max_possible, 1),
            "max_degree": max_degree,
            "mean_degree": float(mean_degree),
            "min_chain_estimate": chain_length,
            "estimated_physical_qubits": estimated_physical,
            "pegasus_compatible": estimated_physical <= 5000,
        }


class SampleAggregator:
    """Deduplicate samples and compute energy-distribution statistics."""

    def aggregate(
        self,
        samples: Sequence[Mapping[int, int]],
        energies: Sequence[float],
        temperature: float = 1.0,
    ) -> dict[str, Any]:
        """Aggregate an aligned sample and energy sequence.

        Parameters
        ----------
        samples : Sequence[Mapping[int, int]]
            Spin or bit patterns, one for each reading.
        energies : Sequence[float]
            The energy of each reading.
        temperature : float, default=1.0
            Temperature of the Boltzmann weights, in units of the energies.

        Returns
        -------
        dict[str, Any]
            The best reading, the energies in numbers and as a histogram, and the numbers of all
            readings and of different patterns. ``success_probability`` is the share of the readings
            that reach the best energy, ``gs_degeneracy`` the number of different patterns in them.

        Raises
        ------
        ValueError
            The sequences do not fit each other, a value is not valid, or the temperature is not
            positive.
        """
        if isinstance(samples, (str, bytes)) or isinstance(energies, (str, bytes)):
            raise ValueError("samples and energies must be sequences")
        if len(samples) != len(energies):
            raise ValueError("samples and energies must have equal lengths")
        if not samples:
            return {"unique_samples": 0, "best": {}, "histogram": {}}
        thermal = finite_real("temperature", temperature)
        if thermal <= 0.0:
            raise ValueError("temperature must be greater than zero")

        normalized_samples = [_validated_sample(sample, spins_only=False) for sample in samples]
        normalized_energies = [
            finite_real(f"energies[{index}]", value) for index, value in enumerate(energies)
        ]
        paired = sorted(zip(normalized_energies, normalized_samples), key=lambda item: item[0])
        best_energy, best_sample = paired[0]
        unique_samples = len({tuple(sorted(sample.items())) for _, sample in paired})

        energy_array = np.asarray(normalized_energies, dtype=np.float64)
        bin_count = max(min(20, len(set(normalized_energies))), 1)
        counts, bin_edges = np.histogram(energy_array, bins=bin_count)
        shifted_weights = np.exp(-(energy_array - min(normalized_energies)) / thermal)
        partition = float(np.sum(shifted_weights))
        ground = [sample for energy, sample in paired if abs(energy - best_energy) < 1e-10]
        return {
            "unique_samples": unique_samples,
            "total_samples": len(normalized_samples),
            "best_sample": best_sample,
            "best_energy": best_energy,
            "mean_energy": float(np.mean(energy_array)),
            "std_energy": float(np.std(energy_array)),
            "boltzmann_avg_energy": float(np.sum(shifted_weights * energy_array) / partition),
            "success_probability": len(ground) / len(normalized_energies),
            "gs_degeneracy": len({tuple(sorted(sample.items())) for sample in ground}),
            "histogram": {
                "counts": counts.tolist(),
                "bin_edges": bin_edges.tolist(),
            },
        }


class TTSAnalyzer:
    """Compute time-to-solution from single-run success probability."""

    def compute(
        self,
        p_success: float,
        t_anneal_us: float,
        p_target: float = 0.99,
    ) -> dict[str, float]:
        """Compute the standard cumulative-success TTS metric."""
        success = finite_real("p_success", p_success)
        target = finite_real("p_target", p_target)
        anneal_time = finite_real("t_anneal_us", t_anneal_us)
        if not 0.0 <= success <= 1.0:
            raise ValueError("p_success must be between zero and one")
        if not 0.0 < target < 1.0:
            raise ValueError("p_target must be strictly between zero and one")
        if anneal_time <= 0.0:
            raise ValueError("t_anneal_us must be greater than zero")
        if success == 0.0:
            return {
                "tts_us": float("inf"),
                "tts_ms": float("inf"),
                "n_runs_needed": float("inf"),
                "p_success": 0.0,
                "p_target": target,
            }
        if success == 1.0:
            return {
                "tts_us": anneal_time,
                "tts_ms": anneal_time / 1000.0,
                "n_runs_needed": 1.0,
                "p_success": 1.0,
                "p_target": target,
            }

        run_count = math.log1p(-target) / math.log1p(-success)
        tts = anneal_time * run_count
        return {
            "tts_us": tts,
            "tts_ms": tts / 1000.0,
            "n_runs_needed": run_count,
            "p_success": success,
            "p_target": target,
        }

    def from_samples(
        self,
        energies: Sequence[float],
        ground_state_energy: float,
        t_anneal_us: float = 20.0,
        tolerance: float = 1e-6,
        p_target: float = 0.99,
    ) -> dict[str, float]:
        """Estimate single-run success from observed energies."""
        if isinstance(energies, (str, bytes)):
            raise ValueError("energies must be a sequence")
        ground = finite_real("ground_state_energy", ground_state_energy)
        threshold = finite_real("tolerance", tolerance)
        if threshold <= 0.0:
            raise ValueError("tolerance must be greater than zero")
        normalized = [
            finite_real(f"energies[{index}]", energy) for index, energy in enumerate(energies)
        ]
        ground_count = sum(1 for energy in normalized if abs(energy - ground) < threshold)
        success = ground_count / len(normalized) if normalized else 0.0
        return self.compute(success, t_anneal_us, p_target)

    def compare_solvers(
        self,
        results: Mapping[str, Mapping[str, Any]],
        ground_state_energy: float,
        tolerance: float = 1e-6,
    ) -> dict[str, dict[str, float]]:
        """Compute comparable TTS rows for named solver outputs."""
        comparison: dict[str, dict[str, float]] = {}
        for name, data in results.items():
            if not isinstance(name, str) or not name:
                raise ValueError("solver names must be non-empty strings")
            raw_energies = data.get("energies")
            if isinstance(raw_energies, (str, bytes)) or not isinstance(raw_energies, Sequence):
                raise ValueError(f"solver {name!r} must provide an energy sequence")
            comparison[name] = self.from_samples(
                raw_energies,
                ground_state_energy,
                t_anneal_us=finite_real("t_anneal_us", data.get("t_anneal_us", 20.0)),
                tolerance=tolerance,
            )
        return comparison
