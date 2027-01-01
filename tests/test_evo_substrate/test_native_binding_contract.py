# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Python contracts for the compiled evolution library

"""Exercise the default extension in pytest or the exact Cargo library under LLVM."""

from __future__ import annotations

import ctypes
import importlib.util
import json
import math
from pathlib import Path
import sys
from types import ModuleType
import unittest

import numpy as np

CONFIG = Path(__file__).resolve().parents[1] / "fixtures/evo_substrate/industrial.json"


def load_library(path: Path) -> ModuleType:
    """Load the extension built for this measurement directly from the given file."""
    spec = importlib.util.spec_from_file_location("evo_substrate_core", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load evolution library from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class NativeEvolution(unittest.TestCase):
    """Use the same public Python methods in an installation and in the coverage job."""

    def test_crossover_returns_independent_storage(self) -> None:
        """The chosen parent varies by gene and the child must own the result."""
        left = np.array([-2.0, 4.0, 7.0])
        right = np.array([6.0, 5.0, 9.0])
        mask = np.array([0, 1, 0], dtype=np.uint8)
        result = core.py_crossover_uniform(left, right, mask)
        np.testing.assert_array_equal(result, [6.0, 4.0, 9.0])
        result[:] = 11.0
        np.testing.assert_array_equal(left, [-2.0, 4.0, 7.0])
        np.testing.assert_array_equal(right, [6.0, 5.0, 9.0])

    def test_mutation_keeps_input_and_unselected_genes(self) -> None:
        """Positive and negative noise use the absolute gene magnitude plus epsilon."""
        values = np.array([-2.0, 4.0, 0.0])
        result = core.py_point_mutation(
            values, np.array([1, 0, 1], dtype=np.uint8), np.array([0.5, 9.0, -2.0])
        )
        np.testing.assert_allclose(result, [-1.0 + 5e-9, 4.0, -2e-8], rtol=0, atol=1e-15)
        np.testing.assert_array_equal(values, [-2.0, 4.0, 0.0])

    def test_incompatible_coordinates_are_refused(self) -> None:
        """Reject a short parent, mask or noise vector before computing a partial child."""
        values = np.array([1.0, -2.0])
        mask = np.array([0, 1], dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "genome length mismatch"):
            core.py_genomic_distance(values, values[:1])
        with self.assertRaisesRegex(ValueError, "length mismatch among a, b, mask"):
            core.py_crossover_uniform(values, values[:1], mask)
        with self.assertRaisesRegex(ValueError, "length mismatch among a, b, mask"):
            core.py_crossover_uniform(values, values, mask[:1])
        with self.assertRaisesRegex(ValueError, "length mismatch among gene, mask, noise"):
            core.py_point_mutation(values, mask, values[:1])
        with self.assertRaisesRegex(ValueError, "length mismatch among gene, mask, noise"):
            core.py_point_mutation(values, mask[:1], values)
        np.testing.assert_array_equal(values, [1.0, -2.0])

    def test_pair_distance_matches_diversity_after_layout_conversion(self) -> None:
        """Two distinct rows have one pair, irrespective of how the input was stored."""
        population = np.asfortranarray([[0.0, 1.0, 2.0], [1.0, 1.0, -2.0]])
        with self.assertRaisesRegex(ValueError, "population must be C-contiguous"):
            core.py_population_diversity(population)
        rows = np.ascontiguousarray(population)
        expected = (1.0 / (1.0 + 1e-10) + 4.0 / (4.0 + 1e-10)) / 3.0
        self.assertEqual(core.py_genomic_distance(rows[0], rows[1]), expected)
        self.assertEqual(core.py_population_diversity(rows), expected)
        self.assertEqual(core.py_population_diversity(rows[:1]), 0.0)

    def test_run_preserves_the_seeded_population_history(self) -> None:
        """Each generation fills eight positions and records their parentage."""
        result = json.loads(core.py_evolve_run(CONFIG.read_text(encoding="utf-8")))
        self.assertEqual(result["safety_checked"], 80)
        self.assertEqual(result["safety_rejected"], 0)
        self.assertEqual(len(result["lineage"]), 96)
        self.assertEqual(len(result["final_population"]), 16)
        self.assertEqual(len(result["stats_per_generation"]), 10)
        self.assertEqual(len(result["hall_of_fame"]), 10)
        self.assertTrue(result["pareto_front"])
        for row in result["stats_per_generation"]:
            self.assertEqual((row["killed"], row["children"]), (8, 8))
            self.assertGreater(row["diversity"], 0.0)
        self.assertTrue(all(record["parent_id"] for record in result["lineage"][16:]))

    def test_strided_coordinates_require_an_explicit_copy(self) -> None:
        """A view of alternating entries must not read the unused coordinates."""
        values = np.arange(6.0)
        left, right = values[::2], values[1::2]
        mask = np.array([1, 0, 0, 0, 1, 0], dtype=np.uint8)[::2]
        a, b, bits = left.copy(), right.copy(), mask.copy()
        for x, y in [(left, b), (a, right)]:
            with self.assertRaisesRegex(TypeError, "not contiguous"):
                core.py_genomic_distance(x, y)
        for x, y, selection in [(left, b, bits), (a, right, bits), (a, b, mask)]:
            with self.assertRaisesRegex(TypeError, "not contiguous"):
                core.py_crossover_uniform(x, y, selection)
            with self.assertRaisesRegex(TypeError, "not contiguous"):
                core.py_point_mutation(x, selection, y)
        # The contract accumulates in coordinate order without compensation.
        expected = (1.0 / (1.0 + 1e-10) + 1.0 / (5.0 + 1e-10) + 1.0 / (9.0 + 1e-10)) / 3.0
        self.assertEqual(core.py_genomic_distance(a, b), expected)
        np.testing.assert_array_equal(core.py_crossover_uniform(a, b, bits), [0, 3, 4])
        np.testing.assert_allclose(
            core.py_point_mutation(a, bits, b), [1e-8, 2, 24 + 5e-8], rtol=0, atol=5e-15
        )
        np.testing.assert_array_equal(values, np.arange(6.0))

    def test_contiguous_rows_still_require_aligned_coordinates(self) -> None:
        """The doubles after a one-byte header require a copy for native reads."""
        rows = np.ndarray((2, 2), dtype=np.float64, buffer=bytearray(33), offset=1)
        rows[:] = [[1.0, 2.0], [2.0, 3.0]]
        self.assertTrue(rows.flags.c_contiguous)
        self.assertFalse(rows.flags.aligned)
        with self.assertRaisesRegex(TypeError, "misaligned"):
            core.py_population_diversity(rows)
        expected = (1.0 / (3.0 + 1e-10) + 1.0 / (5.0 + 1e-10)) / 2
        self.assertEqual(core.py_population_diversity(rows.copy()), expected)

    def test_empty_vectors_contribute_no_distance(self) -> None:
        """A population of empty vectors has no differing coordinates."""
        rows = np.empty((3, 0))
        self.assertEqual(core.py_genomic_distance(rows[0], rows[1]), 0.0)
        self.assertEqual(core.py_population_diversity(rows), 0.0)

    def test_the_c_exports_operate_on_the_same_arrays_as_python(self) -> None:
        """C mutates the destination while Python returns a separate array."""
        library = ctypes.CDLL(core.__file__)
        doubles = ctypes.POINTER(ctypes.c_double)
        flags = ctypes.POINTER(ctypes.c_uint8)
        size = ctypes.c_size_t
        distance = library.genomic_distance_ffi
        distance.argtypes = [doubles, doubles, size]
        distance.restype = ctypes.c_double
        cross = library.crossover_uniform_ffi
        cross.argtypes = [doubles, doubles, flags, doubles, size]
        cross.restype = ctypes.c_uint32
        mutate = library.point_mutation_ffi
        mutate.argtypes = [doubles, flags, doubles, size]
        mutate.restype = ctypes.c_uint32

        left, right = np.array([-2.0, 4.0]), np.array([1.5, 0.25])
        mask = np.array([1, 0], dtype=np.uint8)
        child = np.zeros_like(left)
        a, b = left.ctypes.data_as(doubles), right.ctypes.data_as(doubles)
        bits, dest = mask.ctypes.data_as(flags), child.ctypes.data_as(doubles)
        self.assertEqual(distance(a, b, left.size), core.py_genomic_distance(left, right))
        self.assertEqual(distance(None, None, 0), 0.0)
        shifted = ctypes.cast(left.ctypes.data + 1, doubles)
        for first, second in [(None, b), (a, None), (shifted, b), (a, shifted)]:
            self.assertTrue(math.isnan(distance(first, second, left.size)))
        self.assertEqual(cross(a, b, bits, dest, 0), 0)
        np.testing.assert_array_equal(child, [0.0, 0.0])
        self.assertEqual(cross(None, b, bits, dest, child.size), 1)
        np.testing.assert_array_equal(child, [0.0, 0.0])
        self.assertEqual(cross(a, b, bits, dest, child.size), 0)
        np.testing.assert_array_equal(child, core.py_crossover_uniform(left, right, mask))
        expected = core.py_point_mutation(child, mask, right)
        self.assertEqual(mutate(dest, bits, b, 0), 0)
        self.assertEqual(mutate(dest, None, b, child.size), 1)
        np.testing.assert_array_equal(child, [-2.0, 0.25])
        self.assertEqual(mutate(dest, bits, b, child.size), 0)
        np.testing.assert_array_equal(child, expected)
        np.testing.assert_array_equal(left, [-2.0, 4.0])
        np.testing.assert_array_equal(right, [1.5, 0.25])

    def test_oversize_children_leave_the_elite_and_its_history(self) -> None:
        """A repeated rejection has one recorded check per unfilled position."""
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        config.update(seed=0, pop_size=4, n_generations=2, crossover_prob=0.0)
        config["mutation"].update(structural_rate=0.0, duplication_rate=1.0)
        config["safety_bounds"]["max_neurons"] = 16
        result = json.loads(core.py_evolve_run(json.dumps(config)))
        self.assertEqual((result["safety_checked"], result["safety_rejected"]), (4, 4))
        self.assertEqual(result["total_replications"], 0)
        self.assertEqual(len(result["lineage"]), 4)
        self.assertEqual(len(result["final_population"]), 2)

    def test_stagnation_preserves_the_evaluation_history(self) -> None:
        """Extinction empties the population after recording its last evaluation."""
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        config.update(pop_size=4, n_generations=2, stagnation_gens=0, extinction_kill_fraction=1.0)
        result = json.loads(core.py_evolve_run(json.dumps(config)))
        first, second = result["stats_per_generation"]
        self.assertEqual((first["killed"], second["killed"]), (4, 0))
        self.assertEqual(result["extinction_count"], 2)
        self.assertEqual(result["final_population"], [])
        self.assertEqual(len(result["hall_of_fame"]), 1)
        self.assertEqual(second["diversity"], 0.0)

    def test_age_policy_operates_only_in_industrial_mode(self) -> None:
        """Only the industrial runner retires the parents of a growing cohort."""
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        config.update(pop_size=4, n_generations=3, max_age=1, crossover_prob=0.0)
        config["mutation"].update(structural_rate=0.0, duplication_rate=1.0)
        industrial = json.loads(core.py_evolve_run(json.dumps(config)))
        config["industrial_mode"] = False
        simple = json.loads(core.py_evolve_run(json.dumps(config)))
        for run, sizes in [(industrial, [36, 36, 54, 54]), (simple, [16, 16, 24, 24])]:
            self.assertEqual([g["topology"]["num_neurons"] for g in run["final_population"]], sizes)
        self.assertLess(
            industrial["stats_per_generation"][-1]["mean_fitness"],
            simple["stats_per_generation"][-1]["mean_fitness"],
        )

    def test_overflow_in_a_valid_configuration_is_a_runtime_error(self) -> None:
        """The binding rejects a non-finite score or mean and remains usable."""
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        config.update(pop_size=4, n_generations=1, industrial_mode=False)
        fitness = config["fitness"]
        fitness.update(accuracy_neuron_coef=0.0, w_energy=0.0, w_latency=0.0)
        for bias, weight, field in (
            (1e308, 2.0, "best_fitness"),
            (-1e308, 2.0, "mean_fitness"),
            (1e308, 1.0, "mean_fitness"),
        ):
            with self.subTest(bias=bias, weight=weight):
                fitness.update(accuracy_bias=bias, w_accuracy=weight)
                message = f"EvolveResult serialise failed: non-finite {field} at generation 1"
                with self.assertRaisesRegex(RuntimeError, message):
                    core.py_evolve_run(json.dumps(config, allow_nan=False))
        fitness.update(accuracy_bias=1e100, w_accuracy=1.0)
        result = json.loads(core.py_evolve_run(json.dumps(config, allow_nan=False)))
        (stats,) = result["stats_per_generation"]
        self.assertEqual(stats["best_fitness"], 1e100)
        self.assertEqual(stats["mean_fitness"], 1e100)

    def test_overflow_in_an_accepted_mutation_is_not_a_null_gene(self) -> None:
        """Catch the first faulty mutation before a later cull removes the child."""
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        config.update(
            seed=43, pop_size=4, n_generations=1, industrial_mode=False, crossover_prob=0.0
        )
        config["mutation"].update(
            point_rate=0.05,
            structural_rate=0.0,
            duplication_rate=0.0,
            swap_rate=0.0,
        )
        for seed, steps, sigma, generation in (
            (43, 1, 1e306, 1),
            (43, 4, 1e306, 1),
            (9, 4, 1e308, 2),
        ):
            config["mutation"]["point_sigma"] = sigma
            config.update(seed=seed, n_generations=steps)
            with (
                self.subTest(seed=seed, steps=steps),
                self.assertRaisesRegex(
                    RuntimeError, f"non-finite genome at generation {generation}"
                ),
            ):
                core.py_evolve_run(json.dumps(config, allow_nan=False))

    def test_a_missing_run_configuration_raises_a_python_value_error(self) -> None:
        """Do not invent a configuration when the caller omitted required fields."""
        with self.assertRaisesRegex(ValueError, "invalid EvolveConfig JSON.*missing field"):
            core.py_evolve_run("{}")


if __name__ == "__main__":
    core = load_library(Path(sys.argv[1]))
    unittest.main(argv=sys.argv[:1])
else:
    from tests.engine_requirement import require_engine

    core = require_engine("sc_neurocore.evo_substrate.evo_substrate_core")
