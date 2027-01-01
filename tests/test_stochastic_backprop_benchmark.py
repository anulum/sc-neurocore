# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for stochastic backpropagation benchmark evidence

"""Tests for reproducible stochastic backpropagation benchmark evidence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

# torch is an optional extra (`training`, `research`, `full`). This module
# cannot run without it, so it skips rather than failing collection in an
# environment installed with `dev` alone.
pytest.importorskip("torch")

import torch
from torch.overrides import TorchFunctionMode

import sc_neurocore.benchmarks as benchmarks
from sc_neurocore.benchmarks.stochastic_backprop import (
    STOCHASTIC_BACKPROP_BENCHMARK_SCHEMA_VERSION,
    STOCHASTIC_BACKPROP_ESTIMATOR_REGRESSION_SCHEMA_VERSION,
    STOCHASTIC_BACKPROP_EVIDENCE_BOUNDARY,
    _all_estimator_variances_are_finite_nonnegative,
    _estimator_variance_evidence,
    build_stochastic_backprop_benchmark,
    build_stochastic_backprop_estimator_regression_manifest,
    write_stochastic_backprop_estimator_regression_manifest,
    write_stochastic_backprop_benchmark,
)

from tests.studio_linked_installation import REPOSITORY, run_in_installation


def test_stochastic_backprop_public_lazy_export() -> None:
    """The package names its members before it has loaded them, and loads each one on first use."""
    answer = run_in_installation(
        REPOSITORY / "src",
        """
import json
import sc_neurocore.benchmarks as benchmarks
name = "build_stochastic_backprop_benchmark"
answer = {"named": name in dir(benchmarks), "loaded": name in vars(benchmarks)}
member = getattr(benchmarks, name)
from sc_neurocore.benchmarks import stochastic_backprop
answer["same"] = member is vars(benchmarks)[name] is getattr(stochastic_backprop, name)
print(json.dumps(answer))
""",
    )
    assert answer == {"named": True, "loaded": False, "same": True}
    report = benchmarks.build_stochastic_backprop_benchmark(bitstream_length=64, steps=4)
    assert report["schema_version"] == STOCHASTIC_BACKPROP_BENCHMARK_SCHEMA_VERSION
    assert report["sc_config"]["bitstream_length"] == 64
    with pytest.raises(AttributeError, match="has no attribute"):
        benchmarks.unknown_benchmark


def test_stochastic_backprop_benchmark_reports_loss_and_stream_evidence() -> None:
    """The training halves its loss or better, and the report says what was sampled and not measured."""
    report = build_stochastic_backprop_benchmark(bitstream_length=256, steps=32, learning_rate=0.4)

    assert report["schema_version"] == STOCHASTIC_BACKPROP_BENCHMARK_SCHEMA_VERSION
    assert report["evidence_class"] == "deterministic_training_simulation"
    assert report["evidence_boundary"] == STOCHASTIC_BACKPROP_EVIDENCE_BOUNDARY
    assert report["hardware_measurement_claimed"] is False
    assert report["sc_config"]["generator"] == "sobol"
    assert report["sc_config"]["bitstream_length"] == 256
    assert report["joint_design"]["enabled"] is True
    assert report["joint_design"]["final"]["selected_bitstream_length"] == 256
    assert report["joint_design"]["final"]["selected_encoding"] == report["sc_config"]["encoding"]
    assert (
        report["joint_design"]["final"]["expected_bitstream_length"]
        > report["joint_design"]["initial"]["expected_bitstream_length"]
    )
    assert report["loss"]["final"] < report["loss"]["initial"] * 0.5
    assert report["loss"]["best"] <= report["loss"]["final"]
    assert report["stream_evidence"]["sampled_product_mae"] < 0.08
    assert 0.0 <= report["stream_evidence"]["input_max_abs_correlation"] <= 1.0
    assert 0.0 <= report["stream_evidence"]["weight_max_abs_correlation"] <= 1.0
    estimator_variance = report["estimator_variance"]
    assert estimator_variance["sample_count"] >= 16
    assert set(estimator_variance["estimators"]) == {
        "pathwise_relaxation",
        "straight_through",
        "score_function",
    }
    assert estimator_variance["reference"]["estimator"] == "pathwise_relaxation"
    assert estimator_variance["estimators"]["pathwise_relaxation"]["variance"] == 0.0
    assert estimator_variance["estimators"]["straight_through"]["variance"] >= 0.0
    assert estimator_variance["estimators"]["score_function"]["variance"] > 0.0
    assert (
        estimator_variance["estimators"]["score_function"]["variance"]
        > estimator_variance["estimators"]["straight_through"]["variance"]
    )
    assert report["objective_terms"]["length_cost"] > 0.0
    assert report["trained_parameters"]["weight"] != report["initial_parameters"]["weight"]


def test_stochastic_backprop_benchmark_rejects_invalid_contract_values() -> None:
    """A stream without bits, a run without steps and a rate of zero are refused."""
    for kwargs in (
        {"bitstream_length": 0},
        {"steps": 0},
        {"learning_rate": 0.0},
    ):
        with pytest.raises(ValueError):
            build_stochastic_backprop_benchmark(**kwargs)


def test_write_stochastic_backprop_benchmark_writes_canonical_json(tmp_path: Path) -> None:
    """The written file holds the same report that the builder returns for the same arguments."""
    output = tmp_path / "stochastic_backprop.json"

    path = write_stochastic_backprop_benchmark(
        output,
        bitstream_length=128,
        steps=16,
        learning_rate=0.4,
    )

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert path == output
    assert payload == build_stochastic_backprop_benchmark(
        bitstream_length=128,
        steps=16,
        learning_rate=0.4,
    )
    assert path.read_text(encoding="utf-8").endswith("\n")


def test_estimator_regression_manifest_covers_multiple_lengths_and_acceptance_gates() -> None:
    """The manifest covers each length with three estimators, and each gate of acceptance holds."""
    manifest = build_stochastic_backprop_estimator_regression_manifest(
        bitstream_lengths=(64, 128, 256),
        sample_count=32,
    )

    assert manifest["schema_version"] == STOCHASTIC_BACKPROP_ESTIMATOR_REGRESSION_SCHEMA_VERSION
    assert manifest["SPDX-License-Identifier"] == "AGPL-3.0-or-later"
    assert manifest["evidence_class"] == "deterministic_estimator_regression"
    assert manifest["evidence_boundary"] == STOCHASTIC_BACKPROP_EVIDENCE_BOUNDARY
    assert manifest["hardware_measurement_claimed"] is False
    assert manifest["status"] == "pass"
    assert manifest["bitstream_lengths"] == [64, 128, 256]
    assert set(manifest["estimators"]) == {
        "pathwise_relaxation",
        "straight_through",
        "score_function",
    }
    score_variances = [
        row["estimators"]["score_function"]["variance"] for row in manifest["results"]
    ]
    assert score_variances[0] > score_variances[-1]
    assert manifest["acceptance"]["score_function_longest_variance_below_shortest"] is True
    assert manifest["acceptance"]["pathwise_variance_zero"] is True


def test_write_estimator_regression_manifest_writes_canonical_json(tmp_path: Path) -> None:
    """The written manifest is the one the builder returns for the same arguments."""
    output = tmp_path / "stochastic_backprop_estimator_regression.json"

    path = write_stochastic_backprop_estimator_regression_manifest(
        output,
        bitstream_lengths=(64, 128),
        sample_count=16,
    )

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert path == output
    assert payload == build_stochastic_backprop_estimator_regression_manifest(
        bitstream_lengths=(64, 128),
        sample_count=16,
    )
    assert path.read_text(encoding="utf-8").endswith("\n")


def test_estimator_regression_manifest_requires_at_least_two_samples() -> None:
    """One sample has no variance, so the manifest refuses it."""
    with pytest.raises(ValueError, match="sample_count must be at least two"):
        build_stochastic_backprop_estimator_regression_manifest(sample_count=1)


def test_estimator_variance_evidence_requires_at_least_two_samples() -> None:
    """The evidence of one length refuses a single sample too, whoever asks for it."""
    with pytest.raises(ValueError, match="sample_count must be at least two"):
        _estimator_variance_evidence(bitstream_length=64, sample_count=1)


class _WithoutBackward(TorchFunctionMode):
    """A mode of torch in which a backward pass computes nothing, set through its public hook."""

    def __torch_function__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        """Pass every call on, except a backward pass."""
        if func is torch.Tensor.backward:
            return None
        return func(*args, **(kwargs or {}))


def test_a_backward_pass_that_leaves_no_gradient_is_refused() -> None:
    """Without a reference gradient there is no evidence, and no number takes its place."""
    with (
        _WithoutBackward(),
        pytest.raises(RuntimeError, match="reference gradient was not populated"),
    ):
        build_stochastic_backprop_estimator_regression_manifest(sample_count=2)


def test_the_shortest_stream_is_offered_with_the_two_next_lengths() -> None:
    """Half of two bits is no stream, so the design chooses among 2, 3 and 4 bits."""
    report = build_stochastic_backprop_benchmark(bitstream_length=2, steps=1)
    initial = report["joint_design"]["initial"]
    offered = sum(
        probability * length
        for probability, length in zip(initial["length_probabilities"], (2, 3, 4), strict=True)
    )
    assert initial["expected_bitstream_length"] == pytest.approx(offered, abs=1e-6)


@pytest.mark.parametrize(
    ("lengths", "message"),
    [
        ((64,), "at least two entries"),
        ((64, -1), "positive integers"),
        ((64, 64), "strictly increasing"),
    ],
)
def test_a_malformed_grid_of_lengths_is_refused(lengths: tuple[int, ...], message: str) -> None:
    """The manifest needs two lengths or more, each a positive number above the one before."""
    with pytest.raises(ValueError, match=message):
        build_stochastic_backprop_estimator_regression_manifest(bitstream_lengths=lengths)


def test_estimator_variance_finiteness_guard_rejects_bad_variances() -> None:
    """A variance that is text, infinite or negative does not pass the gate of acceptance."""
    non_numeric = {"estimators": {"e": {"variance": "nan"}}}
    assert _all_estimator_variances_are_finite_nonnegative(non_numeric) is False
    non_finite = {"estimators": {"e": {"variance": float("inf")}}}
    assert _all_estimator_variances_are_finite_nonnegative(non_finite) is False
    negative = {"estimators": {"e": {"variance": -1.0}}}
    assert _all_estimator_variances_are_finite_nonnegative(negative) is False
