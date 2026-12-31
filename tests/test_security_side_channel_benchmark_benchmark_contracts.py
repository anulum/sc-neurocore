# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Focused free-test suite (benchmark_contracts) from former test_security_side_channel_benchmark.py

"""Input and record contracts of the side-channel benchmark."""

from __future__ import annotations

from typing import Any, cast
from pathlib import Path
import pytest
from sc_neurocore.security.side_channel_benchmark import (
    _with_artifact_path,
    run_side_channel_leakage_benchmark,
    SIDE_CHANNEL_DEPLOY_MANIFEST_SCHEMA_VERSION,
    SideChannelBenchmarkArm,
    SideChannelBenchmarkError,
    SideChannelBenchmarkRecord,
    SideChannelBenchmarkReport,
    SideChannelDeployManifest,
)
from sc_neurocore.security.side_channel_metrics import (
    compute_class_activity_proxy,
)
from sc_neurocore.security.thermal_sc_encoding import (
    ThermalSCEncodingConfig,
)
from tests.studio_linked_installation import changed_installation, run_in_installation

_LOST_RECORD = """
from dataclasses import replace as _replace

_encode_every_record = encode_activity_balanced_probabilities


def encode_activity_balanced_probabilities(*arguments, **options):
    batch = _encode_every_record(*arguments, **options)
    return _replace(batch, records=batch.records[:-1])
"""

_COMPARE = """
import json
from sc_neurocore.security.side_channel_benchmark import (
    SideChannelBenchmarkError, run_side_channel_leakage_benchmark,
)
from sc_neurocore.security.thermal_sc_encoding import ThermalSCEncodingConfig
try:
    run_side_channel_leakage_benchmark(
        probabilities=(0.25, 0.5),
        labels=(0, 1),
        protected_config=ThermalSCEncodingConfig(bitstream_length=16, seed=3),
    )
except SideChannelBenchmarkError as error:
    print(json.dumps({"refused": str(error)}))
"""


@pytest.mark.parametrize(
    ("probabilities", "labels"),
    [
        ((), ()),
        ("invalid", (0, 1)),
        ((0.25,), (0,)),
        ((0.25, 0.5), "invalid"),
        ((0.25,), (0, 1)),
        ((0.25, 0.5), (0,)),
        ((0.25, float("nan")), (0, 1)),
        ((0.25, 0.5), (0, float("nan"))),
        ((0.25, 0.5), (0, True)),
        ((0.25, True), (0, 1)),
    ],
)
def test_side_channel_benchmark_rejects_invalid_sample_contracts(
    probabilities: tuple[float, ...],
    labels: tuple[int, ...],
) -> None:
    """Side channel benchmark rejects invalid sample contracts."""
    with pytest.raises(SideChannelBenchmarkError):
        run_side_channel_leakage_benchmark(
            probabilities=probabilities,
            labels=labels,
            protected_config=ThermalSCEncodingConfig(bitstream_length=16),
        )


def test_side_channel_benchmark_maps_thermal_encoder_contract_errors() -> None:
    """Side channel benchmark maps thermal encoder contract errors."""
    with pytest.raises(SideChannelBenchmarkError, match="dummy stream insertion exceeds"):
        run_side_channel_leakage_benchmark(
            probabilities=(0.25, 0.5),
            labels=(0, 1),
            protected_config=ThermalSCEncodingConfig(
                bitstream_length=16,
                dummy_streams_per_record=2,
                max_dummy_overhead_ratio=1.0,
            ),
        )


def test_side_channel_benchmark_rejects_invalid_protected_config() -> None:
    """Side channel benchmark rejects invalid protected config."""
    with pytest.raises(SideChannelBenchmarkError, match="protected_config"):
        run_side_channel_leakage_benchmark(
            probabilities=(0.25, 0.5),
            labels=(0, 1),
            protected_config=cast(Any, "bad"),
        )


def test_side_channel_benchmark_rejects_mismatched_encoder_batch_length(tmp_path: Path) -> None:
    """An encoder that loses a record is noticed before anything is compared."""
    source = changed_installation(tmp_path, "security/thermal_sc_encoding.py", _LOST_RECORD)
    assert run_in_installation(source, _COMPARE) == {
        "refused": "protected encoder output length must match probability sample length"
    }


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"name": ""}, "name"),
        ({"class_activity_proxy": "bad"}, "class_activity_proxy"),
        ({"dummy_stream_overhead_ratio": True}, "dummy_stream_overhead_ratio"),
        ({"dummy_stream_overhead_ratio": -0.1}, "dummy_stream_overhead_ratio"),
        ({"dummy_stream_overhead_ratio": float("nan")}, "dummy_stream_overhead_ratio"),
        ({"bitstream_count": -1}, "bitstream_count"),
    ],
)
def test_side_channel_benchmark_arm_rejects_invalid_contracts(
    kwargs: dict[str, Any], match: str
) -> None:
    """Side channel benchmark arm rejects invalid contracts."""
    proxy = compute_class_activity_proxy((((0, 1),), ((1, 0),)), (0, 1))
    values: dict[str, Any] = {
        "name": "baseline",
        "class_activity_proxy": proxy,
        "dummy_stream_overhead_ratio": 0.0,
        "bitstream_count": 2,
    }
    values.update(kwargs)
    with pytest.raises(SideChannelBenchmarkError, match=match):
        SideChannelBenchmarkArm(**values)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"label": True}, "label"),
        ({"label": float("nan")}, "label"),
        ({"probability": True}, "probability"),
        ({"probability": 1.1}, "probability"),
        ({"protected_realised_probability": -0.1}, "protected_realised_probability"),
        ({"protected_dummy_streams_inserted": -1}, "protected_dummy_streams_inserted"),
    ],
)
def test_side_channel_benchmark_record_rejects_invalid_contracts(
    kwargs: dict[str, Any], match: str
) -> None:
    """Side channel benchmark record rejects invalid contracts."""
    values: dict[str, Any] = {
        "label": 0,
        "probability": 0.5,
        "protected_realised_probability": 0.5,
        "protected_dummy_streams_inserted": 0,
    }
    values.update(kwargs)
    with pytest.raises(SideChannelBenchmarkError, match=match):
        SideChannelBenchmarkRecord(**values)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"schema_version": ""}, "schema_version"),
        ({"evidence_class": ""}, "evidence_class"),
        ({"benchmark_artifact": "bad"}, "benchmark_artifact"),
        ({"security_parameters": "bad"}, "security_parameters"),
        ({"overhead_measurements": "bad"}, "overhead_measurements"),
        ({"boundary_notes": ()}, "boundary_notes"),
        ({"boundary_notes": ("",)}, "boundary_notes"),
    ],
)
def test_side_channel_deploy_manifest_rejects_invalid_contracts(
    kwargs: dict[str, Any], match: str
) -> None:
    """Side channel deploy manifest rejects invalid contracts."""
    values: dict[str, Any] = {
        "schema_version": SIDE_CHANNEL_DEPLOY_MANIFEST_SCHEMA_VERSION,
        "evidence_class": "analytic_simulation",
        "benchmark_artifact": {"path": "x.json"},
        "security_parameters": {"bitstream_length": 16},
        "overhead_measurements": {"dummy_stream_overhead_ratio": 0.0},
        "boundary_notes": ("note",),
    }
    values.update(kwargs)
    with pytest.raises(SideChannelBenchmarkError, match=match):
        SideChannelDeployManifest(**values)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"schema_version": ""}, "schema_version"),
        ({"evidence_boundary": ""}, "evidence_boundary"),
        ({"threat_model": ""}, "threat_model"),
        ({"baseline": "bad"}, "baseline"),
        ({"protected": "bad"}, "protected"),
        ({"max_class_mean_gap_reduction": True}, "max_class_mean_gap_reduction"),
        ({"max_class_mean_gap_reduction": float("nan")}, "max_class_mean_gap_reduction"),
        ({"deploy_manifest": "bad"}, "deploy_manifest"),
        ({"boundary_notes": ()}, "boundary_notes"),
        ({"boundary_notes": ("",)}, "boundary_notes"),
        ({"records": ["bad"]}, "records"),
        ({"records": ("bad",)}, "records"),
    ],
)
def test_side_channel_benchmark_report_rejects_invalid_contracts(
    kwargs: dict[str, Any], match: str
) -> None:
    """Side channel benchmark report rejects invalid contracts."""
    report = run_side_channel_leakage_benchmark(
        probabilities=(0.25, 0.5),
        labels=(0, 1),
        protected_config=ThermalSCEncodingConfig(bitstream_length=16, seed=3),
    )
    values: dict[str, Any] = {
        "schema_version": report.schema_version,
        "evidence_boundary": report.evidence_boundary,
        "threat_model": report.threat_model,
        "baseline": report.baseline,
        "protected": report.protected,
        "max_class_mean_gap_reduction": report.max_class_mean_gap_reduction,
        "deploy_manifest": report.deploy_manifest,
        "boundary_notes": report.boundary_notes,
        "records": report.records,
    }
    values.update(kwargs)
    with pytest.raises(SideChannelBenchmarkError, match=match):
        SideChannelBenchmarkReport(**values)


def test_with_artifact_path_rejects_invalid_contracts(tmp_path: Path) -> None:
    """With artifact path rejects invalid contracts."""
    report = run_side_channel_leakage_benchmark(
        probabilities=(0.25, 0.5),
        labels=(0, 1),
        protected_config=ThermalSCEncodingConfig(bitstream_length=16, seed=3),
    )
    with pytest.raises(SideChannelBenchmarkError, match="report"):
        _with_artifact_path(cast(Any, "bad"), tmp_path / "a.json")
    with pytest.raises(SideChannelBenchmarkError, match="path"):
        _with_artifact_path(report, cast(Any, "bad"))
