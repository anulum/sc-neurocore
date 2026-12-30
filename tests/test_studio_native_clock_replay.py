# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio native clock replay compatibility

"""Replay original v2 exports and check the corrected timing of new exports.

The fixtures were written by build_replay_pack at bbd287a0e from their
recorded requests. Keep the original seals and expectations intact.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import pytest

from sc_neurocore.neurons.model_catalogue import descriptor_path
from sc_neurocore.neurons.models import adex
from sc_neurocore.studio.experiment_spec import ExperimentRejected
from sc_neurocore.studio.replay_pack import (
    ReplayRejected,
    build_replay_pack,
    load_replay_pack,
    replay_pack,
    verify_replay_pack,
)

_ARCHIVE = Path(__file__).parent / "fixtures" / "studio" / "native_clock_v2"


@pytest.mark.parametrize(
    ("fixture", "step_ms", "count"), [("adex", 0.1, 2), ("astrocyte", 0.01, 3)]
)
def test_v2_replays_original_clock_and_complete_trace(
    fixture: str, step_ms: float, count: int
) -> None:
    """Retain the original sample clock and binary rounding on archived experiments."""
    archived = load_replay_pack(_ARCHIVE / f"{fixture}.json")
    assert archived["schema_version"] == "studio.replay-pack.v2"
    # The runner may use another interpreter. Identity and all samples must still match.
    outcome = replay_pack(archived, allow_runtime_drift=True)
    assert outcome["verdict"] == "match"
    assert outcome["experiment_identity_sha256"] == archived["experiment_identity_sha256"]
    assert outcome["observed"]["dt"] == step_ms
    assert outcome["observed"]["n_steps"] == count
    assert outcome["observed"]["spikes"] == archived["expectation"]["spikes"]
    assert outcome["observed"]["states"] == archived["expectation"]["states"]


def test_a_pack_from_before_new_behaviour_tags_names_both_descriptors() -> None:
    """The tags of the astrocyte were measured again after this pack was sealed."""
    archived = load_replay_pack(_ARCHIVE / "astrocyte.json")
    installed = hashlib.sha256(descriptor_path("AstrocyteModel").read_bytes()).hexdigest()

    outcome = replay_pack(archived, allow_runtime_drift=True)

    assert outcome["descriptor_revision"] == {
        "sealed": archived["experiment"]["model"]["descriptor_sha256"],
        "installed": installed,
    }
    assert "model.descriptor_sha256" in outcome["runtime_differences"]
    admission = verify_replay_pack(archived, allow_runtime_drift=True)
    current = admission.spec.public["model"]
    assert {
        name: (value, current[name])
        for name, value in archived["experiment"]["model"].items()
        if value != current[name]
    } == {
        "descriptor_sha256": (outcome["descriptor_revision"]["sealed"], installed),
    }


def test_a_pack_from_before_another_search_for_julia_names_both_files() -> None:
    """The file of AdEx changed after this pack was sealed, its computation did not."""
    archived = load_replay_pack(_ARCHIVE / "adex.json")
    with pytest.raises(ReplayRejected, match="another module file than the sealed one") as refusal:
        verify_replay_pack(
            {**archived, "environment": build_replay_pack({"name": "AdExNeuron"})["environment"]}
        )
    assert refusal.value.stage == "revision"
    assert "model.module_sha256" in refusal.value.differences

    outcome = replay_pack(archived, allow_runtime_drift=True)

    installed = hashlib.sha256(Path(str(adex.__file__)).read_bytes()).hexdigest()
    sealed = archived["experiment"]["model"]["module_sha256"]
    assert outcome["module_revision"] == {"sealed": sealed, "installed": installed}
    assert "model.module_sha256" in outcome["runtime_differences"]
    assert outcome["verdict"] == "match"


def test_new_export_counts_the_exact_decimal_boundary() -> None:
    """The third step at 0.3 ms belongs to a new run without changing the old two."""
    archived = load_replay_pack(_ARCHIVE / "adex.json")
    current = build_replay_pack(archived["request"])
    assert current["schema_version"] == "studio.replay-pack.v4"
    assert current["experiment_identity_sha256"] != archived["experiment_identity_sha256"]
    assert current["experiment"]["steps"]["n_steps"] == 3
    assert current["experiment"]["steps"]["duration_effective_ms"] == pytest.approx(0.3)
    outcome = replay_pack(current)
    assert outcome["verdict"] == "match"
    voltage = outcome["observed"]["states"]["v"]["samples"]
    assert len(voltage) == 3
    assert voltage[:2] == archived["expectation"]["states"]["v"]["samples"]


def test_new_export_schedules_native_seconds_in_milliseconds() -> None:
    """The same three model updates now require 30 ms instead of 0.03 ms."""
    archived = load_replay_pack(_ARCHIVE / "astrocyte.json")
    with pytest.raises(ExperimentRejected) as refusal:
        build_replay_pack(archived["request"])
    assert refusal.value.field == "duration"
    current = build_replay_pack({**archived["request"], "duration": 30.0})
    assert current["schema_version"] == "studio.replay-pack.v4"
    assert current["experiment"]["numerical"]["dt"] == 0.01
    assert current["experiment"]["numerical"]["time_unit"] == "s"
    assert current["experiment"]["numerical"]["step_ms"] == 10.0
    assert current["experiment"]["steps"]["duration_effective_ms"] == 30.0
    outcome = replay_pack(current)
    assert outcome["verdict"] == "match"
    assert archived["expectation"]["spikes"] == [0, 1, 2]
    assert outcome["observed"]["spikes"] == []
    assert outcome["observed"]["dt"] == 10.0
    assert outcome["observed"]["n_steps"] == 3
    assert outcome["observed"]["states"] == archived["expectation"]["states"]


def test_decimal_boundary_does_not_round_up_an_incomplete_step() -> None:
    """A request ending one float below 0.3 ms still contains only two full steps."""
    archived = load_replay_pack(_ARCHIVE / "adex.json")
    duration = math.nextafter(0.3, 0.0)
    current = build_replay_pack({**archived["request"], "duration": duration})
    outcome = replay_pack(current)
    assert outcome["verdict"] == "match"
    assert outcome["observed"]["n_steps"] == 2
    assert outcome["observed"]["states"] == archived["expectation"]["states"]


def test_seconds_conversion_keeps_the_exact_decimal_boundary() -> None:
    """Nine microseconds fit into 0.027 ms exactly three times, including on replay."""
    current = build_replay_pack(
        {"name": "JansenRitUnit", "dt": 9e-6, "duration": 0.027, "current": 0.08}
    )
    assert current["experiment"]["numerical"]["dt"] == 9e-6
    assert current["experiment"]["numerical"]["step_ms"] == 0.009
    outcome = replay_pack(current)
    assert outcome["verdict"] == "match"
    assert outcome["observed"]["n_steps"] == 3
    assert len(outcome["observed"]["states"]["y0"]["samples"]) == 3


def test_equation_replay_includes_the_last_complete_decimal_step() -> None:
    """Integrating unit drive for 0.3 ms must record the third voltage sample."""
    current = build_replay_pack(
        {
            "equations": ["dv/dt = I"],
            "init": {"v": 0.0},
            "threshold": "v > 1",
            "reset": "v = 0",
            "dt": 0.1,
            "duration": 0.3,
            "current": 1.0,
        }
    )
    assert current["schema_version"] == "studio.replay-pack.v4"
    assert current["experiment"]["steps"]["n_steps"] == 3
    outcome = replay_pack(current)
    assert outcome["verdict"] == "match"
    assert outcome["observed"]["states"]["v"]["samples"] == pytest.approx([0.1, 0.2, 0.3])
