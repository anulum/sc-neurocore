# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Refused ends of declared parameter ranges

"""The model details name the ends of the declared ranges that a sweep has to leave out."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from sc_neurocore.neurons.model_registry import MODEL_MODULES
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.model_run_contract import validated_model_descriptor
from sc_neurocore.studio.parameter_range_ends import refused_range_ends
from tests.studio_model_descriptor_installation import (
    ask_installation,
    installation_with_descriptors,
)


@pytest.fixture
def client() -> Iterator[TestClient]:
    """Run the actual Studio."""
    with TestClient(
        create_app(), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
    ) as studio:
        yield studio


def _sweep(client: TestClient, model: str, name: str, low: float, high: float) -> Any:
    """Sweep one parameter over five values between two ends."""
    return client.post(
        "/api/bifurcation",
        json={
            "model_name": model,
            "duration": 5.0,
            "sweep_param": name,
            "sweep_min": low,
            "sweep_max": high,
            "sweep_steps": 5,
        },
    )


@pytest.mark.parametrize(
    ("model", "name", "refused", "inside"),
    [
        ("AiharaMapNeuron", "k", ["max"], (0.0, 0.99)),
        ("BalancedResonateAndFireNeuron", "gamma", ["max"], (0.0, 0.99)),
        ("BoothRinzelNeuron", "p", ["max"], (0.01, 0.99)),
        ("MedvedevMapNeuron", "decay_t0", ["min", "max"], (0.01, 0.99)),
        ("AdaptiveThresholdIFNeuron", "v_reset", ["max"], (-90.0, -52.5)),
        ("AdExNeuron", "a", [], (0.0, 100.0)),
    ],
)
def test_a_sweep_fails_at_the_refused_ends_only(
    client: TestClient, model: str, name: str, refused: list[str], inside: tuple[float, float]
) -> None:
    """A sweep of the whole range runs exactly when neither end of it is refused."""
    detail = client.get(f"/api/models/{model}").json()
    assert detail["refused_range_ends"][name] == refused
    low, high = next(p["range"] for p in detail["params"] if p["name"] == name)
    whole = _sweep(client, model, name, low, high)
    assert whole.status_code == (422 if refused else 200), whole.text
    within = _sweep(
        client,
        model,
        name,
        inside[0] if "min" in refused else low,
        inside[1] if "max" in refused else high,
    )
    assert within.status_code == 200, within.text


def test_every_declared_range_of_the_catalogue_is_judged() -> None:
    """Each model that runs with its defaults has an answer for each of its ranges."""
    silent = set()
    for model in MODEL_MODULES:
        ends = refused_range_ends(model)
        if ends is None:
            silent.add(model)
            continue
        descriptor = validated_model_descriptor(model)
        assert descriptor is not None
        assert list(ends) == [p.name for p in descriptor.parameters if p.value_range is not None]
        assert all(set(refused) <= {"min", "max"} for refused in ends.values())
        names = list(ends)
        ends.clear()
        assert list(refused_range_ends(model) or ()) == names, "two callers share no answer"
    assert {"TrueNorthNeuron", "DendriticNMDANeuron"} <= silent
    assert len(silent) < len(MODEL_MODULES) // 10


def test_a_model_that_does_not_run_has_no_answer(client: TestClient) -> None:
    """Without a run nothing is known about the ends, which is not the same as no refusal."""
    detail = client.get("/api/models/TrueNorthNeuron").json()
    assert detail["refused_range_ends"] is None
    assert any(parameter["range"] for parameter in detail["params"])


def test_a_parameter_without_a_declared_range_has_no_ends(tmp_path: Path) -> None:
    """An installation whose descriptor leaves one range out still answers for the others."""
    source, descriptor = installation_with_descriptors(
        tmp_path / "installation",
        "AiharaMapNeuron",
        real_files=("studio/model_catalogue.py", "studio/model_introspection.py"),
    )
    text = descriptor.read_text(encoding="utf-8")
    start = text.index("range = [", text.index("[parameters.epsilon]"))
    descriptor.write_text(text[:start] + text[text.index("]", start) + 1 :], encoding="utf-8")
    answer = ask_installation(source, "/api/models/AiharaMapNeuron", tmp_path / "storage")
    assert answer["status"] == 200, answer
    detail = answer["body"]
    ranges = {parameter["name"]: parameter["range"] for parameter in detail["params"]}
    assert ranges.pop("epsilon") is None
    assert list(detail["refused_range_ends"]) == [name for name in ranges if ranges[name]]
    assert detail["refused_range_ends"]["k"] == ["max"]


def test_a_whole_end_of_an_integer_parameter_is_accepted(client: TestClient) -> None:
    """A range is written with decimals; only the order of the levels refuses an end here."""
    ends = client.get("/api/models/IntegerQIFNeuron").json()["refused_range_ends"]
    assert (ends["v_min"], ends["v_max"]) == (["max"], ["min"])
