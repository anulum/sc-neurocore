# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of equation and reset texts read whole or refused

"""Check that the model that runs is the model that was written."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from hypothesis import given
from hypothesis import strategies as st

from sc_neurocore.neurons.equation_builder import EquationNeuron, from_equations
from sc_neurocore.neurons.equation_refusals import EquationRefusal
from sc_neurocore.neurons.equation_text import read_equations, read_reset
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform.settings import StudioRuntimeSettings

_NAMES = st.lists(st.sampled_from(["v", "w", "u_1", "θ", "Ca", "x2"]), unique=True, max_size=6)
_SIDES = st.sampled_from(["-v / tau", "0", "a * (b - v)", "1 if v == 2 else 3", "(v\n + 1)"])
_GAPS = st.sampled_from(["", " ", "  ", "\t"])

HALF_READ = [
    pytest.param(
        {"equations": ["dv/dt = -v\n + I", "dw/dt = -w"]},
        "Invalid equation syntax: '-v\\n + I'",
        id="a term on another line",
    ),
    pytest.param(
        {"equations": ["dv/dt = I", "dv/dt = -v"]},
        {"field": "equations", "reason": "duplicate equation for 'v': write one for each variable"},
        id="two equations",
    ),
    pytest.param(
        {"reset": "v = 0\nw = w + 1"},
        "Invalid equation syntax: '0\\nw = w + 1'",
        id="a reset on another line",
    ),
    pytest.param(
        {"reset": "v = 0; w += 1"},
        {
            "field": "reset",
            "reason": "Cannot parse reset: 'w += 1'. Expected '<var> = <expr>', "
            "several separated by ';'",
        },
        id="an augmented assignment",
    ),
    pytest.param(
        {"reset": "v = 0; v = 0.5"},
        {"field": "reset", "reason": "duplicate reset of 'v': write one for each variable"},
        id="two resets",
    ),
    pytest.param(
        {"reset": "v = 0; z = 1"},
        "the reset assigns 'z', which is not a state of this neuron",
        id="a reset of no state",
    ),
    pytest.param(
        {"params": {"v": 7.0}},
        "'v' is the name of the state and of a parameter, and an equation reads only one of the "
        "two values; rename the parameter",
        id="a parameter named as the state",
    ),
    pytest.param(
        {"init": {"I": 7.0}},
        "'I' is the name of the input current and of a state, and an equation reads only one of "
        "the two values; rename the state",
        id="a state named as the input",
    ),
    pytest.param(
        {"params": {"v_reset_val": 3.0}},
        "'v_reset_val' is the name under which the reset value of 'v' is kept; "
        "choose another name for yours",
        id="the name of a reset value",
    ),
]


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> Iterator[TestClient]:
    """Run the Studio with a job folder of its own."""
    root: Path = tmp_path_factory.mktemp("texts")
    settings = StudioRuntimeSettings(
        job_root_path=str(root / "jobs"), audit_log_path=str(root / "audit.jsonl")
    )
    with TestClient(
        create_app(settings), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
    ) as running:
        yield running


@given(_NAMES, st.data())
def test_every_text_is_read_back_whole(names: list[str], data: st.DataObject) -> None:
    """What is written for a variable is what is read for it, in the order of writing."""
    written = {name: data.draw(_SIDES) for name in names}
    gap = data.draw(_GAPS)
    texts = [f"{gap}d{name}/dt{gap}={gap}{side}{gap}" for name, side in written.items()]
    assert list(read_equations(texts).items()) == list(written.items())
    text = f"{gap};{gap};".join(f"{gap}{name}{gap}={gap}{side}" for name, side in written.items())
    assert list(read_reset(f"{text};{gap}").items()) == list(written.items())
    assert read_reset(None) == read_reset("") == {}


@pytest.mark.parametrize("text", ["v = 1", "dv/dt", "dv/dt =", "dv/dx = 1", "", "2 dv/dt = 1"])
def test_a_text_that_is_no_equation_is_refused(text: str) -> None:
    """The text stands in the refusal, so that it can be found among several."""
    with pytest.raises(EquationRefusal) as refused:
        read_equations(["dw/dt = 1", text])
    assert str(refused.value) == (f"Cannot parse equation: {text!r}. Expected 'd<var>/dt = <expr>'")


@pytest.mark.parametrize(
    "part", ["v", "w += 1", "v -> 0", "v :", "v' = 0", "v =", "= 1", "2 v = 1"]
)
def test_a_part_that_is_no_assignment_is_refused(part: str) -> None:
    """The former reader left such a part out, and the neuron was never reset by it."""
    with pytest.raises(EquationRefusal) as refused:
        read_reset(f"u = 1; {part} ;")
    assert str(refused.value) == (
        f"Cannot parse reset: {part!r}. Expected '<var> = <expr>', several separated by ';'"
    )


def test_a_variable_is_stated_once() -> None:
    """Of two statements the first one was lost."""
    with pytest.raises(
        EquationRefusal, match="^duplicate equation for 'v': write one for each variable$"
    ):
        read_equations(["dv/dt = 1", "dw/dt = 1", "dv/dt = 1"])
    with pytest.raises(
        EquationRefusal, match="^duplicate reset of 'w': write one for each variable$"
    ):
        read_reset("w = 1; v = 1; w = 1")


def test_an_expression_may_go_over_several_lines_in_parentheses() -> None:
    """The second line counts, as it does in Python."""
    neuron = from_equations("dv/dt = (-v\n + I)", dt=0.1)
    for _ in range(20):
        neuron.step(I=5.0)
    assert neuron.state["v"] == pytest.approx(5.0 * (1.0 - 0.9**20))
    with pytest.raises(EquationRefusal, match="^Invalid equation syntax: "):
        from_equations("dv/dt = -v\n + I")


@pytest.mark.parametrize("place", ["params", "constants", "init", "equation"])
def test_the_name_of_a_reset_value_is_not_overwritten(place: str) -> None:
    """A number of the reset is kept under a name that the caller may have used."""
    given_values = {"v_reset_val": 3.0}
    with pytest.raises(EquationRefusal) as refused:
        from_equations(
            "dv/dt = v_reset_val",
            *(["dv_reset_val/dt = 1"] if place == "equation" else []),
            threshold="v > 100",
            reset="v = 9",
            params=given_values if place == "params" else None,
            constants=given_values if place == "constants" else None,
            init={"v": 0.0, **given_values} if place == "init" else None,
        )
    assert str(refused.value) == (
        "'v_reset_val' is the name under which the reset value of 'v' is kept; "
        "choose another name for yours"
    )
    neuron = from_equations(
        "dv/dt = v_reset_val", threshold="v > 0.5", reset="v = v - 9", params=given_values, dt=1.0
    )
    assert neuron.step() == 1
    assert neuron.state == {"v": -6.0}


@pytest.mark.parametrize(
    ("group", "name", "text"),
    [
        ("parameters", "v", "'v' is the name of the state and of a parameter"),
        ("constants", "v", "'v' is the name of the state and of a constant"),
        ("constants", "tau", "'tau' is the name of the parameter and of a constant"),
        ("parameters", "I", "'I' is the name of the input current and of a parameter"),
        ("constants", "I", "'I' is the name of the input current and of a constant"),
        ("state", "I", "'I' is the name of the input current and of a state"),
    ],
)
def test_one_name_has_one_value(group: str, name: str, text: str) -> None:
    """The class refuses the second value, whichever way it is given."""
    values = {"parameters": {"tau": 2.0}, "constants": {"c": 1.0}, "state": {"v": 0.0}}
    values[group] = {**values[group], name: 1.0}
    with pytest.raises(EquationRefusal) as refused:
        EquationNeuron(
            {"v": "-v / tau + c"},
            parameters=values["parameters"],
            constants=values["constants"],
            state=values["state"],
        )
    kind = text.rsplit(" ", 1)[1]
    assert str(refused.value) == (
        f"{text}, and an equation reads only one of the two values; rename the {kind}"
    )


def test_a_reset_writes_a_state_or_nothing_runs() -> None:
    """A held state is one that has a start value and no equation."""
    with pytest.raises(EquationRefusal) as refused:
        EquationNeuron({"v": "I"}, threshold="v > 1", reset={"v": "0", "n": "n + 1"})
    assert str(refused.value) == ("the reset assigns 'n', which is not a state of this neuron")
    counting = from_equations(
        "dv/dt = I", threshold="v > 1", reset="v = 0; n = n + 1", init={"v": 0.0, "n": 0.0}
    )
    assert sum(counting.step(I=5.0) for _ in range(12)) == counting.state["n"] == 4


@pytest.mark.parametrize(
    "part",
    [
        {"equations": ["dv/dt = (I\n + rand())"]},
        {"threshold": "v > rand()"},
        {"reset": "v = 0;; w = rand()"},
    ],
    ids=["equation", "threshold", "reset"],
)
def test_a_draw_is_found_in_every_text(client: TestClient, part: dict[str, object]) -> None:
    """A run with a draw states its seed, wherever the draw is written."""
    whole = {"equations": ["dv/dt = I"], "threshold": "v > 1", "reset": "v = 0", "duration": 1.0}
    held = {"init": {"v": 0.0, "w": 0.0}}
    plain = client.post("/api/simulate", json={**whole, **held})
    assert plain.json()["experiment"]["randomness"]["kind"] == "none", plain.text
    drawn = client.post("/api/simulate", json={**whole, **held, **part, "seed": 7})
    assert drawn.status_code == 200, drawn.text
    randomness = drawn.json()["experiment"]["randomness"]
    assert (randomness["kind"], randomness["seed"]) == ("counter-draws", 7)


@pytest.mark.parametrize(("part", "reason"), HALF_READ)
@pytest.mark.parametrize("route", ["/api/simulate", "/api/codegen", "/api/export/replay-pack"])
def test_the_service_runs_no_model_that_was_read_in_part(
    client: TestClient, part: dict[str, object], reason: str | dict[str, str], route: str
) -> None:
    """Each of these ran as another model and answered with the numbers of that one."""
    whole: dict[str, object] = {
        "equations": ["dv/dt = I", "dw/dt = -w"],
        "threshold": "v > 1",
        "reset": "v = 0; w = w + 1",
        "current": 5.0,
        "duration": 2.0,
    }
    if route != "/api/simulate":
        whole["mode"] = "ode"
    answered = client.post(route, json=whole)
    assert answered.status_code == 200, answered.text
    refused = client.post(route, json={**whole, **part})
    assert refused.status_code == 422, refused.text
    detail = refused.json()["detail"]
    if isinstance(reason, str):
        assert detail == reason
    else:
        assert {name: detail[name] for name in reason} == reason
