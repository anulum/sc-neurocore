# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Names in the spelling an equation reads

"""Check that a value is found whichever character its name was typed with."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from hypothesis import given
from hypothesis import strategies as st

from sc_neurocore.compiler.equation_compiler import equation_to_fpga
from sc_neurocore.neurons.equation_builder import EquationNeuron, from_equations
from sc_neurocore.neurons.equation_names import name_as_read, names_as_read
from sc_neurocore.neurons.equation_refusals import EquationRefusal
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform.settings import StudioRuntimeSettings
from sc_neurocore.studio.replay_pack import replay_pack
from sc_neurocore.studio.simulation import simulate

MICRO, MU = "\u00b5", "\u03bc"
THETA_SYMBOL, THETA = "\u03d1", "\u03b8"

_LETTERS = st.sampled_from([MICRO, MU, THETA_SYMBOL, THETA, "\uff56", "v", "\ufb01", "x"])


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> Iterator[TestClient]:
    """Run the Studio with a job folder of its own."""
    root: Path = tmp_path_factory.mktemp("names")
    settings = StudioRuntimeSettings(
        job_root_path=str(root / "jobs"), audit_log_path=str(root / "audit.jsonl")
    )
    with TestClient(
        create_app(settings), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
    ) as running:
        yield running


def _neuron(mu: str, theta: str) -> EquationNeuron:
    """Build one neuron whose time constant and first state are spelt as asked."""
    return from_equations(
        f"d{theta}/dt = (w - {theta} + I) / {mu}",
        f"dw/dt = -w / {mu}",
        threshold=f"{theta} > 0.5",
        reset=f"{theta} = 0.2; w = w + 0.1",
        params={mu: 5.0},
        init={theta: 0.1, "w": 0.3},
    )


def _trajectory(neuron: EquationNeuron) -> list[tuple[float, ...]]:
    """Return the spike and the states of every step under a constant input."""
    return [(neuron.step(I=1.0), *neuron.state.values()) for _ in range(200)]


@given(st.text(_LETTERS, min_size=1, max_size=6))
def test_a_name_is_read_as_the_grammar_reads_it(name: str) -> None:
    """The spelling is the one of the tree that Python builds from the name."""
    tree = ast.parse(name, mode="eval").body
    assert isinstance(tree, ast.Name)
    assert name_as_read(name) == tree.id
    assert names_as_read({name: 1.0}, "parameter") == {tree.id: 1.0}


@pytest.mark.parametrize("name", ["x\u00b9", "x\u2081", "\u00b2", "x\u00a0y"])
def test_a_text_that_no_equation_can_hold_does_not_become_a_name(name: str) -> None:
    """The superscript one is no digit of a name: the value of ``x¹`` is not the one of ``x1``."""
    assert names_as_read({name: 1.0, "x1": 2.0}, "parameter") == {name: 1.0, "x1": 2.0}
    with pytest.raises(SyntaxError):
        ast.parse(name, mode="eval")
    with pytest.raises(ValueError, match="parameter name"):
        equation_to_fpga("dv/dt = I", params={name: 1.0}, init={"v": 0.0}, dt=1.0)


@pytest.mark.parametrize("mu", [MICRO, MU])
@pytest.mark.parametrize("theta", [THETA_SYMBOL, THETA])
def test_every_spelling_gives_the_run_of_the_plain_names(mu: str, theta: str) -> None:
    """Equation, threshold, reset, parameter and start value meet under one name."""
    neuron = _neuron(mu, theta)
    trajectory = _trajectory(neuron)
    assert trajectory == _trajectory(_neuron("m", "v"))
    assert {spike for spike, *_ in trajectory} == {0, 1}
    assert neuron.parameters == {MU: 5.0}
    assert list(neuron.state) == [THETA, "w"]


def test_a_constant_and_a_reset_rule_are_found_too() -> None:
    """The class takes the same names as the function that reads equation texts."""
    neuron = EquationNeuron(
        {"v": f"{MICRO} * 0 + 10"},
        threshold="v > 0.5",
        reset={"v": MICRO, THETA_SYMBOL: f"{THETA} + 1"},
        state={"v": 0.0, THETA_SYMBOL: 2.0},
        constants={MICRO: -3.0},
    )
    assert neuron.step() == 1
    assert neuron.state == {"v": -3.0, THETA: 3.0}
    assert neuron.constants == {MU: -3.0}


def test_two_names_that_an_equation_cannot_tell_apart_are_refused() -> None:
    """One of the two values would be lost without a word."""
    with pytest.raises(EquationRefusal) as refused:
        from_equations("dv/dt = -v / \u00b5", params={MICRO: 5.0, "tau": 1.0, MU: 9.0})
    assert str(refused.value) == (
        "an equation reads the parameter names '\\xb5' and '\\u03bc' as one; rename one of them"
    )


@pytest.mark.parametrize("kind", ["equation", "reset", "state", "constant"])
def test_the_refusal_says_what_the_names_stand_for(kind: str) -> None:
    """Every mapping is looked at, and the caller reads which one to repair."""
    twice = {MICRO: 1.0, MU: 2.0}
    texts = {MICRO: "1", MU: "2"}
    with pytest.raises(EquationRefusal, match=f"an equation reads the {kind} names"):
        EquationNeuron(
            texts if kind == "equation" else {"v": "1"},
            reset=texts if kind == "reset" else None,
            state=twice if kind == "state" else None,
            constants=twice if kind == "constant" else None,
        )


def test_names_that_need_no_change_keep_the_mapping_of_the_caller() -> None:
    """A mapping is written again only when one of its names is read differently."""
    plain = {"tau": 1.0, MU: 2.0}
    assert names_as_read(plain, "parameter") is plain
    typed = {"tau": 1.0, MICRO: 2.0, "a": 3.0}
    assert list(names_as_read(typed, "parameter").items()) == [("tau", 1.0), (MU, 2.0), ("a", 3.0)]
    assert list(typed) == ["tau", MICRO, "a"]


def test_the_service_runs_a_model_typed_with_the_micro_sign(client: TestClient) -> None:
    """The micro sign of the keyboard gives the numbers of the plain name."""
    answers = [
        client.post(
            "/api/simulate",
            json={
                "equations": [f"dv/dt = (-v + I) / {name}"],
                "params": {name: 20.0},
                "init": {"v": 0.0},
                "current": 1.0,
                "duration": 5.0,
            },
        )
        for name in (MICRO, "tau")
    ]
    assert [answer.status_code for answer in answers] == [200, 200], answers[0].text
    typed, plain = (answer.json() for answer in answers)
    assert typed["states"] == plain["states"]
    assert typed["states"]["v"][-1] > 0.2


def test_a_run_describes_its_state_under_the_names_that_were_read(client: TestClient) -> None:
    """The start value is reported beside the state that it belongs to, held states included."""
    request = {
        "equations": [f"d{THETA_SYMBOL}/dt = -{THETA_SYMBOL} / {MICRO} + \uff55"],
        "params": {MICRO: 5.0},
        "init": {THETA_SYMBOL: 0.4, "\uff55": 0.25},
        "duration": 1.0,
    }
    answer = client.post("/api/simulate", json=request)
    assert answer.status_code == 200, answer.text
    run = answer.json()
    assert run["initial_state"] == run["experiment"]["initial_state"] == {THETA: 0.4, "u": 0.25}
    assert run["experiment"]["parameters"] == {MU: 5.0}
    assert run["experiment"]["equations"]["variables"] == [THETA, "u"]
    declared = {row["name"]: row["declared_init"] for row in run["state_layout"]["variables"]}
    assert declared == {THETA: 0.4, "u": 0.25}

    pack = client.post("/api/export/replay-pack", json={"mode": "ode", **request})
    assert pack.status_code == 200, pack.text
    assert replay_pack(pack.json())["verdict"] == "match"


def test_a_direct_run_declares_its_start_value_too() -> None:
    """A caller of the library function reads the same description as one of the service."""
    run = simulate(
        [f"d{THETA_SYMBOL}/dt = -{THETA_SYMBOL}"], init={THETA_SYMBOL: 0.4}, duration=1.0
    )
    assert run["initial_state"] == {THETA: 0.4}
    assert [row["declared_init"] for row in run["state_layout"]["variables"]] == [0.4]


@pytest.mark.parametrize(("field", "kind"), [("params", "parameter"), ("init", "state")])
def test_the_service_names_the_field_with_two_names_for_one(
    client: TestClient, field: str, kind: str
) -> None:
    """The caller reads which field to repair, and nothing is run with one value lost."""
    answer = client.post(
        "/api/simulate",
        json={"equations": ["dv/dt = -v"], field: {MICRO: 1.0, MU: 2.0}, "duration": 1.0},
    )
    assert answer.status_code == 422
    assert answer.json()["detail"] == {
        "error": "experiment_rejected",
        "field": field,
        "reason": f"an equation reads the {kind} names '\\xb5' and '\\u03bc' as one; "
        "rename one of them",
        "execution_mode": "refused",
        "recommended_route": None,
    }


def test_nullclines_take_the_names_as_they_were_typed(client: TestClient) -> None:
    """Swept variables, their ranges and a held variable are found under every spelling."""

    def section(theta: str, mu: str, held: str) -> dict[str, Any]:
        answer = client.post(
            "/api/nullclines",
            json={
                "equations": [
                    f"d{theta}/dt = {theta} + w + {held}",
                    f"dw/dt = {theta} - w / {mu}",
                    f"d{held}/dt = 0 * {held}",
                ],
                "params": {mu: 2.0},
                "var_names": [theta, "w"],
                "ranges": {theta: [-3.0, 3.0], "w": [-2.0, 2.0]},
                "held": {held: 0.5},
                "grid_size": 20,
            },
        )
        assert answer.status_code == 200, answer.text
        body = answer.json()
        assert isinstance(body, dict)
        return body

    typed, plain = section(THETA_SYMBOL, MICRO, "\uff55"), section("v", "m", "u")
    assert typed["var_names"] == [THETA, "w"]
    assert typed["held"] == {"u": 0.5}
    assert typed["nullcline_0"]["variable"] == THETA
    for name in ("nullcline_0", "nullcline_1"):
        assert typed[name]["points"] == plain[name]["points"] != []
    for name in ("validity_0", "validity_1", "grid"):
        assert typed[name] == plain[name]


@pytest.mark.parametrize(
    ("field", "kind", "values"),
    [("held", "held", (1.0, 2.0)), ("ranges", "range", ([0.0, 1.0], [0.0, 2.0]))],
)
def test_nullclines_refuse_two_names_for_one_variable(
    client: TestClient, field: str, kind: str, values: tuple[object, object]
) -> None:
    """The order of the two names does not choose the value that counts."""
    for first, second in ((MICRO, MU), (MU, MICRO)):
        answer = client.post(
            "/api/nullclines",
            json={
                "equations": ["dv/dt = -v", "dw/dt = -w", f"d{MU}/dt = -{MU}"],
                "params": {},
                "var_names": ["v", "w"],
                "ranges": {},
                field: dict(zip((first, second), values, strict=True)),
            },
        )
        assert answer.status_code == 422, answer.text
        reason = (
            f"an equation reads the {kind} names {ascii(first)} and {ascii(second)} as one; "
            "rename one of them"
        )
        assert (answer.json()["detail"]["field"], answer.json()["detail"]["reason"]) == (
            field,
            reason,
        )
