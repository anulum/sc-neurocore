# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Refusal of a name that no circuit can carry

"""A refused hardware name says which rule it breaks, in the library and in the Studio."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from hypothesis import given
from hypothesis import strategies as st

from sc_neurocore.hdl_gen import HardwareNameRefused, comment_text, sanitize_ident
from sc_neurocore.refusals import AuthoredRefusal
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform.settings import StudioRuntimeSettings

_RULE = (
    "A hardware name has 1 to 64 ASCII letters, digits and underscores, and no digit comes first."
)


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> Iterator[TestClient]:
    """Run the Studio with a job folder of its own."""
    root: Path = tmp_path_factory.mktemp("hardware-names")
    settings = StudioRuntimeSettings(
        job_root_path=str(root / "jobs"), audit_log_path=str(root / "audit.jsonl")
    )
    with TestClient(
        create_app(settings), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
    ) as running:
        yield running


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("θ", f"Invalid state variable: 'θ'. {_RULE}"),
        ("", f"Invalid state variable: ''. {_RULE}"),
        ("2nd", f"Invalid state variable: '2nd'. {_RULE}"),
        ("v\n", f"Invalid state variable: 'v\\n'. {_RULE}"),
        ("end", "Invalid state variable: 'end'. It is a reserved word of Verilog."),
        ("cell", "Invalid state variable: 'cell'. It is a reserved word of Verilog."),
        ("logic", "Invalid state variable: 'logic'. It is a reserved word of Verilog."),
    ],
)
def test_the_refusal_names_the_rule(name: str, reason: str) -> None:
    """A caller reads what to change, and a handler of ValueError keeps working."""
    with pytest.raises(HardwareNameRefused) as refused:
        sanitize_ident(name, context="state variable")
    assert str(refused.value) == reason
    assert isinstance(refused.value, AuthoredRefusal)


@pytest.mark.parametrize(("length", "quoted"), [(65, 65), (80, 80), (81, 80), (100_000, 80)])
def test_a_long_name_is_quoted_up_to_a_limit(length: int, quoted: int) -> None:
    """The text of a refusal does not grow with the name."""
    with pytest.raises(HardwareNameRefused) as refused:
        sanitize_ident("a" * length)
    shown = "a" * quoted + ("…" if length > quoted else "")
    assert str(refused.value) == f"Invalid identifier: {shown!r}. {_RULE}"


@given(st.text(max_size=70))
def test_a_name_is_returned_as_it_is_or_refused_with_a_reason(name: str) -> None:
    """There is no third result, and an accepted name is one the rule describes."""
    try:
        assert sanitize_ident(name) == name
    except HardwareNameRefused as refused:
        assert str(refused).startswith("Invalid identifier: ")
        assert str(refused).endswith((_RULE, "It is a reserved word of Verilog."))
    else:
        assert re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", name)


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        ("Lif µ-layer 1/2", "Lif µ-layer 1/2"),
        ("a\nassign x = 1;", r"a\x0aassign x = 1;"),
        ("a\r\u2028b", r"a\x0d\x2028b"),
        ("a */ b */", "a * / b * /"),
        ("a*\\/", r"a*\x5c/"),
    ],
)
def test_a_text_for_a_comment_keeps_what_can_be_read(text: str, shown: str) -> None:
    """Only the characters that could end the comment are written in another way."""
    assert comment_text(text) == shown


@given(st.text(alphabet=st.one_of(st.characters(), st.sampled_from("*/\\\r\n"))))
def test_a_text_for_a_comment_never_ends_it(text: str) -> None:
    """The result is one printed line that ends neither kind of comment nor joins the next line."""
    shown = comment_text(text)
    assert shown.isprintable()
    assert "*/" not in shown
    assert not shown.endswith("\\")


@pytest.mark.parametrize(
    ("state", "reason"),
    [
        ("θ", f"Invalid state variable: 'θ'. {_RULE}"),
        ("end", "Invalid state variable: 'end'. It is a reserved word of Verilog."),
    ],
)
def test_a_state_that_runs_but_has_no_circuit_is_refused_with_its_reason(
    client: TestClient, state: str, reason: str
) -> None:
    """The simulation takes the name; the comparison with fixed-point words says why it cannot."""
    model = {"equations": [f"d{state}/dt = (-{state} + I) / 5"], "params": {}, "duration": 1.0}
    assert client.post("/api/simulate", json=model).status_code == 200
    answer = client.post("/api/precision", json=model)
    assert answer.status_code == 422
    assert answer.json()["detail"] == {
        "error": "invalid_model_input",
        "model": "ode",
        "field": "equations",
        "reason": reason,
    }


@pytest.mark.parametrize("state", ["cell", "logic"])
def test_precision_accepts_a_decorated_state(client: TestClient, state: str) -> None:
    """The fixed-point comparison accepts the same state as the circuit."""
    model = {"equations": [f"d{state}/dt = (-{state} + I) / 5"], "params": {}, "duration": 1.0}
    answer = client.post("/api/precision", json=model)
    assert answer.status_code == 200, answer.text
