# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The dispatch order from the packaged measured order

"""How a measured order reorders the static dispatch order, by host model and instruction-set level."""

from __future__ import annotations

import json
from pathlib import Path

from sc_neurocore.accel.backend_order import FASTEST_FIRST_BACKENDS
from sc_neurocore.accel.backend_selection import current_cpu
from sc_neurocore.accel.host_isa import LEVELS, host_level
from tests.backend_selection_support import ADC, DCLS, HOST, MIXED, TABLE, Question, ask, select

_TEXT = json.dumps(TABLE)
_STATIC = list(FASTEST_FIRST_BACKENDS)


def test_the_measured_lanes_lead_on_the_measuring_host(tmp_path: Path) -> None:
    """The fastest lane comes first for each kernel by itself, and the floor stays last."""
    kernels = (DCLS, ADC, MIXED)
    orders = ask(tmp_path, _TEXT, [select(kernel, isa_level="x86-64-v3") for kernel in kernels])
    assert orders[0] == ["rust", "julia", "mojo", "go", "python"]
    assert [order[0] for order in orders] == ["rust", "mojo", "julia"]
    for order in orders:
        assert order[-1] == "python"
        assert sorted(order) == sorted(_STATIC)


def test_the_measured_order_is_given_as_it_was_measured(tmp_path: Path) -> None:
    """The lanes come without a static order, and nothing comes where nothing was measured."""

    def measured(kernel: str, cpu: str) -> Question:
        """Ask for the measurement alone."""
        return ("measured_backend_order", [kernel], {"cpu": cpu, "isa_level": "x86-64-v3"})

    questions = [measured(DCLS, HOST), measured(DCLS, "Imaginary CPU 1"), measured("none", HOST)]
    assert ask(tmp_path, _TEXT, questions) == [["rust", "julia", "mojo", "go"], [], []]


def test_an_unknown_kernel_or_host_gets_the_static_order(tmp_path: Path) -> None:
    """With no entry for the kernel on this host model, the static order is returned verbatim."""
    questions = [
        select("no_such_kernel", isa_level="x86-64-v3"),
        select(DCLS, cpu="Imaginary CPU 1", isa_level="x86-64-v3"),
    ]
    assert ask(tmp_path, _TEXT, questions) == [_STATIC, _STATIC]


def test_an_entry_without_a_level_applies_at_every_level(tmp_path: Path) -> None:
    """An entry whose record states no flags is bound to its host model only."""
    levels = ("unknown", "x86-64-v1", "x86-64-v4")
    orders = ask(tmp_path, _TEXT, [select(DCLS, isa_level=level) for level in levels])
    assert [order[0] for order in orders] == ["rust"] * 3


def test_a_recorded_level_applies_only_at_that_level_or_above(tmp_path: Path) -> None:
    """A host takes the highest measurement that is not above it, and a lower host takes none."""
    levels = ("x86-64-v4", "x86-64-v3", "x86-64-v2", "x86-64-v1", "unknown")
    orders = ask(tmp_path, _TEXT, [select("levelled", isa_level=level) for level in levels])
    assert [order[0] for order in orders[:3]] == ["mojo", "go", "go"]
    assert orders[3:] == [_STATIC, _STATIC]


def test_the_static_order_decides_which_lanes_there_are(tmp_path: Path) -> None:
    """A measured lane outside it is dropped, its last lane stays the floor, and none gives none."""
    numpy_floor = ["rust", "mojo", "julia", "go", "numpy"]
    questions = [select(DCLS, static=static, isa_level="x86-64-v4") for static in (numpy_floor, [])]
    assert ask(tmp_path, _TEXT, questions) == [["rust", "julia", "mojo", "go", "numpy"], []]


def test_the_running_host_is_used_when_no_host_is_given(tmp_path: Path) -> None:
    """Without arguments the model and the level of the running host decide."""
    level = host_level()
    entry = {"kernel": "here", "cpu_model": current_cpu(), "order": ["go", "mojo"]}
    recorded = {**entry, "isa_level": level if level in LEVELS else "unrecorded"}
    questions: list[Question] = [("select_backend_order", ["here"], {})]
    (order,) = ask(tmp_path, json.dumps({"entries": [recorded]}), questions)
    assert order[:2] == ["go", "mojo"]


def test_a_level_that_is_not_a_level_is_refused(tmp_path: Path) -> None:
    """A caller's misspelt level is an error, not a silent static order."""
    (refusal,) = ask(tmp_path, _TEXT, [select("levelled", isa_level="v4")])
    assert "not a level" in refusal
