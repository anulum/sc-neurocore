# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Kalman filter on hosts whose kernel answers otherwise

"""Filter on hosts whose kernel hands back something else than the moments of a filter.

The kernels are built apart from the package, so a host can have one of another version. The
engine, the Julia source and the library that these tests lay out are such ones: they run, and
one thing of their answer is not as the package expects it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.julia_requirement import require_julia
from tests.studio_linked_installation import SOURCE_PACKAGE
from tests.test_world_model.kalman_filter_hosts import (
    JULIA_SOURCE,
    bare_interpreter,
    give_engine,
    host,
    report,
    require_processor,
)

#: A module of world models that runs the filter of the engine and changes one thing of its answer.
_CHANGED_ENGINE = """
from sc_neurocore_engine.sc_neurocore_engine import py_lgssm_kalman_filter

def changed(**arguments):
    answer = py_lgssm_kalman_filter(**arguments)
    {change}
    return answer

def get_lgssm_kalman_filter():
    return changed
"""
#: The change, and what the caller reads.
ENGINE_CHANGES = {
    "answer = list(answer.values())": "Rust backend returned a non-mapping filter result",
    "del answer['means']": "native backend result is missing 'means'",
    "answer['means'] = 'none'": "native backend returned a non-numeric 'means'",
    "answer['means'] = [[10**400]]": "native backend returned a non-numeric 'means'",
    "answer['means'].pop()": "Rust backend returned invalid filter moments",
    "del answer['log_likelihood']": "native backend returned a non-numeric log_likelihood",
    "answer['log_likelihood'] = 10**400": "native backend returned an out-of-range log_likelihood",
    "[value.pop() for value in answer.values() if isinstance(value, list)]": (
        "Rust backend returned means shape (4, 2); expected (5, 2)"
    ),
}
#: A library whose filter writes and returns something else, in the types of each language.
_LIBRARY = """
{count} kalman_filter_c(
    {address} a, {address} b, {address} c, {address} d, {address} e, {address} f, {address} g,
    {address} h, {address} i, {address} j, {count} t, {count} p, {count} m, {count} n,
    {address} means, {address} covariances, {address} predicted, {address} spread,
    {address} likelihood)
{{ *(double *)likelihood = {written}; return {status}; }}
"""
LIBRARY_TYPES = {
    "go": {"address": "double *", "count": "int"},
    "mojo": {"address": "long long", "count": "long long"},
}


@pytest.fixture(scope="module")
def interpreter(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return an interpreter with neither the engine nor the Julia bridge."""
    return bare_interpreter(tmp_path_factory.mktemp("interpreter") / "bare")


@pytest.mark.parametrize("change", sorted(ENGINE_CHANGES))
def test_an_engine_with_another_answer_is_refused(
    interpreter: Path, tmp_path: Path, change: str
) -> None:
    """The caller reads what is wrong with the answer, not a result made of it."""
    installed = host(tmp_path)
    give_engine(installed, _CHANGED_ENGINE.format(change=change))
    seen = report(installed, interpreter, "rust")
    assert seen["asked"] == [ENGINE_CHANGES[change]] * 2
    assert len(seen["python"][0]) == 5


@pytest.mark.parametrize("name", sorted(LIBRARY_TYPES))
def test_a_library_without_a_likelihood_is_refused(
    interpreter: Path, tmp_path: Path, name: str
) -> None:
    """A likelihood that is no number is no answer, although Python has one for this model."""
    require_processor(name)
    source = _LIBRARY.format(written='__builtin_nan("")', status=0, **LIBRARY_TYPES[name])
    seen = report(host(tmp_path, libraries={name: source}), interpreter, name)
    assert seen["asked"] == [f"{name.capitalize()} backend returned invalid filter moments"] * 2
    assert len(seen["python"][0]) == 5


@pytest.mark.parametrize("name", sorted(LIBRARY_TYPES))
def test_a_library_that_refuses_the_call_is_heard(
    interpreter: Path, tmp_path: Path, name: str
) -> None:
    """The status of the library reaches the caller, not the buffers that it left alone."""
    require_processor(name)
    source = _LIBRARY.format(written="0.0", status=1, **LIBRARY_TYPES[name])
    seen = report(host(tmp_path, libraries={name: source}), interpreter, name)
    assert seen["asked"] == ["kalman_filter_c rejected code 1"] * 2
    assert len(seen["python"][0]) == 5


def test_a_julia_answer_without_a_field_is_refused(tmp_path: Path) -> None:
    """An answer without the predicted covariances is no answer of this filter."""
    require_julia()
    text = (SOURCE_PACKAGE / JULIA_SOURCE).read_text(encoding="utf-8")
    field = "        pred_covs = pred_covs,\n"
    assert text.count(field) == 1
    seen = report(host(tmp_path, julia_source=text.replace(field, "")), None, "julia")
    assert seen["asked"] == ["Julia backend returned an incomplete filter result"] * 2
    assert len(seen["python"][0]) == 5
