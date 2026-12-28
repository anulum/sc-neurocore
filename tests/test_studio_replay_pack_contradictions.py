# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio replay packs that contradict themselves

"""A pack that says two different things about one run is refused, never called a match."""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.studio.experiment_spec import resolve_experiment, run_experiment
from sc_neurocore.studio.replay_pack import (
    ReplayRejected,
    build_replay_pack,
    compare_to_expectation,
    main,
    replay_pack,
)

#: Seven spikes in 90 ms: a rate of 77.777… Hz, which two decimals cannot hold.
FIRING = {
    "equations": ["dv/dt = -v / 10 + I"],
    "threshold": "v > 10",
    "reset": "v = 0",
    "init": {"v": 0.0},
    "dt": 0.5,
    "duration": 90.0,
    "current": 1.4,
}
ARCHIVED = Path(__file__).parent / "fixtures/studio/native_clock_v2/astrocyte.json"
Edit = Callable[[dict[str, Any]], None]


def _set(*path: str, value: object) -> Edit:
    """Return an edit that puts a value at one place of an expectation."""

    def edit(expectation: dict[str, Any]) -> None:
        """Write the value."""
        block = expectation
        for key in path[:-1]:
            block = block[key]
        block[path[-1]] = value

    return edit


def _move_the_first_event(expectation: dict[str, Any]) -> None:
    """Put the first event one step later and leave its digest as it was."""
    expectation["spikes"][0] += 1


EDITS: dict[str, tuple[Edit, str]] = {
    "an event": (_move_the_first_event, "the sealed list does not match its digest"),
    "no events": (_set("spikes", value=None), "not a list of steps"),
    "a truth value": (_set("spikes", value=[True]), "not a list of steps"),
    "a step before the first": (_set("spikes", value=[-1]), "not a list of steps"),
    "the event digest": (_set("spikes_sha256", value="0" * 64), "does not match its digest"),
    "the number": (_set("spike_count", value=1), "the sealed list does not match its number"),
    "the first value": (_set("states", "v", "first", value=1.5), "sealed first 1.5"),
    "the last value": (_set("states", "v", "last", value=None), "sealed last None"),
    "the smallest value": (_set("states", "v", "min", value="0"), "sealed min '0'"),
    "the largest value": (_set("states", "v", "max", value=99.0), "sealed max 99.0"),
    "no statistics": (_set("statistics", value=None), "statistics: missing or not an object"),
    "the rate": (_set("statistics", "rate_hz", value=78.0), "sealed rate_hz 78.0"),
    "a missing interval": (_set("statistics", "isi_mean_ms", value=None), "isi_mean_ms None"),
    "the variation": (_set("statistics", "isi_cv", value="0"), "sealed isi_cv '0'"),
    "a step without a length": (_set("dt", value="half"), "the sealed steps give no firing rate"),
}


#: A number that JSON can hold and a double cannot.
HUGE = 10**400
EDITS |= {
    # The smallest sample is zero, which Python calls equal to a truth value.
    "a truth value in a summary": (_set("states", "v", "min", value=False), "sealed min False"),
    "a summary beyond a double": (_set("states", "v", "max", value=HUGE), "sealed max 1000"),
    "a rate beyond a double": (_set("statistics", "rate_hz", value=HUGE), "sealed rate_hz 1000"),
    "a step beyond a double": (_set("dt", value=HUGE), "the sealed steps give no firing rate"),
}


@pytest.fixture(scope="module")
def sealed() -> dict[str, Any]:
    """Seal one firing run as the Studio does."""
    return build_replay_pack(FIRING)


@pytest.mark.parametrize("name", EDITS)
def test_an_edited_pack_is_refused_before_it_runs(sealed: dict[str, Any], name: str) -> None:
    """The refusal names the place, and an exact comparison calls it a mismatch as well."""
    edit, told = EDITS[name]
    pack = copy.deepcopy(sealed)
    edit(pack["expectation"])

    with pytest.raises(ReplayRejected, match="contradicts itself") as refused:
        replay_pack(pack)

    assert refused.value.stage == "schema"
    assert any(told in fault for fault in refused.value.differences), refused.value.differences
    outcome = compare_to_expectation(
        pack["expectation"], run_experiment(resolve_experiment(FIRING))
    )
    assert outcome["verdict"] == "mismatch"
    assert set(refused.value.differences) <= set(outcome["differences"])


@pytest.mark.parametrize("key", ["rate_hz", "isi_mean_ms", "isi_cv"])
def test_a_statistic_may_be_undefined_and_not_missing(key: str) -> None:
    """A run without a spike seals two of its statistics as null; none of them may be left out."""
    pack = build_replay_pack(FIRING | {"current": 0.1})
    statistics = pack["expectation"]["statistics"]
    assert statistics == {"rate_hz": 0.0, "isi_mean_ms": None, "isi_cv": None}
    assert replay_pack(pack)["verdict"] == "match"

    del statistics[key]

    with pytest.raises(ReplayRejected, match="contradicts itself") as refused:
        replay_pack(pack)
    assert refused.value.differences == (f"statistics: {key} is missing",)


def test_every_contradiction_of_a_pack_is_named(sealed: dict[str, Any]) -> None:
    """Two edits give two differences, and the reason tells the first one."""
    pack = copy.deepcopy(sealed)
    pack["expectation"]["spike_count"] += 1
    pack["expectation"]["states"]["v"]["max"] = 99.0

    with pytest.raises(ReplayRejected) as refused:
        replay_pack(pack)

    count, largest = refused.value.differences
    assert "number" in count and "max" in largest
    assert refused.value.reason.endswith(count)


def test_an_expectation_without_traces_is_a_mismatch(sealed: dict[str, Any]) -> None:
    """A comparison that finds no traces names every trace of the run."""
    expectation = {**sealed["expectation"], "states": None}

    outcome = compare_to_expectation(expectation, run_experiment(resolve_experiment(FIRING)))

    assert outcome["verdict"] == "mismatch"
    assert outcome["differences"] == ["state v not in the pack"]


def test_a_sample_beyond_a_double_is_refused(sealed: dict[str, Any]) -> None:
    """Such a number has no place in a trace; a comparison then names the trace."""
    pack = copy.deepcopy(sealed)
    pack["expectation"]["states"]["v"]["samples"][3] = HUGE

    with pytest.raises(ReplayRejected, match="states.v: invalid sample evidence"):
        replay_pack(pack)

    current = run_experiment(resolve_experiment(FIRING))
    assert compare_to_expectation(pack["expectation"], current)["verdict"] == "mismatch"


def _nested(depth: int) -> object:
    """Return a number inside many lists."""
    value: object = 1.0
    for _ in range(depth):
        value = [value]
    return value


@pytest.mark.parametrize(
    ("place", "value", "told"),
    [
        (("schema_version",), [], "unsupported pack schema []"),
        (("experiment", "equations"), float("inf"), "holds a number without a value"),
        (("experiment", "equations"), _nested(3000), "nests its values deeper"),
        (("request", "trial"), _nested(3000), "nests its values deeper"),
    ],
)
def test_a_value_that_no_pack_holds_is_refused(
    sealed: dict[str, Any], place: tuple[str, ...], value: object, told: str
) -> None:
    """Another kind of value at a place that the admission reads is a refusal, not a fault."""
    pack = copy.deepcopy(sealed)
    block = pack
    for key in place[:-1]:
        block = block[key]
    block[place[-1]] = value

    with pytest.raises(ReplayRejected, match=re.escape(told)) as refused:
        replay_pack(pack)

    assert refused.value.stage == "schema"


@pytest.mark.parametrize("name", ["", ["AstrocyteModel"]])
def test_a_model_pack_has_a_name(name: object) -> None:
    """Neither an empty text nor a list is the name of a model.

    Parameters
    ----------
    name : object
        What the request holds in place of the name.
    """
    pack = json.loads(ARCHIVED.read_text(encoding="utf-8"))
    pack["request"]["name"] = name
    with pytest.raises(ReplayRejected, match="a model pack carries no model name"):
        replay_pack(pack, allow_runtime_drift=True)


@pytest.mark.parametrize(
    ("place", "value", "told"),
    [
        (("initial_state",), [1.0], "initial_state: not an object"),
        (("final_state",), "x", "final_state: not an object"),
        (("final_state", "v"), HUGE, "final_state.v: invalid shape or non-finite values"),
        (("states",), [1.0], "states: not an object"),
        (("states", "v"), 1.0, "state v: the sealed trace is not an object"),
        (("states", "v", "samples"), "x", "state v: malformed samples"),
        (("states", "v", "samples"), {"0": 0.7}, "state v: malformed samples"),
        (("states", "v", "samples"), 0.7, "state v: invalid sample shape or non-finite values"),
    ],
)
def test_a_comparison_names_a_block_that_it_cannot_read(
    sealed: dict[str, Any], place: tuple[str, ...], value: object, told: str
) -> None:
    """The verdict is a mismatch that names the place."""
    expectation = copy.deepcopy(sealed["expectation"])
    block = expectation
    for key in place[:-1]:
        block = block[key]
    block[place[-1]] = value

    outcome = compare_to_expectation(expectation, run_experiment(resolve_experiment(FIRING)))

    assert outcome["verdict"] == "mismatch"
    assert told in outcome["differences"]


def test_samples_in_lists_of_their_own_are_no_trace(sealed: dict[str, Any]) -> None:
    """The same numbers in another shape have the same digest and are still not that trace.

    Parameters
    ----------
    sealed : dict[str, Any]
        The sealed pack of one firing run.
    """
    expectation = copy.deepcopy(sealed["expectation"])
    trace = expectation["states"]["v"]
    trace["samples"] = [[sample] for sample in trace["samples"]]

    outcome = compare_to_expectation(expectation, run_experiment(resolve_experiment(FIRING)))

    assert outcome["verdict"] == "mismatch"
    assert outcome["differences"] == ["state v: invalid sample shape or non-finite values"]


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_a_run_that_ends_without_a_number_never_matches(
    sealed: dict[str, Any], value: float
) -> None:
    """The replayed side is held to the same rule as the sealed one.

    Parameters
    ----------
    sealed : dict[str, Any]
        The sealed pack of one firing run.
    value : float
        The final state of the replay.
    """
    run = run_experiment(resolve_experiment(FIRING))
    run["final_state"] = {"v": value}

    outcome = compare_to_expectation(sealed["expectation"], run)

    assert outcome["verdict"] == "mismatch"
    assert outcome["differences"] == ["final_state.v: invalid shape or non-finite values"]


@pytest.mark.parametrize("block", ["initial_state", "final_state"])
@pytest.mark.parametrize("deviation", [0.25, 0.5])
def test_a_deviation_of_one_snapshot_is_told(
    sealed: dict[str, Any], block: str, deviation: float
) -> None:
    """A snapshot that passes only by the tolerance is no exact match, also at its border.

    Parameters
    ----------
    sealed : dict[str, Any]
        The sealed pack of one firing run.
    block : str
        The only snapshot that differs from the replay.
    deviation : float
        How far it is away, at most the tolerance.
    """
    expectation = copy.deepcopy(sealed["expectation"])
    expectation[block]["v"] += deviation
    run = run_experiment(resolve_experiment(FIRING))

    outcome = compare_to_expectation(expectation, run, tolerance=0.5)

    assert (outcome["verdict"], outcome["differences"]) == ("match-within-tolerance", [])
    assert outcome["worst_state_deviation"] == pytest.approx(deviation)


@pytest.mark.parametrize("digits", [401, 5000])
def test_the_command_refuses_a_number_beyond_a_double(
    sealed: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str], digits: int
) -> None:
    """The command ends with status 2 and a reason, also for more digits than Python reads."""
    pack = copy.deepcopy(sealed)
    pack["expectation"]["states"]["v"]["max"] = "HUGE"
    path = tmp_path / "huge.json"
    path.write_text(json.dumps(pack).replace('"HUGE"', "1" * digits), encoding="utf-8")

    assert main([str(path)]) == 2

    told = capsys.readouterr()
    assert not told.out and json.loads(told.err)["stage"] == "schema"


def test_the_command_refuses_a_file_of_endless_lists(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A file that nests deeper than Python reads ends with status 2 and a reason.

    Parameters
    ----------
    tmp_path : Path
        Directory of the file.
    capsys : pytest.CaptureFixture[str]
        What the command writes.
    """
    path = tmp_path / "deep.json"
    path.write_text("[" * 200_000 + "]" * 200_000, encoding="utf-8")

    assert main([str(path)]) == 2

    told = capsys.readouterr()
    assert not told.out and json.loads(told.err)["stage"] == "schema"


def test_the_command_refuses_a_contradiction(
    sealed: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command ends with status 2 and writes the refusal as JSON."""
    pack = copy.deepcopy(sealed)
    _move_the_first_event(pack["expectation"])
    path = tmp_path / "edited.json"
    path.write_text(json.dumps(pack), encoding="utf-8")

    assert main([str(path)]) == 2

    told = capsys.readouterr()
    assert not told.out
    assert json.loads(told.err)["stage"] == "schema"


def test_statistics_that_an_older_release_rounded_still_replay(sealed: dict[str, Any]) -> None:
    """An archived pack may hold a rounded rate, but not another one; a new pack holds the rate."""
    archived = json.loads(ARCHIVED.read_text(encoding="utf-8"))
    statistics = archived["expectation"]["statistics"]
    statistics["rate_hz"] += 0.004
    assert replay_pack(archived, allow_runtime_drift=True)["verdict"] == "match"
    statistics["rate_hz"] += 0.05
    with pytest.raises(ReplayRejected, match="sealed rate_hz"):
        replay_pack(archived, allow_runtime_drift=True)

    pack = copy.deepcopy(sealed)
    rate = pack["expectation"]["statistics"]["rate_hz"]
    pack["expectation"]["statistics"]["rate_hz"] = round(rate, 2)
    assert round(rate, 2) != rate
    with pytest.raises(ReplayRejected, match="sealed rate_hz"):
        replay_pack(pack)
