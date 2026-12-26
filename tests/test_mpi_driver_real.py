# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the MPI driver on real ranks

"""The MPI driver on real ranks, started with ``mpirun``."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.mpi_ranks import DRIVER_RANKS, run_ranks


@pytest.mark.parametrize(
    ("case", "rows"),
    [
        ("ten", [4, 3, 3]),
        ("three", [1, 1, 1]),
        ("rows", [3, 2, 2]),
        ("columns-first", [2, 1, 1]),
        ("every-second", [3, 3, 3]),
        ("bits", [3, 3, 3]),
        ("half", [3, 3, 3]),
        ("days", [3, 2, 2]),
        ("records", [2, 2, 1]),
        ("empty", [0, 0, 0]),
        ("no-columns", [2, 2, 1]),
    ],
)
def test_an_array_is_shared_out_and_collected_again(
    tmp_path: Path, case: str, rows: list[int]
) -> None:
    """Every row goes to one rank, in order, and rank 0 gets the same array back."""
    run = run_ranks(3, case, tmp_path, DRIVER_RANKS)
    assert run.returncode == 0, run.output
    whole = run.ranks[0]["whole"]
    parts = [record["part"] for record in run.ranks]
    assert [part["shape"] for part in parts] == [[count, *whole["shape"][1:]] for count in rows]
    assert {part["dtype"] for part in parts} == {whole["dtype"]}
    assert [value for part in parts for value in part["values"]] == whole["values"]
    assert run.ranks[0]["back"] == whole
    for record in run.ranks[1:]:
        assert record["back"] == {
            "dtype": whole["dtype"],
            "shape": [0, *whole["shape"][1:]],
            "values": [],
        }


def test_more_ranks_than_rows_leaves_the_last_ones_empty(tmp_path: Path) -> None:
    """Three rows on five ranks: two ranks get an array of the same type without rows."""
    run = run_ranks(5, "three", tmp_path, DRIVER_RANKS)
    assert run.returncode == 0, run.output
    assert [record["part"]["shape"] for record in run.ranks] == [[1], [1], [1], [0], [0]]
    assert {record["part"]["dtype"] for record in run.ranks} == {"<i2"}
    assert run.ranks[0]["back"]["values"] == ["0", "1", "2"]


@pytest.mark.parametrize("case", ["ten", "rows"])
def test_one_rank_keeps_the_whole_array(tmp_path: Path, case: str) -> None:
    """There is nobody to share it with."""
    run = run_ranks(1, case, tmp_path, DRIVER_RANKS)
    assert run.returncode == 0, run.output
    (record,) = run.ranks
    assert record["part"] == record["back"] == record["whole"]


@pytest.mark.parametrize(
    ("case", "at_fault", "reason"),
    [
        ("nothing-to-share", 0, "a workload is an array with at least one axis"),
        ("objects-to-share", 0, "an array of Python objects cannot be sent between ranks"),
        ("objects-to-collect", 1, "an array of Python objects cannot be sent between ranks"),
        ("device-to-share", 0, "a workload is an array or something that NumPy reads as one"),
        ("device-to-collect", 1, "a workload is an array or something that NumPy reads as one"),
    ],
)
def test_an_array_that_cannot_be_sent_is_an_error_on_every_rank(
    tmp_path: Path, case: str, at_fault: int, reason: str
) -> None:
    """The rank with the array says why, and the other one does not wait for it."""
    run = run_ranks(2, case, tmp_path, DRIVER_RANKS)
    assert run.returncode == 0, run.output
    told = f"rank {at_fault} has no array that can be sent; the error is reported there"
    assert run.ranks[at_fault] == ["ValueError", reason]
    assert run.ranks[1 - at_fault] == ["RuntimeError", told]


@pytest.mark.parametrize("case", ["other-type", "other-shape"])
def test_parts_that_do_not_fit_together_are_refused_on_every_rank(
    tmp_path: Path, case: str
) -> None:
    """The bytes of one part would be read as rows of another kind."""
    run = run_ranks(2, case, tmp_path, DRIVER_RANKS)
    assert run.returncode == 0, run.output
    assert run.ranks == [["ValueError", "the ranks hold rows of different shapes or types"]] * 2


def test_no_rank_leaves_the_barrier_before_the_last_one_reaches_it(tmp_path: Path) -> None:
    """The ranks arrive at different times on one clock."""
    run = run_ranks(3, "barrier", tmp_path, DRIVER_RANKS)
    assert run.returncode == 0, run.output
    reached, left = zip(*run.ranks, strict=True)
    assert min(left) >= max(reached)
