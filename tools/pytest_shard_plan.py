# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Complete pytest shard plan and execution verification

"""Create one per-run pytest shard plan and verify executed module lists."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import math
from pathlib import Path, PurePosixPath
import re
import statistics
import sys

from tools.pytest_shards import partition, read_timings

LanePlan = dict[str, list[list[str]]]
_SCHEMA_VERSION = 1


def _valid_lane(lane: str) -> bool:
    """Recognise the Python minor version used to identify each CI lane."""
    return re.fullmatch(r"3\.[0-9]+", lane) is not None


def _module(value: object, tests_root: PurePosixPath) -> str:
    """Accept only a canonical repository-relative test path below the planned directory."""
    if not isinstance(value, str) or "\\" in value or "\0" in value:
        raise ValueError("Shard plan modules must be test paths")
    path = PurePosixPath(value)
    if (
        path == tests_root
        or path.is_absolute()
        or not path.is_relative_to(tests_root)
        or ".." in path.parts
        or path.as_posix() != value
        or path.suffix != ".py"
        or not (path.name.startswith("test_") or path.name.endswith("_test.py"))
    ):
        raise ValueError("Shard plan modules must be canonical test paths")
    return value


def _read_modules(path: Path, tests_root: PurePosixPath) -> list[str]:
    """Read an exact NUL-delimited discovery or execution list."""
    data = path.read_bytes()
    if not data.endswith(b"\0"):
        raise ValueError(f"Module list is empty or incomplete: {path.name}")
    return [_module(value, tests_root) for value in data[:-1].decode().split("\0")]


def _warn_slow_lane(
    lane: str, files: list[str], plan: list[list[str]], weights: dict[str, float], target: float
) -> None:
    """Describe the observed critical module and a feasible shard count."""
    if not weights:
        print(f"Python {lane}: cold start, round-robin assignment")
        return
    if len(weights) * 2 <= len(files):
        print(
            f"Python {lane}: measured {len(weights)}/{len(files)} modules. "
            "Too few measurements to recommend a shard count."
        )
        slowest = max(weights, key=weights.__getitem__)
        if weights[slowest] > target:
            print(f"Warning: {slowest} alone takes {weights[slowest]:.1f} s.")
        return
    default = statistics.median(weights.values())
    costs = {name: weights.get(name, default) for name in files}
    slowest = max(costs, key=costs.__getitem__)
    critical = max(sum(costs[name] for name in shard) for shard in plan)
    print(f"Python {lane}: longest projected shard {critical:.1f} s")
    if critical <= target:
        return
    if costs[slowest] > target:
        print(
            f"Warning: Python {lane} exceeds {target:g} s. "
            f"{slowest} alone takes {costs[slowest]:.1f} s."
        )
        return
    count = max(len(plan) + 1, math.ceil(sum(costs.values()) / target))
    while (
        max(sum(costs[name] for name in shard) for shard in partition(files, count, costs)) > target
    ):
        count += 1
    print(
        f"Warning: Python {lane} exceeds {target:g} s. "
        f"Try {count} shards. Longest module: {slowest} ({costs[slowest]:.1f} s)."
    )


def _discovery(args: argparse.Namespace) -> tuple[list[str], list[str]]:
    """Read both original module lists and verify the compatibility subset."""
    coverage = _read_modules(args.coverage_discovery, args.tests_root)
    compatibility = _read_modules(args.compatibility_discovery, args.tests_root)
    if not set(compatibility) <= set(coverage):
        raise ValueError("Compatibility discovery must be a subset of the complete coverage lane")
    return coverage, compatibility


def _check_membership(lane: str, shards: list[list[str]], files: list[str]) -> None:
    """Require exactly the members originally discovered for the lane."""
    if sorted(name for shard in shards for name in shard) != sorted(files):
        raise ValueError(f"Plan does not match discovery for Python {lane}")


def _make_plan(args: argparse.Namespace) -> LanePlan:
    """Balance the complete discovery for each version against that lane's history."""
    lanes: list[str] = args.lanes.split(",")
    if (
        any(not _valid_lane(lane) for lane in lanes)
        or len(lanes) != len(set(lanes))
        or args.coverage_lane not in lanes
    ):
        raise ValueError("Declare unique Python minor versions including the coverage lane")
    if not math.isfinite(args.target_seconds) or args.target_seconds <= 0:
        raise ValueError("Projected shard target must be positive and finite")

    coverage, compatibility = _discovery(args)
    plan: LanePlan = {}
    for lane in lanes:
        files = coverage if lane == args.coverage_lane else compatibility
        history = read_timings(args.history / f"{lane}.json")
        weights = {name: history[name] for name in files if name in history}
        shards = partition(files, args.shard_count, weights)
        _check_membership(lane, shards, files)
        _warn_slow_lane(lane, files, shards, weights, args.target_seconds)
        plan[lane] = shards
    return plan


def _load_plan(path: Path, tests_root: PurePosixPath) -> LanePlan:
    """Check the schema and uniqueness of every lane before yielding any shard."""
    record = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(record, dict)
        or type(record.get("schema")) is not int
        or record.get("schema") != _SCHEMA_VERSION
    ):
        raise ValueError("Unsupported pytest shard plan")
    raw = record.get("lanes")
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Pytest shard plan requires at least one lane")
    plan: LanePlan = {}
    for lane, groups in raw.items():
        if not _valid_lane(lane) or not isinstance(groups, list) or not groups:
            raise ValueError("Invalid lane in pytest shard plan")
        shards = []
        for group in groups:
            if not isinstance(group, list) or not group:
                raise ValueError("Each planned shard must have modules")
            shards.append([_module(value, tests_root) for value in group])
        modules = [name for shard in shards for name in shard]
        if len(modules) != len(set(modules)):
            raise ValueError(f"Pytest shard plan repeats modules in Python {lane}")
        plan[lane] = shards
    return plan


def _select(plan: LanePlan, lane: str, address: str) -> list[str]:
    """Verify a matrix index and count against the planned lane."""
    shards = plan.get(lane)
    index, count = (int(value) for value in address.split("/"))
    if not shards or count != len(shards) or not 1 <= index <= count:
        raise ValueError(f"Matrix shard {lane}/{address} disagrees with the plan")
    return shards[index - 1]


def _verify_execution(plan: LanePlan, reports: Path, tests_root: PurePosixPath) -> None:
    """Require one receipt for each slot and exact executed paths in batch order."""
    expected = {
        f"test-results-py{lane}-shard{index}": modules
        for lane, shards in plan.items()
        for index, modules in enumerate(shards, 1)
    }
    observed = {path.name for path in reports.glob("test-results-py*-shard*")}
    if observed != expected.keys():
        missing = sorted(expected.keys() - observed)
        extra = sorted(observed - expected.keys())
        raise ValueError(
            f"Result artefacts disagree with the shard plan. Missing {missing}, extra {extra}"
        )
    for name, modules in expected.items():
        if _read_modules(reports / name / "shard-executed.nul", tests_root) != modules:
            raise ValueError(f"Executed test modules disagree with the plan for {name}")


def main(argv: Sequence[str] | None = None) -> int:
    """Create a plan, print one verified shard or verify batch execution.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Command arguments, defaulting to this process's arguments.

    Returns
    -------
    int
        Zero on success or two for an invalid plan, selection or receipt.

    Raises
    ------
    ValueError
        If the plan has no lane for the coverage run.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tests-root", type=PurePosixPath, default=PurePosixPath("tests"))
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create")
    create.add_argument("--coverage-discovery", type=Path, required=True)
    create.add_argument("--compatibility-discovery", type=Path, required=True)
    create.add_argument("--lanes", required=True)
    create.add_argument("--coverage-lane", required=True)
    create.add_argument("--shard-count", type=int, required=True)
    create.add_argument("--history", type=Path, required=True)
    create.add_argument("--target-seconds", type=float, required=True)
    create.add_argument("--output", type=Path, required=True)

    select = commands.add_parser("select")
    select.add_argument("--plan", type=Path, required=True)
    select.add_argument("--lane", required=True)
    select.add_argument("--shard", required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("--plan", type=Path, required=True)
    verify.add_argument("--reports", type=Path, required=True)
    verify.add_argument("--coverage-discovery", type=Path, required=True)
    verify.add_argument("--compatibility-discovery", type=Path, required=True)
    verify.add_argument("--coverage-lane", required=True)

    args = parser.parse_args(argv)
    try:
        if args.command == "create":
            plan = _make_plan(args)
            contents = json.dumps({"schema": _SCHEMA_VERSION, "lanes": plan}, sort_keys=True)
            args.output.write_text(contents + "\n", encoding="utf-8")
        elif args.command == "select":
            plan = _load_plan(args.plan, args.tests_root)
            modules = _select(plan, args.lane, args.shard)
            sys.stdout.buffer.write(b"\0".join(name.encode() for name in modules) + b"\0")
        else:
            plan = _load_plan(args.plan, args.tests_root)
            if args.coverage_lane not in plan:
                raise ValueError("The plan is missing the coverage lane")
            coverage, compatibility = _discovery(args)
            for lane, shards in plan.items():
                files = coverage if lane == args.coverage_lane else compatibility
                _check_membership(lane, shards, files)
            _verify_execution(plan, args.reports, args.tests_root)
    except (OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
