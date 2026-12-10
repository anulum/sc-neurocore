# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Consistency of formal replay records

"""Bind replay metadata to the verified members of a compiler evidence packet."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any

from sc_neurocore.compiler._sby_runner import parse_verdict

FORMAL_REPORT = "formal/formal.json"
GRAPH_FORMAL_REPORT = "formal/graph_equivalence.json"
REPLAY_PREFIX = "formal/replay/"
_GRAPH_JOB = "equiv_miter.sby"
_GRAPH_ROOT = f"{REPLAY_PREFIX}equiv_miter"
_SBY_SECTIONS = {"tasks", "options", "engines", "script", "files"}
_SBY_MODES = ("bmc", "prove", "cover", "live")
_SBY_TASK_NAME = re.compile(r"[A-Za-z0-9_-]+")
_SBY_INLINE_COMMENT = re.compile(r"\s+#.*$")


def _sby_sections(text: str) -> dict[str, list[str]]:
    """Read the static sections supported by retained SymbiYosys jobs."""
    sections: dict[str, list[str]] = {}
    current = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if current.partition(" ")[0] in {"options", "engines", "files"}:
            line = _SBY_INLINE_COMMENT.sub("", line).rstrip()
        if line.startswith("[") and line.endswith("]"):
            current = " ".join(line[1:-1].split())
            section, _, mode = current.partition(" ")
            if current == "tasks" and raw != "[tasks]":
                raise ValueError("the SymbiYosys tasks header must be literal")
            if current in sections or (
                current not in _SBY_SECTIONS and (section != "engines" or mode not in _SBY_MODES)
            ):
                raise ValueError(f"unsupported or repeated SymbiYosys section: {current}")
            sections[current] = []
            continue
        if not current or line.startswith("--"):
            raise ValueError(f"unexpected SymbiYosys line: {line}")
        if ":" in line.split(maxsplit=1)[0] and (
            current.partition(" ")[0] not in {"options", "engines"}
            or "tasks" not in sections
            or raw[0].isspace()
        ):
            raise ValueError(f"unsupported SymbiYosys selector in [{current}]: {line}")
        sections[current].append(line)
    return sections


def _sby_settings(sections: Mapping[str, list[str]]) -> tuple[str, int, str]:
    """Read the job mode, effective proof depth and single active engine."""
    tasks = sections.get("tasks", [])
    if len(tasks) > 1 or (tasks and not _SBY_TASK_NAME.fullmatch(tasks[0])):
        raise ValueError("a retained SymbiYosys job can select only one named task")
    task_prefix = f"{tasks[0]}:" if tasks else ""
    settings: dict[str, str] = {}
    for option in sections.get("options", []):
        stripped = option.removeprefix(task_prefix).strip()
        fields = stripped.split()
        if (
            len(fields) < 2
            or stripped.startswith("[")
            or any(field.endswith(":") for field in fields)
        ):
            raise ValueError(f"invalid SymbiYosys option or selector: {option}")
        name, value = stripped.split(maxsplit=1)
        if name in {"mode", "depth"} and name in settings:
            raise ValueError(f"repeated SymbiYosys option: {name}")
        settings[name] = value
    mode = settings.get("mode")
    engines = sections.get("engines", []) + sections.get(f"engines {mode}", [])
    if mode not in _SBY_MODES or len(engines) != 1:
        raise ValueError("a retained SymbiYosys job must declare one mode and one engine")
    engine = engines[0].removeprefix(task_prefix).strip()
    if not engine or engine.startswith("[") or any(field.endswith(":") for field in engine.split()):
        raise ValueError("invalid SymbiYosys engine selector")
    depth = int(settings.get("depth", "0" if mode == "live" else "20"))
    if depth < 0:
        raise ValueError("a retained SymbiYosys depth cannot be negative")
    return mode, depth, engine


def write_graph_replay(out_dir: Path, record: dict[str, Any], inputs: Mapping[str, bytes]) -> None:
    """Retain generated graph proof inputs and record their digests.

    Parameters
    ----------
    out_dir : Path
        Packet directory where a new replay directory will be created.
    record : dict
        Proof record updated with the invocation and the retained digests.
    inputs : Mapping of str to bytes
        The four generated input files of the passing SymbiYosys job.

    Raises
    ------
    FileExistsError
        If the graph replay directory already exists.
    """
    root = out_dir / _GRAPH_ROOT
    root.mkdir(parents=True)
    sources = {}
    for name, data in sorted(inputs.items()):
        (root / name).write_bytes(data)
        sources[name] = hashlib.sha256(data).hexdigest()
    record["replay"] = {"root": _GRAPH_ROOT, "workdir": ".", "job": _GRAPH_JOB}
    record["sources_sha256"] = sources


def _relative_path(value: object) -> PurePosixPath | None:
    """Read an unambiguous portable path relative to the replay root."""
    if not isinstance(value, str) or any(character in value for character in "\\:\x00"):
        return None
    path = PurePosixPath(value)
    if path.is_absolute() or path.as_posix() != value or ".." in path.parts:
        return None
    return path


def _compare_job(
    record: Mapping[str, Any], members: dict[str, str], jobs: Mapping[str, bytes]
) -> str | None:
    """Match one invocation and its declared sources to unused manifest entries."""
    replay = record["replay"]
    sources = record.get("sources_sha256")
    if not isinstance(replay, dict) or not isinstance(sources, dict):
        return "formal replay metadata and source digests must be objects"
    workdir = _relative_path(replay.get("workdir"))
    job = _relative_path(replay.get("job"))
    if workdir is None or job is None or not job.name:
        return "formal replay invocation must use relative paths"
    invoked = workdir / job
    root = f"{REPLAY_PREFIX}{invoked.with_suffix('').as_posix()}"
    if replay.get("root") != root:
        return "formal replay root does not match the retained job"
    if invoked.as_posix() not in sources:
        return "formal replay job is not a declared input"
    for name, digest in sources.items():
        source = _relative_path(name)
        if source is None or not source.name:
            return "formal replay source must be a relative path"
        member = f"{root}/{source.as_posix()}"
        expected = members.pop(member, None)
        if expected is None or expected != digest:
            return f"formal replay source does not match the manifest: {member}"
    job_member = f"{root}/{invoked.as_posix()}"
    try:
        settings = _sby_settings(_sby_sections(jobs[job_member].decode("utf-8")))
    except (KeyError, ValueError):
        return f"formal replay job has invalid SymbiYosys settings: {job_member}"
    depth = record.get("depth")
    if type(depth) is not int or (record.get("mode"), depth, record.get("engine")) != settings:
        return f"formal replay settings do not match the retained job: {job_member}"
    return None


def _compare_graph_job(
    graph_bytes: bytes,
    members: dict[str, str],
    manifest: Mapping[str, Mapping[str, Any]],
    jobs: Mapping[str, bytes],
) -> str | None:
    """Check the graph job and bind its copies to the packet's DUT and reference."""
    try:
        graph = json.loads(graph_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return f"{GRAPH_FORMAL_REPORT} is not valid JSON"
    if not isinstance(graph, dict):
        return f"{GRAPH_FORMAL_REPORT} must contain an object"
    if "replay" not in graph:
        return None
    if graph["replay"] != {"root": _GRAPH_ROOT, "workdir": ".", "job": _GRAPH_JOB}:
        return "graph proof replay invocation does not match the retained job"
    sources = graph.get("sources_sha256")
    if not isinstance(sources, dict) or len(sources) != 4 or "equiv_miter.v" not in sources:
        return "graph proof replay requires a job, miter, DUT and reference"
    problem = _compare_job(graph, members, jobs)
    if problem is not None:
        return problem
    source_digests = [
        digest for name, digest in sources.items() if name not in {_GRAPH_JOB, "equiv_miter.v"}
    ]
    for name, key in (
        ("cosim/simulation.sv", "dut_sha256"),
        ("formal/graph_reference.sv", "reference_sha256"),
    ):
        digest = graph.get(key)
        if digest is None or digest != manifest.get(name, {}).get("sha256"):
            return f"graph proof replay digest does not match {name}"
        if digest not in source_digests:
            return f"graph proof replay input does not match {name}"
        source_digests.remove(digest)
    return None


def formal_replay_problem(
    report_bytes: bytes | None,
    graph_bytes: bytes | None,
    manifest: Mapping[str, Mapping[str, Any]],
    jobs: Mapping[str, bytes],
) -> str | None:
    """Return the first inconsistency between verified job metadata and members.

    Inspect the verified bytes of each retained SymbiYosys job. Paths in proof
    reports are compared as names and never opened. Legacy reports without
    retained inputs remain valid.
    """
    members = {
        name: entry["sha256"] for name, entry in manifest.items() if name.startswith(REPLAY_PREFIX)
    }
    if report_bytes is not None:
        try:
            report = json.loads(report_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return f"{FORMAL_REPORT} is not valid JSON"
        if not isinstance(report, dict) or not isinstance(report.get("jobs"), list):
            return f"{FORMAL_REPORT} must contain a jobs array"
        for job in report["jobs"]:
            if not isinstance(job, dict):
                return "formal job record must be an object"
            if "replay" in job:
                problem = _compare_job(job, members, jobs)
                if problem is not None:
                    return problem
    if graph_bytes is not None:
        problem = _compare_graph_job(graph_bytes, members, manifest, jobs)
        if problem is not None:
            return problem
    return f"unreferenced formal replay member: {min(members)}" if members else None


def _formal_log_problem(
    record: Mapping[str, Any],
    logs: Mapping[str, bytes],
    manifest: Mapping[str, Mapping[str, Any]],
) -> str | None:
    """Check one library job outcome against the retained SymbiYosys output."""
    log = record.get("log")
    status = record.get("status")
    verdict = record.get("verdict")
    if log is None:
        if (status == "unavailable" and verdict is None) or (
            status == "run" and verdict == "TIMEOUT"
        ):
            return None
        return "formal job outcome has no solver log"

    if (
        status != "run"
        or not isinstance(log, str)
        or log != f"formal/{record.get('module')}.log"
        or log not in logs
        or record.get("log_sha256") != manifest[log]["sha256"]
    ):
        return "formal solver log does not match the recorded job"
    try:
        logged_outcome = parse_verdict(logs[log].decode("utf-8"))
    except UnicodeDecodeError:
        return "formal solver log is not UTF-8"
    if (
        type(record.get("rc")) is not int
        or logged_outcome != (verdict, record["rc"])
        or (
            verdict == "PASS"
            and (
                record["rc"] != 0
                or type(record.get("returncode")) is not int
                or record["returncode"] != 0
            )
        )
    ):
        return "formal job outcome does not match the solver log"
    return None
