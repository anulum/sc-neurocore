# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Consistency of formal replay records

"""Bind replay metadata to the verified members of a compiler evidence packet."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Any

FORMAL_REPORT = "formal/formal.json"
REPLAY_PREFIX = "formal/replay/"


def _relative_path(value: object) -> PurePosixPath | None:
    """Read an unambiguous portable path relative to the replay root."""
    if not isinstance(value, str) or any(character in value for character in "\\:\x00"):
        return None
    path = PurePosixPath(value)
    if path.is_absolute() or path.as_posix() != value or ".." in path.parts:
        return None
    return path


def _compare_job(record: Mapping[str, Any], members: dict[str, str]) -> str | None:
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
    return None


def formal_replay_problem(
    report_bytes: bytes | None, manifest: Mapping[str, Mapping[str, Any]]
) -> str | None:
    """Return the first inconsistency between verified job metadata and members.

    Report paths are compared as names. They are never opened by this check.
    A legacy report without retained inputs remains valid.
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
                problem = _compare_job(job, members)
                if problem is not None:
                    return problem
    return f"unreferenced formal replay member: {min(members)}" if members else None
