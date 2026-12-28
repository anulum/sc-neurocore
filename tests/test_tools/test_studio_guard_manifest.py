# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio guard register and source agreement

"""Require the branch command to reject drift in either register or its source."""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from tools.host_limits import time_limit
from tools.studio_guard_manifest import expectations

ROOT = Path(__file__).resolve().parents[2]
STUDIO = "src/sc_neurocore/studio/"
PIPELINE = STUDIO + "platform/pipeline_process.py"
STORAGE = STUDIO + "platform/storage_seed_files.py"
SCAN = STUDIO + "model_scan.py"
ACTION = STUDIO + "api/adaptive_precision.py"
EXPORT = STUDIO + "api/export.py"
MANIFEST = Path("tests/fixtures/studio_guard_manifest.json")
REGISTER = Path("tests/fixtures/coverage_exclusions.json")
MARK = "  # pragma: no cover - named invariant"


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """Copy both actual registers and the files whose guards these tests move."""
    for name in (MANIFEST, REGISTER, PIPELINE, STORAGE, SCAN, ACTION, EXPORT):
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    return tmp_path


def _reject(root: Path, reason: str, *sources: str) -> None:
    """Reject the inputs before opening the producer or creating the output directory."""
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.studio_branch_gate",
            *(word for name in sources for word in ("--source", name)),
            "--producer",
            "unmeasured",
            "--output",
            "reports",
        ],
        cwd=root,
        env=dict(os.environ, PYTHONPATH=str(ROOT)),
        capture_output=True,
        text=True,
        timeout=time_limit(60),
    )
    assert result.returncode == 1 and not result.stdout
    assert result.stderr.startswith("Studio branch check failed: "), result.stderr
    assert reason in result.stderr, result.stderr
    assert not (root / "reports").exists()


def _replace(file: Path, old: str, new: str) -> None:
    """Change one construct in a copy while keeping the program valid Python."""
    original = file.read_text(encoding="utf-8")
    assert original.count(old) == 1
    changed = original.replace(old, new)
    compile(changed, str(file), "exec")
    file.write_text(changed, encoding="utf-8")


def _line(path: str, text: str) -> int:
    """Locate the live clause independently of its recorded relative coordinates."""
    lines = (ROOT / path).read_text(encoding="utf-8").splitlines()
    (number,) = [n for n, line in enumerate(lines, 1) if text in line]
    return number


def test_nested_marker_handler_and_partial_outcome_have_distinct_costs() -> None:
    """Count a marked body once, preserve its header and never hide a partial line."""
    guards = expectations([STORAGE, EXPORT, SCAN])
    write = _line(STORAGE, "if written is None or written <= 0:")
    handler = _line(EXPORT, "except WebSocketDisconnect:" + MARK)
    scan = _line(SCAN, "if isinstance(pattern, str):  # pragma: no branch")
    assert guards[STORAGE].excluded == {write, write + 1}
    assert guards[STORAGE].missing == {write + 1}
    assert guards[STORAGE].edges == {(write, write + 1)}
    assert guards[EXPORT].headers == {_line(EXPORT, "await ws_progress_handler(websocket)")}
    assert guards[EXPORT].missing == {handler, handler + 1}
    assert not guards[EXPORT].edges
    assert guards[SCAN].partial == {scan}
    assert (scan, _line(SCAN, 'if pattern == "error":')) in guards[SCAN].edges
    assert scan not in guards[SCAN].excluded | guards[SCAN].missing


@pytest.mark.parametrize(
    ("names", "message"),
    [
        ((PIPELINE, PIPELINE), "expected distinct Studio sources"),
        (("tools/studio_branch_gate.py",), "invalid Studio source"),
        ((STUDIO + "model_scan.json",), "invalid Studio source"),
        ((STUDIO + "platform/../model_scan.py",), "invalid Studio source"),
    ],
    ids=["repeated", "outside-studio", "not-python", "parent-component"],
)
def test_source_selection(checkout: Path, names: tuple[str, ...], message: str) -> None:
    """Do not deduplicate or widen the requested Studio sources."""
    _reject(checkout, message, *names)


@pytest.mark.parametrize("change", ["manifest-only", "register-only", "duplicate-both"])
def test_manifest_must_agree_even_outside_selection(checkout: Path, change: str) -> None:
    """A missing or repeated pipeline licence also invalidates the scan measurement."""
    manifest = json.loads((checkout / MANIFEST).read_bytes())
    register = json.loads((checkout / REGISTER).read_bytes())
    licensed = register["licensed"]
    (clause,) = [row for row in manifest if row["path"] == PIPELINE]
    (entry,) = [row for row in licensed if row["path"] == PIPELINE]
    if change == "manifest-only":
        licensed.remove(entry)
    elif change == "register-only":
        manifest.remove(clause)
    else:
        manifest.append(clause)
        licensed.append(entry)
    (checkout / MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    (checkout / REGISTER).write_text(json.dumps(register), encoding="utf-8")
    _reject(checkout, "register and manifest differ or contain duplicates", SCAN)


def test_invalid_offsets_outside_the_selected_source(checkout: Path) -> None:
    """An invalid coordinate elsewhere in the same register invalidates this run too."""
    path = checkout / MANIFEST
    manifest = json.loads(path.read_bytes())
    (entry,) = [row for row in manifest if row["path"] == PIPELINE]
    assert entry["lines"] == [1]
    entry["lines"] = [True]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    _reject(checkout, f"{PIPELINE}: expected integer offsets for lines", SCAN)


@pytest.mark.parametrize(
    ("path", "field", "value", "reason"),
    [
        (PIPELINE, "form", "if-Return", "changed guard clause"),
        (PIPELINE, "lines", [2], "guard lines differ from clause"),
        (PIPELINE, "edges", [[-1, 1]], "guard edge differs from clause"),
        (STORAGE, "nested_markers", [], "changed guard clause"),
        (SCAN, "edges", [], "expected one partial outcome"),
        (SCAN, "edges", [[1, 2]], "expected one partial outcome"),
        (EXPORT, "edges", [[0, 1]], "guard edge differs from clause"),
        (PIPELINE, "lines", [True], "integer offsets"),
        (PIPELINE, "lines", [1.0], "integer offsets"),
        (PIPELINE, "lines", "1", "integer offsets"),
        (STORAGE, "nested_markers", [True], "integer offsets"),
        (PIPELINE, "edges", [[False, True]], "integer offsets"),
        (PIPELINE, "edges", [[0.0, 1.0]], "integer offsets"),
        (SCAN, "edges", [[0, 2, 3]], "integer offsets"),
        (SCAN, "edges", [0, 2], "integer offsets"),
        (SCAN, "edges", None, "integer offsets"),
    ],
    ids=[
        "form",
        "offset",
        "origin",
        "nested",
        "no-partial",
        "partial-origin",
        "handler-edge",
        "boolean-line",
        "decimal-line",
        "text-line",
        "boolean-marker",
        "boolean-edge",
        "decimal-edge",
        "triple",
        "flat",
        "null",
    ],
)
def test_clause_contract(checkout: Path, path: str, field: str, value: object, reason: str) -> None:
    """Change one recorded property without changing the source or the licence."""
    manifest = json.loads((checkout / MANIFEST).read_bytes())
    (clause,) = [
        row
        for row in manifest
        if row["path"] == path and (path != SCAN or row["form"] == "partial")
    ]
    assert json.dumps(clause[field]) != json.dumps(value)
    clause[field] = value
    (checkout / MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    _reject(checkout, reason, path)


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        (MARK, "", "stale guard entries"),
        ("if not isinstance(raw_result, dict):", "if raw_result is None:", "unregistered guard"),
        ("must be a JSON object.", "is not an object.", "changed guard clause"),
    ],
    ids=["removed-marker", "condition", "body"],
)
def test_source_changed_since_registration(checkout: Path, old: str, new: str, reason: str) -> None:
    """The licence stays with the original body, condition and enclosing function."""
    _replace(checkout / PIPELINE, old, new)
    _reject(checkout, reason, PIPELINE)


def test_module_marker_has_no_enclosing_function(checkout: Path) -> None:
    """A marker at module scope cannot borrow a registered function."""
    source = checkout / PIPELINE
    with source.open("a", encoding="utf-8") as stream:
        stream.write(
            f'\nif not PIPELINE_PROCESS_TASK:{MARK}\n    raise ValueError("missing task")\n'
        )
    _reject(checkout, "guard outside a function", PIPELINE)


def test_fallback_needs_a_controlling_branch(checkout: Path) -> None:
    """The old final refusal cannot still be exempt after an intervening statement."""
    clause = '    raise ValueError(f"unrunnable preset endpoint {endpoint}")'
    _replace(checkout / ACTION, clause, "    endpoint = str(endpoint)\n" + clause)
    _reject(checkout, "missing controlling condition", ACTION)


@pytest.mark.parametrize(
    ("path", "old", "new", "reason"),
    [
        (
            EXPORT,
            "except WebSocketDisconnect:",
            "except* WebSocketDisconnect:",
            "unexpected exception handler",
        ),
        (
            PIPELINE,
            "if not isinstance(raw_result, dict):",
            "while not isinstance(raw_result, dict):",
            "unsupported guard",
        ),
    ],
    ids=["exception-group", "loop"],
)
def test_licence_cannot_authorize_an_unsupported_construct(
    checkout: Path, path: str, old: str, new: str, reason: str
) -> None:
    """Even agreement on the new statement identity cannot grant a new kind of exception."""
    _replace(checkout / path, old + MARK, new + MARK)
    for name in (REGISTER, MANIFEST):
        data = json.loads((checkout / name).read_bytes())
        rows = data["licensed"] if name == REGISTER else data
        (row,) = [entry for entry in rows if entry["path"] == path]
        assert row["code_sha256"] == sha256(old.encode()).hexdigest()
        row["code_sha256"] = sha256(new.encode()).hexdigest()
        (checkout / name).write_text(json.dumps(data), encoding="utf-8")
    _reject(checkout, reason, path)
