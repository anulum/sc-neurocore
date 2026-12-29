# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — PnR host path confinement and sibling-overwrite prevention tests

"""Verify that Studio PnR routes and workers confine netlist reads and never overwrite host siblings.

Tests use real temporary directories, real symlinks, real POSIX FIFOs, and the
real FastAPI application without test doubles.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest


from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings
from sc_neurocore.studio.platform.jobs import StudioJobContext
from sc_neurocore.studio.platform.synthesis_process import run_pnr_process_task
from sc_neurocore.studio.synthesis import (
    pnr_netlist_relative_path_for_job,
    run_pnr,
    validate_pnr_job_id,
    validate_pnr_relative_path,
)
from tools.host_limits import time_limit


def _client_with_job_root(tmp_path: Path) -> tuple[Path, TestClient]:
    """Create a real Studio TestClient backed by a fresh temporary job root.

    Parameters
    ----------
    tmp_path : Path
        Temporary test root directory.

    Returns
    -------
    tuple of Path and TestClient
        The confined Studio jobs root directory and configured HTTP client.
    """
    jobs_root = tmp_path / "jobs"
    jobs_root.mkdir(parents=True, exist_ok=True)
    settings = StudioRuntimeSettings(
        job_root_path=str(jobs_root),
        job_default_timeout_seconds=time_limit(120),
    )
    app = create_app(settings)
    client = TestClient(app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"})
    return jobs_root, client


@pytest.mark.parametrize(
    "hostile_path",
    [
        "/etc/passwd.json",
        "~/secret.json",
        "../outside.json",
        "job_a/../../outside.json",
        "job_a\\..\\outside.json",
        "job_a/net\x00list.json",
        "job_a/net\nlist.json",
        "C:secret.json",
        "job_a/.studio_process_payload.json",
        ".locks/netlist.json",
        "job_a//netlist.json",
        "job_a/design.txt",
    ],
    ids=[
        "absolute",
        "tilde",
        "parent-dotdot",
        "nested-dotdot",
        "backslash",
        "nul-byte",
        "newline-control",
        "drive-prefix",
        "hidden-file",
        "hidden-dir",
        "empty-segment",
        "non-json-suffix",
    ],
)
def test_pnr_route_refuses_unconfined_paths_with_422_and_no_path_echo(
    tmp_path: Path, hostile_path: str
) -> None:
    """Unconfined, hidden, control-char, or non-JSON paths are refused at the HTTP boundary.

    Parameters
    ----------
    tmp_path : Path
        Temporary test directory.
    hostile_path : str
        Unconfined path payload under test.
    """
    _, client = _client_with_job_root(tmp_path)
    response = client.post(
        "/api/synth/pnr",
        json={"json_path": hostile_path, "target": "ice40"},
    )
    assert response.status_code == 422
    assert str(tmp_path) not in response.text
    assert "/etc/passwd" not in response.text
    assert ".studio_process_payload" not in response.text


def test_pnr_route_refuses_existing_host_file_outside_job_root(tmp_path: Path) -> None:
    """An existing .json file outside the Studio job root cannot be probed or read via HTTP."""
    outside = tmp_path / "outside_secret.json"
    outside.write_text('{"modules": {}}', encoding="utf-8")
    _, client = _client_with_job_root(tmp_path)

    response = client.post(
        "/api/synth/pnr",
        json={"json_path": str(outside), "target": "ice40"},
    )
    assert response.status_code == 422
    assert str(tmp_path) not in response.text
    assert "outside_secret.json" not in response.text


def test_pnr_route_refuses_ambiguous_job_id_and_json_path(tmp_path: Path) -> None:
    """Providing both job_id and json_path is rejected with HTTP 422."""
    _, client = _client_with_job_root(tmp_path)
    response = client.post(
        "/api/synth/pnr",
        json={
            "job_id": "sj_demo_01",
            "json_path": "sj_demo_01/synthesis/terminal-netlist.json",
            "target": "ice40",
        },
    )
    assert response.status_code == 422


def test_pnr_worker_refuses_parent_directory_and_leaf_symlink_escapes(tmp_path: Path) -> None:
    """Both leaf symlinks and symlinked parent directories under jobs_root are refused."""
    jobs_root = tmp_path / "jobs"
    jobs_root.mkdir()
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    outside_json = outside_dir / "secret.json"
    outside_json.write_text("{}", encoding="utf-8")

    # Symlinked parent directory inside jobs_root pointing outside
    link_dir = jobs_root / "sj_linked"
    link_dir.symlink_to(outside_dir)

    # Leaf symlink inside a real job directory pointing outside
    real_job = jobs_root / "sj_real" / "synthesis"
    real_job.mkdir(parents=True)
    leaf_link = real_job / "netlist.json"
    leaf_link.symlink_to(outside_json)

    worker_dir = jobs_root / "sj_worker"
    worker_dir.mkdir()
    context = StudioJobContext(
        job_id="sj_worker",
        work_dir=worker_dir,
        cancel_event=threading.Event(),
        max_artifact_bytes=1024 * 1024,
    )

    parent_escape = run_pnr_process_task(
        context,
        {"json_path": "sj_linked/secret.json", "target": "ice40"},
    )
    assert parent_escape["success"] is False
    assert "symlink" in str(parent_escape.get("error", "")).lower()
    assert str(tmp_path) not in str(parent_escape.get("error", ""))
    assert "outside" not in str(parent_escape.get("error", ""))

    leaf_escape = run_pnr_process_task(
        context,
        {"json_path": "sj_real/synthesis/netlist.json", "target": "ice40"},
    )
    assert leaf_escape["success"] is False
    assert "symlink" in str(leaf_escape.get("error", "")).lower()
    assert str(tmp_path) not in str(leaf_escape.get("error", ""))


def test_run_pnr_confined_refuses_symlinks_fifo_bad_utf8_oversize_and_preserves_siblings(
    tmp_path: Path,
) -> None:
    """Confined run_pnr enforces O_NOFOLLOW, non-blocking regular-file checks, and fresh temp outputs."""
    jobs_root = tmp_path / "jobs"
    jobs_root.mkdir()

    # Missing file -> path-free error
    missing = run_pnr("sj_missing/synthesis/terminal-netlist.json", "ice40", allowed_root=jobs_root)
    assert missing["success"] is False
    assert str(tmp_path) not in missing["error"]

    # Outside file refused even if directly passed to run_pnr with allowed_root
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    outside = outside_dir / "host_file.json"
    outside.write_text("{}", encoding="utf-8")
    escaped = run_pnr(str(outside), "ice40", allowed_root=jobs_root)
    assert escaped["success"] is False
    assert str(tmp_path) not in escaped["error"]

    # Symlinked parent directory under allowed_root refused via O_NOFOLLOW
    (jobs_root / "sj_escape_dir").symlink_to(outside_dir)
    parent_symlink = run_pnr("sj_escape_dir/host_file.json", "ice40", allowed_root=jobs_root)
    assert parent_symlink["success"] is False
    assert "symlink" in parent_symlink["error"].lower()
    assert str(tmp_path) not in parent_symlink["error"]

    # Invalid UTF-8 bytes refused cleanly without unhandled UnicodeDecodeError
    bad_dir = jobs_root / "sj_bad" / "synthesis"
    bad_dir.mkdir(parents=True)
    (bad_dir / "binary.json").write_bytes(b"\xff\xfe\xfd")
    bad_utf8 = run_pnr("sj_bad/synthesis/binary.json", "ice40", allowed_root=jobs_root)
    assert bad_utf8["success"] is False
    assert "UTF-8 JSON" in bad_utf8["error"]
    assert str(tmp_path) not in bad_utf8["error"]

    # Oversized >16 MiB sparse file refused without reading unbounded memory
    oversized = bad_dir / "oversized.json"
    with oversized.open("wb") as handle:
        handle.truncate(16 * 1024 * 1024 + 1)
    too_big = run_pnr("sj_bad/synthesis/oversized.json", "ice40", allowed_root=jobs_root)
    assert too_big["success"] is False
    assert "16 MiB" in too_big["error"]
    assert str(tmp_path) not in too_big["error"]

    # POSIX FIFO refused immediately without blocking
    if hasattr(os, "mkfifo"):
        fifo_path = bad_dir / "pipe.json"
        os.mkfifo(fifo_path)
        fifo_res = run_pnr("sj_bad/synthesis/pipe.json", "ice40", allowed_root=jobs_root)
        assert fifo_res["success"] is False
        assert "regular file" in fifo_res["error"]
        assert str(tmp_path) not in fifo_res["error"]

    # Pre-existing sibling .asc next to a confined netlist must never be overwritten
    job_synth = jobs_root / "sj_keep" / "synthesis"
    job_synth.mkdir(parents=True)
    netlist = job_synth / "terminal-netlist.json"
    netlist.write_text('{"modules": {}}', encoding="utf-8")
    sentinel_asc = job_synth / "terminal-netlist.asc"
    sentinel_asc.write_text("DO_NOT_OVERWRITE", encoding="utf-8")

    result = run_pnr(
        "sj_keep/synthesis/terminal-netlist.json",
        "ice40",
        allowed_root=jobs_root,
    )
    assert "success" in result
    assert sentinel_asc.read_text(encoding="utf-8") == "DO_NOT_OVERWRITE"
    assert str(tmp_path) not in json.dumps(result)


def test_pnr_route_accepts_opaque_job_id_and_refuses_hostile_job_id(tmp_path: Path) -> None:
    """Opaque job_id resolves strictly to <jobs_root>/<job_id>/synthesis/terminal-netlist.json."""
    jobs_root, client = _client_with_job_root(tmp_path)

    for bad_id in ("../escape", "sj/nested", ".hidden", "", "a b", "sj\x00x"):
        bad = client.post("/api/synth/pnr", json={"job_id": bad_id, "target": "ice40"})
        assert bad.status_code == 422

    synth_dir = jobs_root / "sj_demo_01" / "synthesis"
    synth_dir.mkdir(parents=True)
    (synth_dir / "terminal-netlist.json").write_text('{"modules": {}}', encoding="utf-8")
    sentinel = synth_dir / "terminal-netlist.asc"
    sentinel.write_text("SENTINEL", encoding="utf-8")

    ok = client.post("/api/synth/pnr", json={"job_id": "sj_demo_01", "target": "ice40"})
    assert ok.status_code == 200
    payload = ok.json()
    assert "success" in payload
    assert str(tmp_path) not in json.dumps(payload)
    assert sentinel.read_text(encoding="utf-8") == "SENTINEL"


def test_direct_run_pnr_preserves_siblings_and_refuses_symlinks_without_path_leak(
    tmp_path: Path,
) -> None:
    """Direct library run_pnr also stages outputs in a fresh temp dir and hides host paths."""
    netlist = tmp_path / "design.json"
    netlist.write_text('{"modules": {}}', encoding="utf-8")
    sentinel = tmp_path / "design.asc"
    sentinel.write_text("KEEP_DIRECT", encoding="utf-8")

    result = run_pnr(str(netlist), "ice40")
    assert "success" in result
    assert sentinel.read_text(encoding="utf-8") == "KEEP_DIRECT"
    assert str(tmp_path) not in json.dumps(result)

    link = tmp_path / "link.json"
    link.symlink_to(netlist)
    symlink_res = run_pnr(str(link), "ice40")
    assert symlink_res["success"] is False
    assert "symlink" in symlink_res["error"].lower()
    assert str(tmp_path) not in symlink_res["error"]


def test_pnr_validators_and_edge_cases_cover_all_confinement_branches(tmp_path: Path) -> None:
    """Validators, worker job_id resolution, non-dir parents, unreadable files, and output_dir work cleanly."""
    assert validate_pnr_job_id("sj_ok_01") == "sj_ok_01"
    assert (
        pnr_netlist_relative_path_for_job("sj_ok_01") == "sj_ok_01/synthesis/terminal-netlist.json"
    )
    with pytest.raises(ValueError, match="opaque identifier"):
        validate_pnr_job_id(123)
    for bad_rel in ("", 123, "a" * 513 + ".json", "a/" * 17 + "net.json"):
        with pytest.raises(ValueError):
            validate_pnr_relative_path(bad_rel)

    # Unavailable allowed_root
    missing_root = tmp_path / "does_not_exist_root"
    assert run_pnr("sj/design.json", "ice40", allowed_root=missing_root)["success"] is False

    # Unsupported PnR target
    assert run_pnr("sj/design.json", "xilinx", allowed_root=tmp_path)["success"] is False

    jobs_root = tmp_path / "jobs"
    jobs_root.mkdir()

    # Non-directory parent segment under jobs_root -> ENOTDIR on non-symlink
    (jobs_root / "not_a_dir").write_text("file", encoding="utf-8")
    non_dir_parent = run_pnr("not_a_dir/design.json", "ice40", allowed_root=jobs_root)
    assert non_dir_parent["success"] is False
    assert "regular file" in non_dir_parent["error"]

    # Direct library rejections (empty, tilde, non-json, missing parent, non-object JSON)
    assert run_pnr("", "ice40")["success"] is False
    assert run_pnr("~/home.json", "ice40")["success"] is False
    assert run_pnr(str(tmp_path / "plain.txt"), "ice40")["success"] is False
    assert run_pnr(str(tmp_path / "no_parent" / "design.json"), "ice40")["success"] is False
    arr_json = tmp_path / "arr.json"
    arr_json.write_text("[]", encoding="utf-8")
    assert run_pnr(str(arr_json), "ice40")["error"] == "PnR input JSON must be an object"

    # Unreadable file inside jobs_root (only assert on non-root POSIX where chmod 000 denies open)
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        unreadable_dir = jobs_root / "sj_perm" / "synthesis"
        unreadable_dir.mkdir(parents=True)
        unreadable = unreadable_dir / "locked.json"
        unreadable.write_text("{}", encoding="utf-8")
        unreadable.chmod(0o000)
        try:
            denied = run_pnr("sj_perm/synthesis/locked.json", "ice40", allowed_root=jobs_root)
            assert denied["success"] is False
            assert denied["error"] == "PnR input cannot be opened"
        finally:
            unreadable.chmod(0o644)

    # Direct in-process worker execution via opaque job_id + explicit output_dir isolation
    synth_dir = jobs_root / "sj_jobid" / "synthesis"
    synth_dir.mkdir(parents=True)
    (synth_dir / "terminal-netlist.json").write_text('{"modules": {}}', encoding="utf-8")
    worker_dir = jobs_root / "sj_worker_jobid"
    worker_dir.mkdir()
    context = StudioJobContext(
        job_id="sj_worker_jobid",
        work_dir=worker_dir,
        cancel_event=threading.Event(),
        max_artifact_bytes=1024 * 1024,
    )
    job_res = run_pnr_process_task(context, {"job_id": "sj_jobid", "target": "ice40"})
    assert "success" in job_res
    assert str(tmp_path) not in json.dumps(job_res)

    out_dir = tmp_path / "private_out"
    out_dir.mkdir()
    out_res = run_pnr(
        "sj_jobid/synthesis/terminal-netlist.json",
        "ice40",
        allowed_root=jobs_root,
        output_dir=out_dir,
    )
    assert "success" in out_res
    assert str(out_dir) not in json.dumps(out_res)


def test_synthesis_process_import_avoids_catalogue_and_nir_cold_start_overhead() -> None:
    """Verify isolated synthesis/PnR worker import avoids eager catalogue or NIR imports."""
    src_dir = Path(__file__).resolve().parents[1] / "src"
    probe = (
        "import sys; "
        "import sc_neurocore.studio.platform.synthesis_process; "
        "heavy = [m for m in ('sc_neurocore.studio.platform.evidence_bundle', "
        "'sc_neurocore.studio.model_catalogue', 'nir', 'h5py') if m in sys.modules]; "
        "assert not heavy, f'unexpected eager imports: {heavy}'"
    )
    env = {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(src_dir),
    }
    result = subprocess.run(
        [sys.executable, "-c", probe],
        env=env,
        capture_output=True,
        text=True,
        timeout=time_limit(600),
        check=False,
    )
    assert result.returncode == 0, result.stderr
