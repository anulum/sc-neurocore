# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio synthesis pnr

"""Focused suite: TestPnREndpoint from former test_studio_synthesis.py."""

from __future__ import annotations

from pathlib import Path

from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings
from tests.studio_synthesis_support import client as client
from tools.host_limits import time_limit


def _confined_pnr_client(tmp_path: Path) -> tuple[Path, TestClient]:
    """Return a Studio TestClient whose job root lives below ``tmp_path``."""
    jobs_root = tmp_path / "jobs"
    jobs_root.mkdir(parents=True, exist_ok=True)
    settings = StudioRuntimeSettings(
        job_root_path=str(jobs_root),
        job_default_timeout_seconds=time_limit(120),
    )
    return jobs_root, TestClient(
        create_app(settings),
        base_url="http://127.0.0.1",
        headers={"sec-fetch-site": "none"},
    )


class TestPnREndpoint:
    """The Studio place-and-route endpoint and its input checks."""

    def test_pnr_requires_json_path(self, client: TestClient) -> None:
        """A place-and-route request without a netlist path or job ID is rejected with 422."""
        r = client.post("/api/synth/pnr", json={"target": "ice40"})
        assert r.status_code == 422

    def test_pnr_empty_path_rejected(self, client: TestClient) -> None:
        """An empty netlist path is rejected with 422."""
        r = client.post("/api/synth/pnr", json={"json_path": "", "target": "ice40"})
        assert r.status_code == 422

    def test_pnr_nonexistent_path(self, tmp_path: Path) -> None:
        """A missing confined netlist reports failure without leaking host paths."""
        _, confined_client = _confined_pnr_client(tmp_path)
        r = confined_client.post(
            "/api/synth/pnr",
            json={"json_path": "sj_missing/synthesis/terminal-netlist.json", "target": "ice40"},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["success"] is False
        assert "does not exist" in data["error"]
        assert str(tmp_path) not in data["error"]

    def test_pnr_rejects_non_json_input(self, tmp_path: Path) -> None:
        """A confined netlist that is not a JSON file is refused at the HTTP boundary."""
        jobs_root, confined_client = _confined_pnr_client(tmp_path)
        job_dir = jobs_root / "sj_txt" / "synthesis"
        job_dir.mkdir(parents=True)
        (job_dir / "design.txt").write_text("not a netlist", encoding="utf-8")
        r = confined_client.post(
            "/api/synth/pnr",
            json={"json_path": "sj_txt/synthesis/design.txt", "target": "ice40"},
        )
        assert r.status_code == 422
        assert ".json netlist" in r.json()["detail"]

    def test_pnr_rejects_directory_input(self, tmp_path: Path) -> None:
        """A directory inside the job root is refused as a netlist."""
        jobs_root, confined_client = _confined_pnr_client(tmp_path)
        directory = jobs_root / "sj_dir" / "synthesis" / "dir_as_input.json"
        directory.mkdir(parents=True)
        r = confined_client.post(
            "/api/synth/pnr",
            json={"json_path": "sj_dir/synthesis/dir_as_input.json", "target": "ice40"},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["success"] is False
        assert "not a regular file" in data["error"]

    def test_pnr_rejects_non_json_payload(self, tmp_path: Path) -> None:
        """A confined netlist that is not valid UTF-8 JSON is refused."""
        jobs_root, confined_client = _confined_pnr_client(tmp_path)
        synth_dir = jobs_root / "sj_badjson" / "synthesis"
        synth_dir.mkdir(parents=True)
        (synth_dir / "invalid.json").write_text("this is not json", encoding="utf-8")
        r = confined_client.post(
            "/api/synth/pnr",
            json={"json_path": "sj_badjson/synthesis/invalid.json", "target": "ice40"},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["success"] is False
        assert "valid UTF-8 JSON" in data["error"]

    def test_pnr_rejects_non_object_json_payload(self, tmp_path: Path) -> None:
        """A confined netlist whose JSON is not an object is refused."""
        jobs_root, confined_client = _confined_pnr_client(tmp_path)
        synth_dir = jobs_root / "sj_array" / "synthesis"
        synth_dir.mkdir(parents=True)
        (synth_dir / "array_payload.json").write_text("[]", encoding="utf-8")
        r = confined_client.post(
            "/api/synth/pnr",
            json={"json_path": "sj_array/synthesis/array_payload.json", "target": "ice40"},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["success"] is False
        assert "must be an object" in data["error"]

    def test_pnr_rejects_symlink_input(self, tmp_path: Path) -> None:
        """A symlinked netlist inside the job root is refused."""
        jobs_root, confined_client = _confined_pnr_client(tmp_path)
        synth_dir = jobs_root / "sj_symlink" / "synthesis"
        synth_dir.mkdir(parents=True)
        target = synth_dir / "netlist.json"
        target.write_text("{}", encoding="utf-8")
        symlink = synth_dir / "netlist_link.json"
        symlink.symlink_to(target)
        r = confined_client.post(
            "/api/synth/pnr",
            json={"json_path": "sj_symlink/synthesis/netlist_link.json", "target": "ice40"},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["success"] is False
        assert "must not be a symlink" in data["error"]
