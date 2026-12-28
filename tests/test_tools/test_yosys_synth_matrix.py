# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hosted synthesis partition and resource report contracts

"""Exercise the native synthesis shards and recombine actual measurements."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

from tools import host_limits
from tools import yosys_synth as tool
from tools.yosys_synth_report import merge_reports


def test_hosted_shards_cover_each_top_once() -> None:
    """The workflow distributes every top and collects all outputs in a fresh directory."""
    workflow = tool.REPO_ROOT / ".github/workflows/yosys-synth.yml"
    jobs = yaml.safe_load(workflow.read_text())["jobs"]
    job = jobs["synthesize-part"]
    shards = job["strategy"]["matrix"]["shard"]
    assert shards == list(range(1, len(shards) + 1))
    assert job["strategy"]["fail-fast"] is False
    assert job["needs"] == ["hdl-toolchain"]
    collector = jobs["synthesize"]
    assert collector["needs"] == ["hdl-toolchain", "synthesize-part"]
    assert "needs." not in collector["if"]
    assert "needs.hdl-toolchain.result" in str(collector["steps"])
    assert "needs.synthesize-part.result" in str(collector["steps"])
    assert "merge-multiple" not in str(collector["steps"])
    assert "1.." + str(len(shards)) + "}" in str(collector["steps"])
    steps = [step.get("run", "") for step in job["steps"]]
    (command,) = [line for line in steps if "tools/yosys_synth.py" in line]
    assert "--shard" in command and "--allow-skips" not in command
    assert "--merge" in str(jobs["synthesize"]["steps"])
    plan = [tool.synthesis_shard(f"{i}/{len(shards)}") for i in shards]
    assert all(plan)
    assert ["sc_softmax_attention"] in plan
    assert ["sc_shd_event_axi"] in plan
    assert sorted(top for part in plan for top in part) == sorted(tool.MODULES)
    for part in plan:
        assert [top for top in tool.MODULES if top in part] == part
        assert (
            len(
                set(part)
                & {
                    "sc_block_floating_dense",
                    "sc_dense_folded_q88_core",
                    "sc_mixed_precision_dense",
                    "sc_aer_router",
                }
            )
            <= 1
        )


@pytest.mark.parametrize("shard", ["0/8", "9/8", "2", "abc/8", "1/0", "1/99999"])
def test_invalid_shard_is_refused(shard: str) -> None:
    """Reject malformed or empty shards before starting any tool.

    Parameters
    ----------
    shard : str
        Out-of-range or malformed selection.
    """
    with pytest.raises(SystemExit) as rejected:
        tool.main(["--shard", shard])
    assert rejected.value.code == 2


def test_native_single_top_shard(tmp_path: Path) -> None:
    """Select exactly the requested partition for actual Xilinx mapping.

    Parameters
    ----------
    tmp_path : Path
        Fresh location for this worker's report.
    """
    count = len(tool.MODULES)
    selected = next(
        f"{i}/{count}"
        for i in range(1, count + 1)
        if tool.synthesis_shard(f"{i}/{count}") == ["sc_lif_neuron"]
    )
    report = tmp_path / "worker.json"
    assert tool.main(["--shard", selected, "--json", str(report)]) == 0
    (row,) = json.loads(report.read_text())["modules"]
    assert row["module"] == "sc_lif_neuron"
    assert row["ok"] and row["luts"] and row["ffs"]


def test_collector_reads_actual_resource_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Restore canonical order from measured rows and refuse damaged reports.

    Parameters
    ----------
    tmp_path : Path
        Isolated worker reports and combined output.
    monkeypatch : pytest.MonkeyPatch
        Arguments and a search path without the synthesis SDK.
    capsys : pytest.CaptureFixture[str]
        Collector diagnostics from the actual command.
    """
    baseline = tool.REPO_ROOT / "benchmarks/results/yosys_synth.json"
    original = json.loads(baseline.read_text())
    measured = {row["module"]: row for row in original["modules"]}
    assert list(measured) == tool.MODULES
    folder = tmp_path / "parts"
    folder.mkdir()
    first, second = folder / "1.json", folder / "2.json"
    output = tmp_path / "merged.json"
    args = ["--merge", str(folder), "--json", str(output), "--markdown"]
    monkeypatch.setenv("PATH", str(tmp_path))
    assert tool.main(args) == 1
    assert "missing" in capsys.readouterr().err.lower()
    rows = [measured[name] for name in tool.synthesis_shard("1/2")]
    other = [measured[name] for name in tool.synthesis_shard("2/2")]
    remainder = {**original, "modules": other}
    second.write_text(json.dumps(remainder))
    worker = {**original, "modules": rows}
    first.write_text(json.dumps(worker))
    assert tool.main(args) == 0
    assert json.loads(output.read_text()) == original
    assert rows[0]["module"] in capsys.readouterr().out
    output.unlink()
    changes: tuple[dict[str, object], ...] = (
        {"modules": rows[1:]},
        {"modules": other},
        {"modules": rows[::-1]},
        {"modules": [{**rows[0], "module": "other_top"}]},
        {"modules": [{**rows[0], "luts": -1}]},
        {"modules": [{**rows[0], "error": []}]},
        {"modules": [{**rows[0], "module": {}}]},
        {"modules": [{**rows[0], "ffs": True}]},
        {"modules": [{**rows[0], "ok": "false"}]},
        {"modules": [{**rows[0], "error": "unexpected"}]},
        {"modules": [None]},
        {"modules": []},
        {"yosys_version": "other"},
        {"sv2v_version": 13},
        {"sv2v_version": " "},
        {"target": "generic"},
    )
    for change in changes:
        first.write_text(json.dumps({**worker, **change}))
        assert tool.main(args) == 1
        assert capsys.readouterr().err
        assert not output.exists()
    for damaged in ("[]", "{", "{}"):
        first.write_text(damaged)
        assert tool.main(args) == 1
        assert capsys.readouterr().err
        assert not output.exists()
    first.unlink()
    assert tool.main(args) == 1
    assert "1.json" in capsys.readouterr().err
    assert not output.exists()
    second.unlink()
    first.write_text(json.dumps({**original, "sv2v_version": ""}))
    assert tool.main(args) == 1
    assert "no sv2v version" in capsys.readouterr().err
    for index in range(2, len(tool.MODULES) + 2):
        (folder / f"{index}.json").symlink_to(first)
    assert tool.main(args) == 1
    assert "more shard files" in capsys.readouterr().err
    assert not output.exists()


def test_collector_retains_real_synthesis_timeout(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fail a complete inventory with a real timeout and preserve the failed row.

    Parameters
    ----------
    tmp_path : Path
        Reports for a real timeout and remaining native measurements.
    capsys : pytest.CaptureFixture[str]
        Worker diagnostics for the expired synthesis.
    """
    name = "sc_lif_neuron"
    worker = tmp_path / "timeout.json"
    assert tool.main(["--module", name, "--json", str(worker)], reference_seconds=1e-9) == 1
    assert "TIMEOUT" in capsys.readouterr().out
    measured = "sc_bitstream_encoder"
    result = tmp_path / "good.json"
    assert tool.main(["--module", measured, "--json", str(result)]) == 0
    repeat = tmp_path / "duplicate.json"
    repeat.write_bytes(worker.read_bytes())
    with pytest.raises(ValueError, match="duplicate module"):
        merge_reports({worker: [name], repeat: [name]}, [name, measured])
    merged = merge_reports({worker: [name], result: [measured]}, [name, measured])
    assert [row.module for row in merged.modules] == [name, measured]
    assert "TIMEOUT:" in tool.format_markdown(merged.modules)
    assert tool.exit_code(merged.modules, allow_skips=True) == 1
    merged.write(tmp_path / "combined.json")
    actual = json.loads((tmp_path / "combined.json").read_text())
    assert actual["modules"] == [
        json.loads(worker.read_text())["modules"][0],
        json.loads(result.read_text())["modules"][0],
    ]


def test_real_workflow_collector_refuses_an_absent_artifact(tmp_path: Path) -> None:
    """One full report in a single download cannot stand in for all workers.

    Parameters
    ----------
    tmp_path : Path
        Isolated runner directory with one actual native report.
    """
    workflow = tool.REPO_ROOT / ".github/workflows/yosys-synth.yml"
    collector = yaml.safe_load(workflow.read_text())["jobs"]["synthesize"]
    command = next(step["run"] for step in collector["steps"] if step.get("id") == "synthesis")
    artifact = tmp_path / "synthesis-parts" / "yosys-synth-part-1"
    artifact.mkdir(parents=True)
    baseline = tool.REPO_ROOT / "benchmarks/results/yosys_synth.json"
    (artifact / "yosys_synth-1.json").write_bytes(baseline.read_bytes())
    run = subprocess.run(
        ["bash", "-e", "-c", command],
        cwd=tool.REPO_ROOT,
        env={**os.environ, "RUNNER_TEMP": str(tmp_path), "PARTS": "success", "SDK": "success"},
        capture_output=True,
        text=True,
        timeout=host_limits.time_limit(30),
    )
    assert run.returncode != 0
    assert "yosys-synth-part-2" in run.stderr
    assert not (tmp_path / "yosys_synth.json").exists()


def test_collector_rejects_duplicate_keys_and_another_trained_network(tmp_path: Path) -> None:
    """Do not allow later values to hide contradictory measurements or a different ROM.

    Parameters
    ----------
    tmp_path : Path
        Copy of the real synthesis report to damage one field at a time.
    """
    source = tool.REPO_ROOT / "benchmarks/results/yosys_synth.json"
    original = source.read_text()
    report = tmp_path / "1.json"
    for key, conflict in (
        ("tool", '"other"'),
        ("ok", "false"),
        ("luts", "-1"),
        ("QUEUE_DEPTH", "2"),
    ):
        marker = f'"{key}":'
        assert marker in original
        report.write_text(original.replace(marker, f"{marker} {conflict}, {marker}", 1))
        with pytest.raises(ValueError, match=rf"1.json.*duplicate.*{key}"):
            merge_reports({report: tool.MODULES}, tool.MODULES)
    data = json.loads(original)
    shd = next(row for row in data["modules"] if row["module"] == "sc_shd_int_core")
    settings = shd["configuration"]
    network = (tool.REPO_ROOT / settings["network"]).read_bytes()
    assert settings["network_sha256"] == hashlib.sha256(network).hexdigest()
    settings["network_sha256"] = hashlib.sha256(network[:-1]).hexdigest()
    report.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="configuration for sc_shd_int_core"):
        merge_reports({report: tool.MODULES}, tool.MODULES)
