# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Formal replay consistency through the packet CLI

"""Check that the retained formal inputs and their manifest agree."""

from __future__ import annotations

import json
import shutil
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.cli import main
from sc_neurocore.safety_cert.evidence import EvidenceBag, EvidenceItem
from sc_neurocore.safety_cert.evidence_packet import (
    FormalTarget,
    export_evidence_packet,
    run_formal_job,
)
from tests.test_evidence_packet import packet as packet
from tests.test_evidence_packet import TOOL_TIMEOUT_S, read_json
from tests.test_ir_equivalence import _DUAL_ENCODER

_REPORT = "formal/formal.json"
_SOURCE = "hdl/sc_bitstream_encoder.v"


def _rebind(packet: Path) -> str:
    """Hash the on-disk bytes so the generic manifest checks can all pass."""
    path = packet / "manifest.json"
    manifest = read_json(path)
    bag = EvidenceBag()
    retained = []
    for entry in manifest["members"]:
        member = packet / entry["path"]
        if member.is_file():
            data = member.read_bytes()
            entry.update(size=len(data), sha256=sha256(data).hexdigest())
            bag.add(
                EvidenceItem(
                    entry["path"], entry["category"], entry["description"], entry["sha256"]
                )
            )
            retained.append(entry)
    digest = bag.content_sha256()
    manifest.update(members=retained, manifest_sha256=digest)
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return digest


def _bind_route_report(packet: Path) -> None:
    """Refresh the report reference when constructing an internally consistent legacy packet."""
    synthesis = packet / "synthesis/synthesis.json"
    data = read_json(synthesis)
    data["place_and_route"]["report_sha256"] = sha256(
        (packet / "synthesis/pnr_report.json").read_bytes()
    ).hexdigest()
    synthesis.write_text(json.dumps(data), encoding="utf-8")
    evidence = packet / "evidence.json"
    summary = read_json(evidence)
    summary["synthesis"] = data
    evidence.write_text(json.dumps(summary), encoding="utf-8")


def _encoder(report: dict[str, Any]) -> dict[str, Any]:
    """Find the encoder job in a real Dense compiler packet."""
    encoder = next(job for job in report["jobs"] if job["module"] == "sc_bitstream_encoder")
    assert isinstance(encoder, dict)
    return encoder


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("invalid-json", "formal/formal.json is not valid JSON"),
        ("missing-report", "required member not listed: formal/formal.json"),
        ("wrong-report", "must contain a jobs array"),
        ("wrong-job-row", "formal job record must be an object"),
        ("wrong-replay", "formal replay metadata and source digests must be objects"),
        ("wrong-sources", "formal replay metadata and source digests must be objects"),
        ("absolute-workdir", "formal replay invocation must use relative paths"),
        ("nested-workdir", "formal replay invocation must use relative paths"),
        ("empty-job", "formal replay invocation must use relative paths"),
        ("parent-job", "formal replay invocation must use relative paths"),
        ("foreign-root", "formal replay root does not match the retained job"),
        ("missing-job", "formal replay job is not a declared input"),
        ("wrong-source-digest", "formal replay source does not match the manifest"),
        ("missing-member", "formal replay source does not match the manifest"),
        ("unclaimed-member", "unreferenced formal replay member"),
        ("ambiguous-source", "formal replay source must be a relative path"),
        ("empty-source", "formal replay source must be a relative path"),
        ("duplicate-job", "formal replay source does not match the manifest"),
    ],
)
def test_verifier_refuses_inconsistent_formal_records_in_a_rehashed_packet(
    packet: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], change: str, message: str
) -> None:
    """Refuse inconsistent contents even with a matching external manifest digest."""
    copy = tmp_path / "copy"
    shutil.copytree(packet, copy)
    report_path = copy / _REPORT
    report = read_json(report_path)
    job = _encoder(report)
    replay, sources = job["replay"], job["sources_sha256"]

    if change == "invalid-json":
        report_path.write_bytes(b"broken JSON")
    elif change == "missing-report":
        report_path.unlink()
    else:
        if change == "wrong-report":
            report["jobs"] = {}
        elif change == "wrong-job-row":
            report["jobs"].append(None)
        elif change == "wrong-replay":
            job["replay"] = None
        elif change == "wrong-sources":
            job["sources_sha256"] = []
        elif change == "absolute-workdir":
            replay["workdir"] = "/hdl/formal"
        elif change == "nested-workdir":
            replay["workdir"] = "hdl//formal"
        elif change == "empty-job":
            replay["job"] = "."
        elif change == "parent-job":
            replay["job"] = "../sc_bitstream_encoder.sby"
        elif change == "foreign-root":
            replay["root"] = "formal/replay/another-job"
        elif change == "missing-job":
            del sources["hdl/formal/sc_bitstream_encoder.sby"]
        elif change == "wrong-source-digest":
            sources[_SOURCE] = "0" * 64
        elif change == "missing-member":
            (copy / replay["root"] / _SOURCE).unlink()
        elif change == "unclaimed-member":
            del sources[_SOURCE]
        elif change == "ambiguous-source":
            sources["C:small.v"] = sources[_SOURCE]
        elif change == "empty-source":
            sources["."] = sources[_SOURCE]
        elif change == "duplicate-job":
            report["jobs"].append(job)
        report_path.write_text(json.dumps(report), encoding="utf-8")

    digest = _rebind(copy)
    assert main(["evidence-packet", "verify", str(copy), "--expected-manifest-sha256", digest]) == 1
    assert message in capsys.readouterr().out


def test_legacy_formal_hash_records_without_replay_still_verify(
    packet: Path, tmp_path: Path
) -> None:
    """Accept the original hash-only formal report compatibility path."""
    copy = tmp_path / "legacy"
    shutil.copytree(packet, copy)
    report_path = copy / _REPORT
    report = read_json(report_path)
    for job in report["jobs"]:
        job.pop("replay", None)
    shutil.rmtree(copy / "formal" / "replay")
    report_path.write_text(json.dumps(report), encoding="utf-8")
    summary_path = copy / "evidence.json"
    summary = read_json(summary_path)
    summary["formal"] = report["jobs"]
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    digest = _rebind(copy)
    assert main(["evidence-packet", "verify", str(copy), "--expected-manifest-sha256", digest]) == 0


@pytest.mark.parametrize(
    "member", ["evidence.json", "evidence.txt", "cosim/verdict.json", "synthesis/synthesis.json"]
)
def test_one_missing_record_invalidates_a_rehashed_packet(
    packet: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], member: str
) -> None:
    """Reject each missing record even when all other records and the digest agree.

    Parameters
    ----------
    packet : Path
        Complete Dense export.
    tmp_path : Path
        Isolated directory for the modified packet.
    capsys : pytest.CaptureFixture[str]
        Console output from the public verifier.
    member : str
        Required path omitted from both the directory and its manifest.
    """
    copy = tmp_path / "incomplete"
    shutil.copytree(packet, copy)
    (copy / member).unlink()
    digest = _rebind(copy)
    assert main(["evidence-packet", "verify", str(copy), "--expected-manifest-sha256", digest]) == 1
    assert f"required member not listed: {member}" in capsys.readouterr().out


def test_formal_report_alone_cannot_verify_an_exported_packet(
    packet: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Reject a rehashed export missing summaries, co-simulation and synthesis."""
    copy = tmp_path / "report-only"
    shutil.copytree(packet, copy)
    for name in ("evidence.json", "evidence.txt"):
        (copy / name).unlink()
    for directory in ("cosim", "synthesis"):
        shutil.rmtree(copy / directory)
    digest = _rebind(copy)
    assert main(["evidence-packet", "verify", str(copy), "--expected-manifest-sha256", digest]) == 1
    output = capsys.readouterr().out
    for name in ("evidence.json", "evidence.txt", "cosim/verdict.json", "synthesis/synthesis.json"):
        assert f"required member not listed: {name}" in output


def test_formal_runner_cannot_replace_a_retained_job(packet: Path, tmp_path: Path) -> None:
    """Refuse a second publication and preserve the original verified export."""
    copy = tmp_path / "copy"
    shutil.copytree(packet, copy)
    job = _encoder(read_json(copy / _REPORT))
    target = FormalTarget(job["module"], job["job"], "existing compiler job")
    repository = Path(__file__).resolve().parents[1]
    digest = read_json(copy / "manifest.json")["manifest_sha256"]
    with pytest.raises(FileExistsError, match="formal[/\\\\]replay"):
        run_formal_job(repository, target, copy)
    assert main(["evidence-packet", "verify", str(copy), "--expected-manifest-sha256", digest]) == 0


@pytest.fixture(scope="module")
def graph_proof_packet(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Export a real encoder graph with its generated SymbiYosys replay inputs."""
    work = tmp_path_factory.mktemp("graph-proof")
    graph = work / "encoders.sc"
    graph.write_text(_DUAL_ENCODER, encoding="utf-8")
    output = work / "packet"
    assert (
        main(
            [
                "evidence-packet",
                "export",
                str(graph),
                "-o",
                str(output),
                "--cycles",
                "8",
                "--pnr-timeout-seconds",
                str(TOOL_TIMEOUT_S),
            ]
        )
        == 0
    )
    return output


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("legacy", ""),
        ("invalid-json", "formal/graph_equivalence.json is not valid JSON"),
        ("wrong-report", "formal/graph_equivalence.json must contain an object"),
        ("wrong-job", "graph proof replay invocation does not match"),
        ("wrong-members", "graph proof replay requires a job, miter, DUT and reference"),
        ("missing-member", "formal replay source does not match the manifest"),
        ("different-claim", "graph proof replay digest does not match cosim/simulation.sv"),
        ("different-copy", "graph proof replay input does not match cosim/simulation.sv"),
    ],
)
def test_graph_proof_replay_is_bound_to_the_exported_graph(
    graph_proof_packet: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    change: str,
    message: str,
) -> None:
    """Verify legacy and rehashed graph packets through the command entry point."""
    packet_copy = tmp_path / "packet"
    shutil.copytree(graph_proof_packet, packet_copy)
    report = packet_copy / "formal/graph_equivalence.json"
    proof = read_json(report)
    assert proof["verdict"] == "PASS"
    replay = proof["replay"]
    sources = proof["sources_sha256"]
    root = packet_copy / replay["root"]
    if change == "legacy":
        shutil.rmtree(root)
        proof.pop("replay")
        proof.pop("sources_sha256")
        summary_path = packet_copy / "evidence.json"
        summary = read_json(summary_path)
        summary["graph_equivalence"] = proof
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
    elif change == "wrong-report":
        proof = []
    elif change == "wrong-job":
        replay["job"] = "../equiv_miter.sby"
    elif change == "wrong-members":
        sources.pop("equiv_miter.v")
    elif change == "missing-member":
        (root / "equiv_miter.v").unlink()
    elif change == "different-claim":
        proof["dut_sha256"] = "0" * 64
    elif change == "different-copy":
        name = next(name for name, digest in sources.items() if digest == proof["dut_sha256"])
        source = root / name
        data = source.read_bytes() + b"\n"
        source.write_bytes(data)
        sources[name] = sha256(data).hexdigest()
    report.write_text("[" if change == "invalid-json" else json.dumps(proof), encoding="utf-8")
    digest = _rebind(packet_copy)
    verify = ["evidence-packet", "verify", str(packet_copy), "--expected-manifest-sha256", digest]
    assert main(verify) == bool(message)
    if message:
        assert message in capsys.readouterr().out


@pytest.mark.parametrize(
    ("change", "diagnostic"),
    [
        ("summary", "evidence summary does not match the retained formal reports"),
        ("text", "evidence.txt does not match the retained formal outcomes"),
        ("missing-log", "formal job outcome has no solver log"),
        ("unavailable-pass", "formal job outcome has no solver log"),
        ("wrong-log-digest", "formal solver log does not match the recorded job"),
        ("wrong-verdict", "formal job outcome does not match the solver log"),
        ("wrong-exit", "formal job outcome does not match the solver log"),
        ("invalid-encoding", "formal solver log is not UTF-8"),
    ],
)
def test_published_library_outcomes_follow_the_solver_output(
    packet: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], change: str, diagnostic: str
) -> None:
    """Compare the exported formal publication to the retained library job and log."""
    copy = tmp_path / "packet"
    shutil.copytree(packet, copy)
    report_path = copy / _REPORT
    summary_path = copy / "evidence.json"
    report, summary = read_json(report_path), read_json(summary_path)
    job = _encoder(report)
    assert job["verdict"] == "PASS"
    if change == "summary":
        next(row for row in summary["formal"] if row["module"] == job["module"])["depth"] += 1
    elif change == "text":
        text_path = copy / "evidence.txt"
        text = text_path.read_text(encoding="utf-8")
        headline = f"Formal {job['module']}: PASS"
        assert headline in text
        text_path.write_text(
            text.replace(headline, f"Formal {job['module']}: FAIL"), encoding="utf-8"
        )
    else:
        if change in {"missing-log", "unavailable-pass"}:
            (copy / job.pop("log")).unlink()
            job.pop("log_sha256")
            if change == "unavailable-pass":
                job["status"] = "unavailable"
        elif change == "wrong-log-digest":
            job["log_sha256"] = "0" * 64
        elif change == "wrong-verdict":
            job["verdict"] = "FAIL"
        elif change == "wrong-exit":
            job["returncode"] = 1
        else:
            native_log = copy / job["log"]
            native_log.write_bytes(native_log.read_bytes() + b"\xff")
            job["log_sha256"] = sha256(native_log.read_bytes()).hexdigest()
        summary["formal"] = report["jobs"]
        report_path.write_text(json.dumps(report), encoding="utf-8")
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    digest = _rebind(copy)
    assert main(["evidence-packet", "verify", str(copy), "--expected-manifest-sha256", digest]) == 1
    assert diagnostic in capsys.readouterr().out


@pytest.mark.parametrize(
    ("change", "diagnostic"),
    [
        ("bound", "evidence summary does not match the retained formal reports"),
        ("missing-library", "required member not listed: formal/formal.json"),
        ("missing-depth", "formal replay settings do not match the retained job"),
        ("missing-legacy-depth", "formal report cannot be rendered"),
    ],
)
def test_published_graph_scope_agrees_with_the_formal_report(
    graph_proof_packet: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    change: str,
    diagnostic: str,
) -> None:
    """A real graph proof retains its original bound in the published record."""
    copy = tmp_path / "packet"
    shutil.copytree(graph_proof_packet, copy)
    summary_path = copy / "evidence.json"
    summary = read_json(summary_path)
    if change == "bound":
        summary["graph_equivalence"]["depth"] += 1
    elif change == "missing-library":
        shutil.rmtree(copy / "formal" / "replay" / "hdl")
        (copy / _REPORT).unlink()
    else:
        proof_path = copy / "formal/graph_equivalence.json"
        proof = read_json(proof_path)
        del proof["depth"]
        if change == "missing-legacy-depth":
            shutil.rmtree(copy / proof.pop("replay")["root"])
        proof_path.write_text(json.dumps(proof), encoding="utf-8")
        summary["graph_equivalence"] = proof
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    digest = _rebind(copy)
    assert main(["evidence-packet", "verify", str(copy), "--expected-manifest-sha256", digest]) == 1
    assert diagnostic in capsys.readouterr().out


@pytest.mark.parametrize(
    ("field", "value"),
    [("mode", "cover"), ("depth", 200), ("depth", 20.0), ("engine", "abc pdr")],
)
def test_library_settings_follow_the_retained_sby_job(
    packet: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    field: str,
    value: str | int | float,
) -> None:
    """Require the same settings in the retained encoder job and both JSON reports."""
    copy = tmp_path / "packet"
    shutil.copytree(packet, copy)
    report_path = copy / _REPORT
    evidence_path = copy / "evidence.json"
    report, evidence = read_json(report_path), read_json(evidence_path)
    _encoder(report)[field] = value
    evidence["formal"] = report["jobs"]
    report_path.write_text(json.dumps(report), encoding="utf-8")
    evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
    digest = _rebind(copy)
    assert main(["evidence-packet", "verify", str(copy), "--expected-manifest-sha256", digest]) == 1
    assert "formal replay settings do not match the retained job" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("field", "value"),
    [("mode", "prove"), ("depth", 200), ("engine", "smtbmc z3")],
)
def test_graph_settings_follow_the_generated_sby_job(
    graph_proof_packet: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    field: str,
    value: str | int,
) -> None:
    """Refuse changed graph proof settings even with matching summaries and digests."""
    copy = tmp_path / "packet"
    shutil.copytree(graph_proof_packet, copy)
    report_path = copy / "formal/graph_equivalence.json"
    evidence_path = copy / "evidence.json"
    proof, evidence = read_json(report_path), read_json(evidence_path)
    old = proof[field]
    proof[field] = value
    evidence["graph_equivalence"] = proof
    text_path = copy / "evidence.txt"
    if field == "depth":
        replace = f"depth {old}", f"depth {value}"
        text = text_path.read_text(encoding="utf-8")
        assert replace[0] in text
        text_path.write_text(text.replace(*replace), encoding="utf-8")
        for key in ("establishes", "does_not_establish"):
            evidence["boundary"][key] = [
                statement.replace(*replace) for statement in evidence["boundary"][key]
            ]
    report_path.write_text(json.dumps(proof), encoding="utf-8")
    evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
    digest = _rebind(copy)
    assert main(["evidence-packet", "verify", str(copy), "--expected-manifest-sha256", digest]) == 1
    assert "formal replay settings do not match the retained job" in capsys.readouterr().out


@pytest.mark.parametrize("depth_option", ["depth 20  # encoder proof bound", "# use default depth"])
def test_mode_specific_engine_runs_and_verifies(
    packet: Path, tmp_path: Path, depth_option: str
) -> None:
    """Export the encoder's proof with its selected solver and verify the retained inputs."""
    encoder = _encoder(read_json(packet / _REPORT))
    replay = encoder["replay"]
    repository = tmp_path / "source"
    shutil.copytree(packet / replay["root"], repository)
    job = repository / replay["workdir"] / replay["job"]
    content = job.read_text(encoding="utf-8")
    content = content.replace("depth 20", f"{depth_option}\nexpect pass")
    content = content.replace(
        "[engines]\nsmtbmc", "[engines cover]\nsmtbmc\n[engines  prove]\nsmtbmc z3  # proof solver"
    )
    job.write_text(
        content.replace("../sc_bitstream_encoder.v", "../sc_bitstream_encoder.v  # RTL"),
        encoding="utf-8",
    )
    output = tmp_path / "export"
    export_evidence_packet(
        (packet / "design.sc").read_text(encoding="utf-8"),
        output,
        repository=repository,
        cycles=8,
        synthesis_target="gowin",
        pnr_timeout_s=TOOL_TIMEOUT_S,
    )
    proved = _encoder(read_json(output / _REPORT))
    log = (output / proved["log"]).read_text(encoding="utf-8")
    assert "-t 20 " in log
    assert (proved["verdict"], proved["mode"], proved["depth"], proved["engine"]) == (
        "PASS",
        "prove",
        20,
        "smtbmc z3",
    )
    assert main(["evidence-packet", "verify", str(output)]) == 0


def test_single_named_library_proof_round_trips(packet: Path, tmp_path: Path) -> None:
    """Run the retained encoder proof with one named task and verify its packet."""
    copy = tmp_path / "packet"
    shutil.copytree(packet, copy)
    report_path = copy / _REPORT
    evidence_path = copy / "evidence.json"
    report, evidence = read_json(report_path), read_json(evidence_path)
    job = _encoder(report)
    replay_root = job["replay"]["root"]
    repository = tmp_path / "repository"
    shutil.copytree(copy / replay_root, repository)
    sby = repository / job["job"]
    original = sby.read_text(encoding="utf-8")
    named = original.replace(
        "[options]\nmode prove\ndepth 20",
        "[tasks]\nprove\n\n[options]\nprove: mode prove\n"
        "prove: depth 20 # bound\nprove: expect pass",
    ).replace("[engines]\nsmtbmc", "[engines]\nprove: smtbmc")
    assert named != original
    sby.write_text(named, encoding="utf-8")

    output = tmp_path / "rerun"
    target = FormalTarget(job["module"], job["job"], job["origin"])
    record = run_formal_job(repository, target, output)
    assert (record["status"], record["verdict"], record["rc"]) == ("run", "PASS", 0)
    assert (record["mode"], record["depth"], record["engine"]) == ("prove", 20, "smtbmc")
    assert record["replay"] == job["replay"]
    shutil.copytree(output / replay_root, copy / replay_root, dirs_exist_ok=True)
    shutil.copyfile(output / record["log"], copy / record["log"])
    job.update(record)
    evidence["formal"] = report["jobs"]
    report_path.write_text(json.dumps(report), encoding="utf-8")
    evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
    digest = _rebind(copy)
    assert main(["evidence-packet", "verify", str(copy), "--expected-manifest-sha256", digest]) == 0


@pytest.mark.parametrize(
    "job_bytes",
    [
        b"\xff",
        b"[options]\nmode prove\nmode cover\ndepth 20\n[engines]\nsmtbmc\n",
        b"[options]\nmode\ndepth 20\n[engines]\nsmtbmc\n",
        b"[options]\nmode prove\ndepth -1\n[engines]\nsmtbmc\n",
        b"[options]\nmode prove\ndepth 20\n[options]\nmode prove\n[engines]\nsmtbmc\n",
        b"[options]\ndepth 20\n[engines]\nsmtbmc\n",
        b"[options]\nmode prove\ndepth 20\n[engines]\nsmtbmc\nsmtbmc z3\n",
        b"[tasks]\nfirst\nsecond\n[options]\nmode prove\ndepth 20\n[engines]\nsmtbmc\n",
        b"[tasks]\ncase tag\n[options]\nmode prove\ndepth 20\n[engines]\nsmtbmc\n",
        b"[tasks]\ncase\n[options]\ncase:\nmode prove\ndepth 20\n[engines]\nsmtbmc\n",
        b"[tasks]\ncase\n[options]\nwrong: mode prove\ndepth 20\n[engines]\nsmtbmc\n",
        b"[tasks]\ncase\n[options]\nmode prove\ndepth 20\n[engines]\ncase:\n",
        b"[tasks]\ncase\n[options]\nmode prove\ndepth 20\n[engines]\nwrong: smtbmc\n",
        b"[options]\nmode prove\ndepth twenty\n[engines]\nsmtbmc\n",
        b"before any section\n[options]\nmode prove\ndepth 20\n[engines]\nsmtbmc\n",
        b"[options]\nmode prove\ndepth 20\nother case: mode cover\n[engines]\nsmtbmc\n",
        b"[options]\nmode prove\ndepth 20\n[engines]\nother case: smtbmc\n",
        b"[options]\nmode prove\ndepth 20\n[engines]\nsmtbmc\n[engines prove]\nabc pdr\n",
        b"[options]\nmode prove\ndepth 20\n[engines]\nsmtbmc\n[engines other]\nsmtbmc z3\n",
        b"[options]\nmode prove\ndepth 20\n[engines]\nsmtbmc\n[script]\n"
        b"--pycode-begin--\n--pycode-end--\n",
        b"[options]\nmode prove\ndepth 20\n[engines]\nsmtbmc\n[script]\ncase: [options]\n",
        b" [tasks]\ncase\n[options]\nmode prove\ndepth 20\n[engines]\nsmtbmc\n",
        b"[options]\ncase: mode prove\ndepth 20\n[tasks]\ncase\n[engines]\nsmtbmc\n",
        b"[tasks]\ncase\n[options]\n case: mode prove\ndepth 20\n[engines]\nsmtbmc\n",
        b"[tasks]\ncase\n[options]\nmode prove\ncase: [engines prove]\n[engines]\nsmtbmc\n",
        b"[tasks]\ncase\n[options]\nmode prove\n[engines]\ncase: [engines]\n",
        b"[options]\nmode prove\ndepth 20\n[engines]\nsmtbmc\n--\n",
    ],
)
def test_verifier_refuses_an_ambiguous_or_malformed_retained_job(
    packet: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    job_bytes: bytes,
) -> None:
    """Rebind an unreadable or contradictory job in both published JSON records."""
    copy = tmp_path / "packet"
    shutil.copytree(packet, copy)
    report_path = copy / _REPORT
    evidence_path = copy / "evidence.json"
    report, evidence = read_json(report_path), read_json(evidence_path)
    job = _encoder(report)
    replay = job["replay"]
    name = (Path(replay["workdir"]) / replay["job"]).as_posix()
    (copy / replay["root"] / name).write_bytes(job_bytes)
    job["sources_sha256"][name] = sha256(job_bytes).hexdigest()
    evidence["formal"] = report["jobs"]
    report_path.write_text(json.dumps(report), encoding="utf-8")
    evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
    digest = _rebind(copy)
    assert main(["evidence-packet", "verify", str(copy), "--expected-manifest-sha256", digest]) == 1
    assert "formal replay job has invalid SymbiYosys settings" in capsys.readouterr().out


def test_a_real_formal_timeout_does_not_require_a_completed_log(
    packet: Path, tmp_path: Path
) -> None:
    """Verify the honest no-log record produced when SymbiYosys reaches its deadline."""
    output = tmp_path / "timeout"
    export_evidence_packet(
        (packet / "design.sc").read_text(encoding="utf-8"),
        output,
        cycles=8,
        synthesis_target="gowin",
        formal_timeout_s=0.000001,  # expires: require a timed-out proof record
        pnr_timeout_s=TOOL_TIMEOUT_S,
    )
    job = _encoder(read_json(output / _REPORT))
    assert (job["status"], job["verdict"]) == ("run", "TIMEOUT")
    assert "log" not in job
    assert main(["evidence-packet", "verify", str(output)]) == 0
