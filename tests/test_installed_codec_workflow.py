# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Installed codec wheel workflow contracts

"""Check historical packet, Spike Log, camera, SCPN and SHD replay in the installed wheel test matrix."""

from __future__ import annotations

import shlex
import subprocess
from fnmatch import fnmatchcase
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/v3-wheels.yml"


def _codec_step() -> tuple[str, str]:
    """Return the mandatory wheel check and its subsequent evidence glob."""
    job = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["test-wheels"]
    steps = job["steps"]
    (check,) = [step for step in steps if "installed_codec_acceptance.py" in step.get("run", "")]
    (upload,) = [
        step
        for step in steps
        if step.get("with", {}).get("name", "").startswith("installed-codecs-")
    ]
    assert steps.index(check) < steps.index(upload)
    assert "if" not in check and not check.get("continue-on-error")
    assert check["shell"] == "bash"
    assert (
        upload["with"]["name"] == "installed-codecs-${{ matrix.os }}-py${{ matrix.python-version }}"
    )
    assert upload["uses"].startswith("actions/upload-artifact@")
    assert upload["with"]["if-no-files-found"] == "error"
    return check["run"], upload["with"]["path"]


@pytest.mark.parametrize(
    ("profile", "interpreter"), [("python", "$consumer"), ("native", "python")]
)
def test_wheel_replay_uses_the_accepted_interpreter_and_retains_both_reports(
    profile: str, interpreter: str
) -> None:
    """Require historical decoding and its matching evidence in every wheel test job."""
    script, pattern = _codec_step()
    commands = [
        shlex.split(line)
        for line in script.replace("\\\n", " ").splitlines()
        if "installed_codec_" in line
    ]
    acceptance = f"$RUNNER_TEMP/codecs-{profile}.json"
    replay = f"$RUNNER_TEMP/codecs-{profile}-wire.json"
    (producer,) = [
        cmd for cmd in commands if "--profile" in cmd and cmd[cmd.index("--profile") + 1] == profile
    ]
    (reader,) = [
        cmd
        for cmd in commands
        if "$GITHUB_WORKSPACE/tools/installed_codec_wire.py" in cmd and acceptance in cmd
    ]
    assert producer[:3] == reader[:3] == [interpreter, "-I", "-B"]
    assert producer[3] == "$GITHUB_WORKSPACE/tools/installed_codec_acceptance.py"
    assert producer[producer.index("--output") + 1] == acceptance
    assert commands.index(producer) < commands.index(reader)
    assert reader[reader.index("--acceptance") + 1] == acceptance
    assert reader[reader.index("--output") + 1] == replay
    for report in (acceptance, replay):
        artifact_path = report.replace("$RUNNER_TEMP", "${{ runner.temp }}")
        assert fnmatchcase(artifact_path, pattern)


@pytest.mark.parametrize(
    ("sender", "receiver", "writer", "reader"),
    [("python", "rust", "$consumer", "python"), ("rust", "python", "python", "$consumer")],
)
@pytest.mark.parametrize(
    ("script_var", "example", "prefix", "source", "options"),
    [
        ("dvs", "dvs_codec_recording", "dvs", ["camera"], ["${window[@]}"]),
        ("shd", "shd_codec_recording", "shd", ["digits.h5"], ["--index", "0", "--rows", "130"]),
        ("replay", "spike_log_recording", "log", ["logical", "logical/plan.json"], []),
    ],
)
def test_reports_cross_installed_environments(
    sender: str,
    receiver: str,
    writer: str,
    reader: str,
    script_var: str,
    example: str,
    prefix: str,
    source: list[str],
    options: list[str],
) -> None:
    """Bind each source, packet and report to a replay in the other installation."""
    script, pattern = _codec_step()
    assert script.index("pytest.main") < script.index("shd-requirements.txt")
    assignment = f'{script_var}="$GITHUB_WORKSPACE/examples/{example}.py"'
    assert assignment in script
    if prefix == "log":
        assert '"test_spike_log_recording.py"' in script
        assert script.index("delivery(capture)") < script.index(assignment)
        assert (
            script.index("cmp log-python.sc-codec log-rust.sc-codec")
            < script.index('struct.iter_unpack("<qQ", payload)')
            < script.index('receipt["logical_payload_sha256"]')
            < script.index("shd-requirements.txt")
        )
    if prefix == "dvs":
        assert '"test_dvs_codec_recording.py"' in script
        assert script.index("camera(projection, -1)") < script.index(assignment)
        assert "camera_pin=$(cat camera.pin)" in script
        assert 'window=(--receipt-digest "$camera_pin" --crop 1 1 2 2 --ms 1 129)' in script
        assert script.index("cmp dvs-python.sc-codec dvs-rust.sc-codec") < script.index(
            "shd-requirements.txt"
        )
    stem = "" if prefix == "shd" else f"{prefix}-"
    packet = f"{stem}{sender}.sc-codec"
    report = f"$RUNNER_TEMP/codecs-{prefix}-{sender}.json"
    receipt = f"$RUNNER_TEMP/codecs-{prefix}-{sender}-{receiver}.json"
    write, replay = [
        shlex.split(line)
        for line in script.replace("\\\n", " ").splitlines()
        if f'"${script_var}"' in line and packet in line
    ]
    assert write[:4] == [writer, "-I", "-B", f"${script_var}"]
    assert replay[:4] == [reader, "-I", "-B", f"${script_var}"]
    inputs = [*source, packet, *options]
    end = 4 + len(inputs)
    assert write[4:end] == replay[4:end] == inputs
    assert write[end:] == ["--encoder", sender, "--decoder", sender, ">", report]
    export = ["--logical-payload", f"log-{sender}-{receiver}.bin"] if prefix == "log" else []
    assert replay[end:] == ["--verify-report", report, "--decoder", receiver, *export, ">", receipt]
    assert f"cmp {stem}python.sc-codec {stem}rust.sc-codec" in script
    if prefix == "dvs":
        assert f'cmp "{report}" "{receipt}"' in script
        assert (
            'cmp "$RUNNER_TEMP/codecs-dvs-python.json" "$RUNNER_TEMP/codecs-dvs-rust.json"'
            in script
        )
    for path in (report, receipt):
        assert fnmatchcase(path.replace("$RUNNER_TEMP", "${{ runner.temp }}"), pattern)


@pytest.mark.parametrize(("sender", "receiver"), [("python", "rust"), ("rust", "python")])
@pytest.mark.parametrize(
    ("family", "module"),
    [("scpn", "test_scpn_codec_recording"), ("paired", "test_scpn_packet_waveform")],
)
def test_scpn_exchange_crosses_installations(
    sender: str, receiver: str, family: str, module: str
) -> None:
    """Check that each writer hands its files to the opposite wheel before adding HDF5."""
    script, pattern = _codec_step()
    interpreters = {"python": '"$consumer"', "rust": "python"}
    report = f"$RUNNER_TEMP/codecs-{family}-{sender}.json"
    replay = f"$RUNNER_TEMP/codecs-{family}-{sender}-{receiver}.json"
    writer = (
        f'{family}_exchange {interpreters[sender]} {sender} pack {family}-{sender} > "{report}"'
    )
    reader = f'{family}_exchange {interpreters[receiver]} {receiver} unpack {family}-{sender} > "{replay}"'
    assert f'"{module}.py"' in script
    assert f"from tests.{module} import" in script
    assert script.index(writer) < script.index(reader) < script.index(f'cmp "{report}" "{replay}"')
    assert script.index(f'cmp "{report}" "{replay}"') < script.index("shd-requirements.txt")
    assert (
        f'cmp "$RUNNER_TEMP/codecs-{family}-python.json" "$RUNNER_TEMP/codecs-{family}-rust.json"'
        in script
    )
    for path in (report, replay):
        assert fnmatchcase(path.replace("$RUNNER_TEMP", "${{ runner.temp }}"), pattern)


@pytest.mark.parametrize(
    ("reader", "backend", "sender"),
    [('"$consumer"', "python", "rust"), ("python", "rust", "python")],
)
def test_mixed_batch_recovery_is_mandatory(reader: str, backend: str, sender: str) -> None:
    """Exercise the opposite writer's two files before optional dependencies are added."""
    script, pattern = _codec_step()
    report = f"$RUNNER_TEMP/codecs-batch-{backend}.json"
    invocation = (
        f'batch_replay {reader} {backend} log-{sender}.sc-codec dvs-{sender}.sc-codec > "{report}"'
    )
    assert "from tests.test_cli_codec import batch_recovery" in script
    assert "batch_recovery([str(launcher)]" in script
    assert script.index("cmp dvs-python.sc-codec dvs-rust.sc-codec") < script.index(invocation)
    assert script.index(invocation) < script.index("shd-requirements.txt")
    assert fnmatchcase(report.replace("$RUNNER_TEMP", "${{ runner.temp }}"), pattern)


@pytest.mark.parametrize(("version", "reads_hdf5"), [("3.14", True), ("3.15", False)])
def test_hdf5_is_left_out_only_where_h5py_has_no_wheel(version: str, reads_hdf5: bool) -> None:
    """Run the switch itself; a new release of h5py calls for removing it and the guide's row."""
    script, _ = _codec_step()
    start = script.index('if [[ "$PYTHON_VERSION"')
    assert script.index("codecs-paired-rust-python.json") < start
    switch = script[start : script.index("# Keep optional HDF5 support")]
    run = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", f"{switch}\necho reads the recording"],
        env={"PYTHON_VERSION": version},
        check=True,
        capture_output=True,
        text=True,
    )
    assert ("reads the recording" in run.stdout) is reads_hdf5
    assert ("::notice::" in run.stdout) is not reads_hdf5
    root = WORKFLOW.parents[2]
    assert "\nh5py==3.16.0 " in (root / "requirements/hub.txt").read_text(encoding="utf-8")
    guide = (root / "docs/guides/install_profiles.md").read_text(encoding="utf-8")
    assert "| `h5py` 3.16.0 |" in guide[guide.index("## Python 3.15") :]


def test_installed_discovery_and_paired_receiver_are_mandatory() -> None:
    """Run the launcher and paired receiver in both profiles outside checkout imports."""
    script, _ = _codec_step()
    loop = script.split('for reader in python "$consumer"; do', 1)[1].split("\ndone", 1)[0]
    assert '"$reader" -I -B - "$GITHUB_WORKSPACE"' in loop
    probe = loop.index('[str(launcher), "codec", "discover", "--probe"]')
    comparison = loop.index("assert json.loads(probed.stdout)")
    checkout = loop.index("sys.path.insert(0, str(root))")
    assert probe < comparison < checkout
    assert "for module in (sc_neurocore, scpn_neurocore)" in loop[:probe]
    assert "asdict(probe_codec(item.name, variant.name))" in loop[:comparison]
    assert '"test_scpn_receiver.py"' in loop[checkout : loop.index("pytest.main(")]


def test_release_wheels_require_discovery_and_cross_decode() -> None:
    """Require release builds to compare each installed reader with both writers."""
    script = (WORKFLOW.parents[1] / "scripts/accept-release-codecs.sh").read_text(encoding="utf-8")
    dataset_step = (
        'bash "$checkout/.github/scripts/accept-studio-dataset.sh" "$native_python" "$reports"'
    )
    assert script.rstrip().endswith(f"if (( ${{#studio[@]}} )); then\n    {dataset_step}\nfi")
    dataset = (WORKFLOW.parents[1] / "scripts/accept-studio-dataset.sh").read_text(encoding="utf-8")
    assert 'suite="$checkout/tests/acceptance/studio_dataset_archive.py"' in dataset
    assert '"$interpreter" -IB -m pytest' in dataset
    assert 'receipt="$reports/codecs-studio-dataset.json"' in dataset
    commands = [
        shlex.split(line)
        for line in script.splitlines()
        if line.startswith(("check_discovery ", "paired_exchange ", "cmp "))
    ]
    assert '"$launcher" codec discover --probe > "$report"' in script
    assert (
        "assert json.loads(Path(sys.argv[1]).read_bytes()) == json.loads(json.dumps(expected))"
        in script
    )
    assert script.index("for module in (sc_neurocore, scpn_neurocore)") < script.index(
        "sys.path.insert"
    )
    assert "from tests.scpn_wheel_exchange import paired_receipt" in script
    assert commands[:2] == [
        ["check_discovery", "$base_python", "python"],
        ["check_discovery", "$native_python", "native"],
    ]
    comparisons = []
    profiles = (("python", "$base_python"), ("rust", "$native_python"))
    for index, ((writer, producer), (reader, consumer)) in enumerate((profiles, profiles[::-1])):
        original = f"$reports/codecs-paired-{writer}.json"
        received = f"$reports/codecs-paired-{writer}-{reader}.json"
        assert commands[2 + index * 2] == [
            "paired_exchange",
            producer,
            writer,
            "pack",
            f"paired-{writer}",
            ">",
            original,
        ]
        assert commands[3 + index * 2] == [
            "paired_exchange",
            consumer,
            reader,
            "unpack",
            f"paired-{writer}",
            ">",
            received,
        ]
        comparisons.append(["cmp", original, received])
    assert commands[6:] == [*comparisons, ["cmp", comparisons[0][1], comparisons[1][1]]]


def test_phase_reader_is_isolated_after_installed_wheel_evidence() -> None:
    """Confine Phase to the Linux consumer and keep the producer interpreter active."""
    jobs = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    (owner,) = [
        name
        for name, job in jobs.items()
        if any(step.get("id") == "phase-reader" for step in job["steps"])
    ]
    assert owner == "test-wheels"
    steps = jobs[owner]["steps"]
    (setup,) = [step for step in steps if step.get("id") == "phase-reader"]
    (read,) = [step for step in steps if "--phase-python" in step.get("run", "")]
    names = [step.get("name") for step in steps]
    for prior in ("Upload installed ABI evidence", "Accept the installed codec catalogue"):
        assert names.index(prior) < steps.index(setup) < steps.index(read)
    assert setup["with"]["update-environment"] is False
    assert read["env"]["PHASE_PYTHON"] == "${{ steps.phase-reader.outputs.python-path }}"
    for step in (setup, read):
        assert step["if"] == (
            "runner.os == 'Linux' && runner.arch == 'X64' && matrix.python-version == '3.14'"
        )
        assert step["timeout-minutes"] > 0 and not step.get("continue-on-error")
