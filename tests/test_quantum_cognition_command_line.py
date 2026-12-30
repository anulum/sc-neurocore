# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — command line of the learning brain
"""Hold ``python -m sc_neurocore.quantum_cognition`` to what it says it does.

Every case names its own state file and folder for the records and leaves the
collection root of the host out of the environment, so no run reads or writes a
real collection. What depends on that root, on the working directory or on a
signal runs in a fresh interpreter.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import redirect_stdout
from io import UnsupportedOperation
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.quantum_cognition import GOTMBrain
from sc_neurocore.quantum_cognition import __main__ as command_line
from tests.gotm_brain_support import ADAPTER, reference_texts
from tools.host_limits import time_limit

_ROOT = Path(__file__).resolve().parents[1]
_ROOT_VARIABLE = command_line.GOTM_ROOT_ENV_VAR


@pytest.fixture
def pages(tmp_path: Path) -> Path:
    """Write a small collection of twelve pages with a text of their own."""
    folder = tmp_path / "pages"
    folder.mkdir()
    for number in range(12):
        text = f"# Page {number:02d}\n\nThe spin pool of page {number} couples its neurons.\n"
        (folder / f"page{number:02d}.md").write_text(text, encoding="utf-8")
    return folder


def _environment(**settings: str) -> dict[str, str]:
    """Return this environment without the collection root of the host."""
    kept = {name: value for name, value in os.environ.items() if name != _ROOT_VARIABLE}
    path = os.pathsep.join([str(_ROOT / "src"), str(_ROOT)])
    return {**kept, "PYTHONPATH": path, **settings}


def _command(*arguments: object) -> list[str]:
    """Return the command that starts the learning system in a fresh interpreter."""
    module = "sc_neurocore.quantum_cognition"
    return [sys.executable, "-m", module, *map(str, arguments)]


def _run(cwd: Path, *arguments: object, **settings: str) -> subprocess.CompletedProcess[str]:
    """Run the command to its end with a working directory of its own."""
    cwd.mkdir(exist_ok=True)
    return subprocess.run(
        _command(*arguments),
        cwd=cwd,
        env=_environment(**settings),
        capture_output=True,
        text=True,
        check=False,
        timeout=time_limit(300),
    )


def _learn(pages: Path, state: Path | str, records: Path | str = "", *more: object) -> int:
    """Learn from the pages in this process and return the status."""
    options = ["--n-neurons", "4", "--state-file", str(state), "--snn-dir", str(records)]
    return command_line.main(["learn", str(pages), *options, *map(str, more)])


def _state(path: Path) -> dict[str, Any]:
    """Read a saved state."""
    state: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return state


def _errors(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Return the messages of the errors that were logged."""
    return [record.getMessage() for record in caplog.records if record.levelno >= logging.ERROR]


def test_learning_goes_on_from_the_saved_state(
    pages: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A second call adds its steps to those of the first, and ``status`` shows the sum."""
    state = tmp_path / "state.json"
    assert _learn(pages, state) == 0
    assert _learn(pages, state, tmp_path / "records", "--max-chunks", 3) == 0
    printed = capsys.readouterr().out
    assert "Learning complete: 12 chunks processed" in printed
    assert "Learning complete: 3 chunks processed\n  Total steps:   15" in printed
    assert len(list((tmp_path / "records").glob("qc_*.json"))) == 3

    assert command_line.main(["status", "--state-file", str(state)]) == 0
    shown = capsys.readouterr().out
    assert "Neurons:         4" in shown
    assert "Total steps:     15" in shown
    assert "Backend:         emulated" in shown
    assert "Measurements:    0" in shown
    assert "Avg ATP:         1.0000" in shown
    assert [line.split("]")[0].strip() for line in shown.splitlines() if "ATP=" in line] == [
        f"[  {step}" for step in range(10, 15)
    ]


def test_without_a_state_file_nothing_is_kept(pages: Path, tmp_path: Path) -> None:
    """An empty name turns saving off."""
    before = sorted(tmp_path.iterdir())
    assert _learn(pages, "") == 0
    assert sorted(tmp_path.iterdir()) == before


def test_a_state_of_nothing_learned_is_shown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A folder without pages gives a state with no steps, and ``status`` says so."""
    empty = tmp_path / "empty"
    empty.mkdir()
    state = tmp_path / "state.json"
    assert _learn(empty, state) == 0
    assert command_line.main(["status", "--state-file", str(state)]) == 0
    shown = capsys.readouterr().out
    assert "Total steps:     0" in shown
    assert "Last 5 learning steps" not in shown


def test_status_shows_a_state_without_pool_and_neurons(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A state that holds only its counters is shown without the parts it lacks."""
    state = tmp_path / "state.json"
    state.write_text('{"n_neurons": 4, "total_steps": 2}', encoding="utf-8")
    assert command_line.main(["status", "--state-file", str(state)]) == 0
    shown = capsys.readouterr().out
    assert "Total steps:     2" in shown
    assert "entangle" not in shown
    assert "ATP" not in shown


@pytest.mark.parametrize(
    ("content", "answer"),
    [
        (None, "No saved state found.\n  Expected: "),
        (b"", "No saved state found (file is empty)."),
        (b'{"n_neurons": 4', "Cannot read state file: it is no complete JSON text"),
        (b"\xa0\xff", "Cannot read state file: it is no complete JSON text"),
        (b"[1]", "Cannot read state file: it holds no state of a brain"),
        (b"{}", "Cannot read state file: it holds no state of a brain"),
        (b'{"n_neurons": 4, "total_steps": 1, "history": [1]}', "it holds no state of a brain"),
    ],
)
def test_status_names_what_is_wrong_with_the_file(
    content: bytes | None, answer: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A missing, empty, cut or foreign file ends with status 1 and one sentence."""
    state = tmp_path / "state.json"
    if content is not None:
        state.write_bytes(content)
    assert command_line.main(["status", "--state-file", str(state)]) == 1
    assert answer in capsys.readouterr().out


def test_a_folder_in_place_of_the_state_file_is_named(
    pages: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A path that cannot be opened is refused by both commands."""
    folder = tmp_path / "folder"
    folder.mkdir()
    (folder / "kept").write_text("kept", encoding="utf-8")
    assert command_line.main(["status", "--state-file", str(folder)]) == 1
    assert capsys.readouterr().out == "Cannot read state file: Is a directory\n"
    assert _learn(pages, folder) == 2
    assert _errors(caplog) == [f"Cannot read state file {folder}: Is a directory"]


def test_a_state_that_does_not_fit_is_refused_and_kept(
    pages: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Another number of neurons or a cut file ends the command before it learns."""
    state = tmp_path / "state.json"
    assert _learn(pages, state) == 0
    whole = state.read_bytes()
    assert _learn(pages, state, "", "--n-neurons", 5) == 2
    assert state.read_bytes() == whole
    state.write_bytes(whole[:200])
    assert _learn(pages, state) == 2
    assert state.read_bytes() == whole[:200]
    refusals = _errors(caplog)
    assert [f"with {number} neurons" in text for number, text in zip((5, 4), refusals)] == [
        True,
        True,
    ]


def test_a_state_that_cannot_be_written_ends_with_status_one(
    pages: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """What was learned is lost then, so the command must not report success."""
    state = tmp_path / "missing" / "state.json"
    assert _learn(pages, state) == 1
    assert _errors(caplog) == [f"Cannot write state file {state}: No such file or directory"]


def test_records_that_cannot_be_written_do_not_end_the_learning(
    pages: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A file where the folder should be costs the records and not the state."""
    taken = tmp_path / "taken"
    taken.write_text("a file", encoding="utf-8")
    assert _learn(pages, tmp_path / "state.json", taken, "--max-chunks", 1) == 0
    assert _state(tmp_path / "state.json")["total_steps"] == 1
    assert "SNN stimulus write failed" in caplog.text


def test_learning_refuses_a_saved_pair_missing_one_site(pages: Path, tmp_path: Path) -> None:
    """A damaged pool is refused before a learning step or a write to the saved run."""
    state = tmp_path / "state.json"
    options = ["learn", pages, "--state-file", state, "--max-chunks", 1, "--n-neurons", 2]
    learned = _run(tmp_path, *options)
    assert learned.returncode == 0, learned.stderr
    record = _state(state)
    record["pool_state"]["tensors"].pop()
    damaged = json.dumps(record).encode("utf-8")
    state.write_bytes(damaged)

    refused = _run(tmp_path, *options)
    assert refused.returncode == 2, refused.stderr
    assert "holds no state of a brain with 2 neurons" in refused.stderr
    assert state.read_bytes() == damaged


def test_learning_requires_a_pair_and_keeps_its_state(pages: Path, tmp_path: Path) -> None:
    """A two-neuron run can resume after both commands refuse one neuron."""
    with pytest.raises(ValueError, match="n_neurons must be >= 2"):
        GOTMBrain(n_neurons=1)

    state = tmp_path / "state.json"
    options = [pages, "--state-file", state, "--max-chunks", 1, "--n-neurons"]
    learned = _run(tmp_path, "learn", *options, 2)
    assert learned.returncode == 0, learned.stderr
    before = state.read_bytes()
    for command in ("learn", "daemon"):
        refused = _run(tmp_path, command, *options, 1)
        assert refused.returncode == 2, refused.stderr
        assert "argument --n-neurons: '1' is not a whole number from 2 on" in refused.stderr
        assert state.read_bytes() == before

    resumed = _run(tmp_path, "learn", *options, 2)
    assert resumed.returncode == 0, resumed.stderr
    assert _state(state)["total_steps"] == 2


@pytest.mark.parametrize(
    ("option", "value", "smallest"),
    [
        ("--n-neurons", "0", 2),
        ("--n-neurons", "many", 2),
        ("--max-chunks", "-1", 1),
        ("--sleep", "-5", 0),
        ("--seed", "-1", 0),
    ],
)
def test_a_number_out_of_range_is_refused_as_a_wrong_argument(
    option: str,
    value: str,
    smallest: int,
    pages: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The refusal names the option and the smallest number, before anything is written."""
    state = tmp_path / "state.json"
    arguments = ["daemon", str(pages), "--state-file", str(state), f"{option}={value}"]
    with pytest.raises(SystemExit) as refusal:
        command_line.main(arguments)
    assert refusal.value.code == 2
    expected = f"argument {option}: '{value}' is not a whole number from {smallest} on"
    assert expected in capsys.readouterr().err
    assert not state.exists()


def test_without_a_command_the_help_is_printed(capsys: pytest.CaptureFixture[str]) -> None:
    """No sub-command is a question and no fault."""
    assert command_line.main([]) == 0
    assert "{learn,daemon,status}" in capsys.readouterr().out


@pytest.mark.parametrize("command", ["learn", "daemon"])
def test_a_missing_path_is_refused_and_nothing_is_read_in_its_place(
    command: str, pages: Path, tmp_path: Path
) -> None:
    """The working directory full of pages is not taken for the collection."""
    nowhere = tmp_path / "nowhere"
    for arguments, words in (
        ([command], f"No repository given. Pass a path, or set {_ROOT_VARIABLE}"),
        ([command, nowhere], f"There is no directory {nowhere} to learn from."),
    ):
        before = sorted(pages.iterdir())
        ended = _run(pages, *arguments)
        assert ended.returncode == 2, ended.stderr
        assert words in ended.stderr
        assert "Traceback" not in ended.stderr
        assert sorted(pages.iterdir()) == before


def test_records_are_written_only_where_a_folder_is_known(pages: Path, tmp_path: Path) -> None:
    """Without a root and an option there are none; below a root they have their place."""
    work = tmp_path / "work"
    ended = _run(work, "-v", "learn", pages, "--n-neurons", 4, "--max-chunks", 2)
    assert ended.returncode == 0, ended.stderr
    assert "[DEBUG]" in ended.stderr
    assert [path.name for path in work.iterdir()] == ["gotm_brain_state.json"]

    settings = {_ROOT_VARIABLE: str(pages)}
    ended = _run(work, "learn", "--n-neurons", 4, "--max-chunks", 2, **settings)
    assert ended.returncode == 0, ended.stderr
    records = pages / "04_ARCANE_SAPIENCE" / "snn_stimuli"
    assert len(list(records.glob("qc_*.json"))) == 2


def test_a_model_is_used_where_its_adapter_can_be_imported(pages: Path, tmp_path: Path) -> None:
    """With the adapter the model chooses the directive, without it the option has no effect."""
    model = reference_texts(tmp_path)
    options = ["--n-neurons", 4, "--max-chunks", 1, "--model", model]
    path = os.pathsep.join(map(str, [ADAPTER, _ROOT / "src", _ROOT]))
    records = tmp_path / "records"
    ended = _run(tmp_path / "with", "learn", pages, *options, "--snn-dir", records, PYTHONPATH=path)
    assert ended.returncode == 0, ended.stderr
    assert "LLM available: True" in ended.stdout
    history = _state(tmp_path / "with" / "gotm_brain_state.json")["history"]
    assert [(step["directive"], step["target_coherence"]) for step in history] == [("EXPLORE", 0.4)]
    (record,) = records.glob("*.json")
    assert _state(record)["content"].startswith("QC step 0: EXPLORE - ")

    # Change only the label of the example about neurons and learn the same page.
    texts = _state(model)
    texts["focus."] = texts.pop("Explore,")
    model.write_text(json.dumps(texts), encoding="utf-8")
    ended = _run(tmp_path / "relabelled", "learn", pages, *options, PYTHONPATH=path)
    assert ended.returncode == 0, ended.stderr
    history = _state(tmp_path / "relabelled" / "gotm_brain_state.json")["history"]
    assert [(step["directive"], step["target_coherence"]) for step in history] == [("FOCUS", 0.8)]

    ended = _run(tmp_path / "without", "learn", pages, *options)
    assert ended.returncode == 0, ended.stderr
    assert "LLM available: False" in ended.stdout
    assert "agentic-shared not available, --model ignored" in ended.stderr
    history = _state(tmp_path / "without" / "gotm_brain_state.json")["history"]
    assert [(step["directive"], step["target_coherence"]) for step in history] == [
        ("STABILIZE", 0.6)
    ]


def _daemon_until(
    condition: Callable[[], bool],
    ending: signal.Signals | None,
    pages: Path,
    state: Path,
    *options: object,
) -> tuple[int, str, str]:
    """Run the daemon until what it wrote meets a condition, then send a signal, if any."""
    command = _command("daemon", pages, "--n-neurons", 4, "--state-file", state, *options)
    # The dashboard and the log can both fill a pipe before the last page is read.
    output, log = pages.parent / "daemon.out", pages.parent / "daemon.log"
    limit = time.monotonic() + time_limit(300)
    with (
        output.open("wb") as stdout,
        log.open("wb") as stderr,
        subprocess.Popen(
            command, cwd=pages, env=_environment(), stdout=stdout, stderr=stderr
        ) as daemon,
    ):
        try:
            while not condition():
                assert daemon.poll() is None, log.read_text(encoding="utf-8")
                assert time.monotonic() < limit, log.read_text(encoding="utf-8")[-2000:]
                time.sleep(0.05)
            if ending is not None:
                daemon.send_signal(ending)
            status = daemon.wait(timeout=time_limit(300))
        finally:
            if daemon.poll() is None:
                daemon.kill()
    return status, output.read_text(encoding="utf-8"), log.read_text(encoding="utf-8")


@pytest.mark.skipif(sys.platform == "win32", reason="the daemon ends on POSIX signals")
def test_the_daemon_reaches_the_whole_collection_and_saves_when_it_is_ended(
    pages: Path, tmp_path: Path
) -> None:
    """Cycles of three chunks reach all twelve pages, and SIGTERM ends with a saved state."""
    state = tmp_path / "state.json"

    def all_pages() -> bool:
        history = _state(state)["history"] if state.exists() else []
        return len({step["chunk_sha256"] for step in history}) == 12

    options = ("--max-chunks", 3, "--sleep", 0, "--snn-dir", tmp_path / "records", "--dashboard")
    status, printed, logged = _daemon_until(all_pages, signal.SIGTERM, pages, state, *options)
    assert status == 0, logged
    assert "LLM: False" in printed
    assert "GOTM Quantum Cognition Brain" in printed
    assert f"State saved to {state}" in printed
    steps = _state(state)["total_steps"]
    assert steps % 3 == 0
    assert len(list((tmp_path / "records").glob("qc_*.json"))) == steps
    # Even a signal during a write must leave the final save ahead of the notice.
    notice = f"Received signal {int(signal.SIGTERM)}, shutting down gracefully"
    saved = f"Brain state saved to {state} ({steps} steps)"
    assert logged.count(notice) == 1
    assert logged.rindex(saved) < logged.index(notice)
    assert "Traceback" not in logged


@pytest.mark.skipif(sys.platform == "win32", reason="the daemon ends on POSIX signals")
def test_the_daemon_ends_within_its_pause(pages: Path, tmp_path: Path) -> None:
    """An interrupt in a pause of an hour ends the daemon at the next second."""
    state = tmp_path / "state.json"
    options = ("--max-chunks", 1, "--sleep", 3600)
    status, printed, logged = _daemon_until(
        lambda: "Sleeping 3600s" in (tmp_path / "daemon.log").read_text(encoding="utf-8"),
        signal.SIGINT,
        pages,
        state,
        *options,
    )
    assert status == 0, logged
    assert "shutting down gracefully" in logged
    assert f"State saved to {state}" in printed
    assert _state(state)["total_steps"] == 1


def test_an_output_error_restores_the_callers_signal_handlers(pages: Path, tmp_path: Path) -> None:
    """An embedded daemon that cannot print its greeting must leave both handlers intact."""
    state = tmp_path / "state.json"
    before = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    with (
        open(os.devnull, "r", encoding="utf-8") as read_only,
        redirect_stdout(read_only),
        pytest.raises(UnsupportedOperation),
    ):
        command_line.main(["daemon", str(pages), "--n-neurons", "4", "--state-file", str(state)])
    assert not state.exists()
    assert {sig: signal.getsignal(sig) for sig in before} == before


def test_a_daemon_whose_collection_vanished_saves_and_ends(pages: Path, tmp_path: Path) -> None:
    """What was learned is kept, and the reason is one sentence."""
    state = tmp_path / "state.json"

    def taken_away() -> bool:
        learned = state.exists() and _state(state)["total_steps"] > 0
        if learned:
            pages.rename(tmp_path / "elsewhere")
        return learned

    status, printed, logged = _daemon_until(
        taken_away, None, pages, state, "--max-chunks", 1, "--sleep", 1
    )
    assert status == 1, logged
    assert f"The directory {pages} is not there any more." in logged
    assert "Traceback" not in logged
    assert f"State saved to {state}" in printed


@pytest.mark.skipif(sys.platform == "win32", reason="the daemon ends on POSIX signals")
def test_a_daemon_that_could_not_save_ends_with_status_one(pages: Path, tmp_path: Path) -> None:
    """It goes on learning, says each time that the file is not written, and never claims it."""
    state, records = tmp_path / "missing" / "state.json", tmp_path / "records"
    options = ("--max-chunks", 1, "--sleep", 0, "--snn-dir", records)
    status, printed, logged = _daemon_until(
        lambda: len(list(records.glob("qc_*.json"))) >= 2, signal.SIGTERM, pages, state, *options
    )
    assert status == 1, logged
    assert f"Cannot write state file {state}: No such file or directory" in logged
    assert logged.rindex("Cannot write state file") < logged.index("shutting down gracefully")
    assert "State saved" not in printed


def test_the_daemon_refuses_a_state_that_does_not_fit(pages: Path, tmp_path: Path) -> None:
    """The file of another brain ends the daemon before its first cycle."""
    state = tmp_path / "state.json"
    assert _learn(pages, state) == 0
    whole = state.read_bytes()
    assert command_line.main(["daemon", str(pages), "--state-file", str(state)]) == 2
    assert state.read_bytes() == whole
