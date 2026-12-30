# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Quantum cognition terminal dashboard tests

"""The terminal dashboard draws the state of a real brain.

The spikes, the energy levels and the entanglement map come from learning steps of the brain. The
width of the terminal comes from ``COLUMNS``, as in a shell.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from sc_neurocore.quantum_cognition.content_indexer import ContentChunk
from sc_neurocore.quantum_cognition.dashboard import TerminalDashboard
from sc_neurocore.quantum_cognition.gotm_brain import GOTMBrain
from tools.host_limits import time_limit

# Select Graphic Rendition codes of a terminal.
RESET, DIM = "\033[0m", "\033[2m"
RED, GREEN, YELLOW, MAGENTA, CYAN = (f"\033[{code}m" for code in (31, 32, 33, 35, 36))
CLEAR = "\033[2J\033[H"


def _learn(brain: GOTMBrain, *active: int) -> None:
    """Let the brain learn one chunk that drives exactly the named neurons over their threshold.

    Parameters
    ----------
    brain : GOTMBrain
        The brain that learns.
    *active : int
        Indices of the neurons that spike in this step.
    """
    vector = np.zeros(brain.n_neurons)
    vector[list(active)] = 100.0
    step = brain.learn_step(ContentChunk("demo", "a.md", 0, "text", "markdown", 1.0), vector)
    assert step.n_spikes == len(active)


def _frame(
    brain: GOTMBrain, capsys: pytest.CaptureFixture[str], view: TerminalDashboard | None = None
) -> str:
    """Return what the dashboard prints for the brain.

    Parameters
    ----------
    brain : GOTMBrain
        The brain to draw.
    capsys : pytest.CaptureFixture[str]
        Holds the printed frame.
    view : TerminalDashboard | None
        The dashboard, or None for one that leaves the screen as it is.

    Returns
    -------
    str
        The frame with its colour codes.
    """
    capsys.readouterr()
    (view or TerminalDashboard(clear_screen=False)).draw(brain)
    return capsys.readouterr().out


def test_the_raster_grades_the_spikes_of_the_last_steps(capsys: pytest.CaptureFixture[str]) -> None:
    """No spike is a dim dot, up to 3 are green, up to 8 yellow and more red."""
    brain = GOTMBrain(n_neurons=12)
    for count in (1, 0, 3, 8, 9):
        _learn(brain, *range(count))
    frame = _frame(brain, capsys, TerminalDashboard(max_raster_steps=4))
    assert f"{DIM}·{RESET}{GREEN}│{RESET}{YELLOW}║{RESET}{RED}█{RESET}\n" in frame
    assert "(last 4 steps)" in frame
    assert "Neurons: 12  │  Steps: 5  │  Spikes: 21  │  Backend: emulated" in frame
    assert "LLM: ✗" in frame
    assert "Directive History" in frame
    assert frame.startswith(CLEAR)
    assert repr(TerminalDashboard(max_raster_steps=4)) == "TerminalDashboard(max_raster=4)"


def test_the_energy_bars_grade_what_the_spikes_left(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A rested neuron has a full green bar, one after 9 spikes a yellow and after 19 a red one."""
    monkeypatch.setenv("COLUMNS", "9")
    brain = GOTMBrain(n_neurons=3)
    for step in range(19):
        _learn(brain, *((0, 1) if step < 9 else (0,)))
    spent, tired, rested = (neuron.atp_level for neuron in brain.neurons)
    assert spent < 0.3 < tired < 0.7 < rested == 1.0
    frame = _frame(brain, capsys)
    assert f"  {RED}░░{RESET} {YELLOW}█░{RESET} {GREEN}██{RESET} \n" in frame
    assert "more)" not in frame
    assert not frame.startswith(CLEAR)


def test_zero_energy_keeps_the_same_scale_as_a_rested_neuron(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Even when a spike spends all the ATP, both bars occupy two cells."""
    monkeypatch.setenv("COLUMNS", "6")
    brain = GOTMBrain(n_neurons=2)
    brain.neurons[0].atp_consumption = 1.0
    _learn(brain, 0)
    assert [neuron.atp_level for neuron in brain.neurons] == [0.0, 1.0]
    assert f"  {RED}░░{RESET} {GREEN}██{RESET} \n" in _frame(brain, capsys)


def test_a_narrow_terminal_hides_neurons_and_says_how_many(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Three columns hold one bar. The frame counts the remaining neurons."""
    brain = GOTMBrain(n_neurons=12)
    monkeypatch.setenv("COLUMNS", "9")
    assert f"  {DIM}(+9 more){RESET}" in _frame(brain, capsys)
    monkeypatch.setenv("COLUMNS", "36")
    assert "more)" not in _frame(brain, capsys)


def test_the_map_is_drawn_relative_to_its_largest_site(capsys: pytest.CaptureFixture[str]) -> None:
    """A measured site fills a red block and a map of zeros is flat and dim."""
    brain = GOTMBrain(n_neurons=4)
    brain.pool.update_rate = 1.0
    brain.pool.apply_measurement(0)
    frame = _frame(brain, capsys)
    assert "Entanglement Map\033[0m  (avg=0.250000)\n  \033[38;5;196m█\033[0m" in frame
    brain.pool.apply_measurement(0, intensity=0.0)
    assert f"(avg=0.000000)\n  {f'{DIM}▁{RESET}' * 4}\n" in _frame(brain, capsys)


def test_a_brain_that_has_not_learnt_has_no_raster(capsys: pytest.CaptureFixture[str]) -> None:
    """Without a step there is neither a raster nor a list of directives."""
    frame = _frame(GOTMBrain(n_neurons=2), capsys)
    assert "GOTM Quantum Cognition Brain" in frame
    assert "Spike Raster" not in frame
    assert "Directive History" not in frame


def test_the_directives_of_a_saved_brain_keep_their_colours(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The three directives have a colour each and any other is dim."""
    brain = GOTMBrain(n_neurons=2)
    for _ in range(4):
        _learn(brain)
    saved = tmp_path / "brain.json"
    brain.save_state(str(saved))
    # A saved history can include labels from an earlier version of the caller.
    state = json.loads(saved.read_text(encoding="utf-8"))
    for step, directive in zip(
        state["history"], ("FOCUS", "EXPLORE", "STABILIZE", "REST"), strict=True
    ):
        step["directive"] = directive
    saved.write_text(json.dumps(state), encoding="utf-8")
    brain.load_state(str(saved))
    assert f"  {CYAN}F{RESET} {MAGENTA}E{RESET} {GREEN}S{RESET} {DIM}R{RESET} \n" in _frame(
        brain, capsys
    )


def test_the_dashboard_names_its_raster_window() -> None:
    """The representation holds the number of steps in the raster."""
    assert repr(TerminalDashboard(max_raster_steps=7)) == "TerminalDashboard(max_raster=7)"


@pytest.mark.parametrize("columns", [None, "0", "invalid"])
def test_a_frame_on_a_pipe_uses_the_default_width(tmp_path: Path, columns: str | None) -> None:
    """With stdout on a pipe and no dimensions a frame has room for 26 bars."""
    env = os.environ.copy()
    for key in ("COLUMNS", "LINES", "SC_NEUROCORE_GOTM_ROOT"):
        env.pop(key, None)
    if columns is not None:
        env["COLUMNS"] = columns
    root = Path(__file__).resolve().parents[2]
    env["PYTHONPATH"] = os.pathsep.join(map(str, [root / "src", root]))
    env["PYTHONIOENCODING"] = "utf-8"
    result = subprocess.run(
        [
            sys.executable,
            "-P",
            "-c",
            "from sc_neurocore.quantum_cognition import GOTMBrain\n"
            "from sc_neurocore.quantum_cognition.dashboard import TerminalDashboard\n"
            "TerminalDashboard(clear_screen=False).draw(GOTMBrain(n_neurons=30))",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        encoding="utf-8",
        check=True,
        timeout=time_limit(300),
    )
    assert result.stdout.count(f"{GREEN}██{RESET} ") == 26
    assert f"{DIM}(+4 more){RESET}" in result.stdout
    assert CLEAR not in result.stdout


def test_only_the_most_recent_ten_directives_are_shown(capsys: pytest.CaptureFixture[str]) -> None:
    """The raster can span more steps than the line of directives."""
    brain = GOTMBrain(n_neurons=2)
    for _ in range(12):
        _learn(brain)
    frame = _frame(brain, capsys, TerminalDashboard(max_raster_steps=12))
    assert "(last 12 steps)" in frame
    assert frame.count(f"{GREEN}S{RESET} ") == 10
