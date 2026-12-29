# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the Zenith hybrid ResNet example

"""Run examples/zenith_hybrid_resnet.py through its real entry points and check what it reports.

The example trains a hybrid network with a Torch BCM layer and saves and reloads a Rust BCM layer.
These tests run it as a script and through ``main``, and check that the reloaded Rust weights equal
the saved ones, that the state file lands only in the chosen directory, and that its printed text
describes what the code does.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from tools.host_limits import time_limit

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = REPO_ROOT / "examples" / "zenith_hybrid_resnet.py"


def _load_example() -> ModuleType:
    """Import the example as a module without running its script entry point.

    Returns
    -------
    ModuleType
        The loaded example module.
    """
    spec = importlib.util.spec_from_file_location("zenith_hybrid_resnet_example", EXAMPLE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_rust_layer_round_trips_its_saved_weights(tmp_path: Path) -> None:
    """The reloaded Rust layer holds exactly the weights of the layer that was saved.

    Parameters
    ----------
    tmp_path : Path
        Receives the state file.
    """
    state_file, saved, reloaded = _load_example().save_and_reload_rust_layer(tmp_path)
    assert state_file == tmp_path / "bcm_deployment.scal"
    assert state_file.is_file() and state_file.stat().st_size > 0
    assert saved.shape == (10,)
    np.testing.assert_array_equal(reloaded, saved)


def test_training_returns_one_finite_loss_per_step() -> None:
    """Training reports one finite loss per Adam step."""
    example = _load_example()
    example.set_deterministic_mode(seed=1337)
    losses = example.train(example.HybridResNet(), steps=2)
    assert len(losses) == 2
    assert all(np.isfinite(loss) for loss in losses)


def test_main_reports_equal_weights_and_writes_only_into_the_chosen_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``main`` returns 0, writes only the state file into its directory and reports the check.

    Parameters
    ----------
    tmp_path : Path
        Receives the state file.
    capsys : pytest.CaptureFixture[str]
        Captures the printed report.
    """
    assert _load_example().main(tmp_path) == 0
    assert sorted(path.name for path in tmp_path.iterdir()) == ["bcm_deployment.scal"]
    out = capsys.readouterr().out
    assert "Reloaded weights equal the saved weights (shape (10,))." in out
    assert out.count("loss = ") == 3


def test_main_reports_differing_weights_with_exit_code_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``main`` returns 1 and says so when the reloaded weights differ from the saved ones.

    Parameters
    ----------
    tmp_path : Path
        Receives the state file.
    capsys : pytest.CaptureFixture[str]
        Captures the printed report.
    """
    example = _load_example()

    def differing(out_dir: Path) -> tuple[Path, np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """Round-trip the real layer, then report reloaded weights that differ by one.

        Parameters
        ----------
        out_dir : Path
            Receives the state file.

        Returns
        -------
        tuple of (Path, numpy.ndarray, numpy.ndarray)
            The real state file and saved weights, and the reloaded weights plus one.
        """
        state_file, saved, reloaded = example.save_and_reload_rust_layer(out_dir)
        return state_file, saved, reloaded + 1.0

    assert example.main(tmp_path, round_trip=differing) == 1
    assert "Reloaded weights differ from the saved weights." in capsys.readouterr().out


def test_cli_writes_into_the_given_directory(tmp_path: Path) -> None:
    """With a directory argument, the command-line entry writes the state file there and returns 0.

    Parameters
    ----------
    tmp_path : Path
        The directory passed on the command line.
    """
    assert _load_example().cli([str(tmp_path)]) == 0
    assert (tmp_path / "bcm_deployment.scal").is_file()


def test_cli_without_arguments_uses_a_temporary_directory() -> None:
    """Without arguments, the command-line entry succeeds using a temporary directory."""
    assert _load_example().cli([]) == 0


def test_an_explicit_reward_reaches_the_bcm_layer() -> None:
    """A caller-supplied reward vector is accepted and the output keeps one value per class."""
    import torch

    example = _load_example()
    example.set_deterministic_mode(seed=7)
    model = example.HybridResNet()
    out = model(torch.randn(1, 3, 224, 224), global_reward=torch.full((10,), 0.25), dt=0.5)
    assert tuple(out.shape) == (1, 10)
    assert bool(torch.isfinite(out).all())


def test_the_script_entry_point_runs_and_cleans_up_after_itself(tmp_path: Path) -> None:
    """Run as a script without arguments, the example succeeds and leaves no file in its working directory.

    Parameters
    ----------
    tmp_path : Path
        Working directory of the script run.
    """
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(REPO_ROOT / "src"), str(REPO_ROOT)]))
    result = subprocess.run(
        [sys.executable, str(EXAMPLE)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=time_limit(1800),
    )
    assert result.returncode == 0, result.stderr
    assert "Reloaded weights equal the saved weights" in result.stdout
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("phrase", ["Exfiltrate", "Exascale", "Canonicalized", "STDP Jacobian"])
def test_the_example_text_describes_what_the_code_does(phrase: str) -> None:
    """The example no longer carries wording its code does not do.

    Parameters
    ----------
    phrase : str
        A phrase from the former text that overstated or misnamed the behaviour.
    """
    assert phrase not in EXAMPLE.read_text(encoding="utf-8")
