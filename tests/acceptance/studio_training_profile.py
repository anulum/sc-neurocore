# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Public and private training failures in the installed Studio

"""Exercise both TrainingJob entry points without adding test packages to the wheels.

Each installed interpreter runs this file with -I. The base installation lacks
PyTorch. The CPU installation can train, but lacks torchvision. Both conditions
have specific public remedies. An unrelated model mismatch has none.
"""

from __future__ import annotations

import argparse
import json
import runpy
import sys
import tempfile
import threading
import time
from pathlib import Path

from sc_neurocore.studio.platform.jobs import StudioJobContext
from sc_neurocore.studio.training import HAS_TORCH, TrainingJob
from sc_neurocore.studio.training_refusals import TRAINING_NEEDS_PYTORCH, TrainingRefusal

_MISSING_VISION = (
    "The MNIST dataset needs torchvision, which is not installed here; "
    "install it or choose the synthetic dataset. No other data was substituted."
)
_CONFIG: dict[str, object] = {
    "dataset": "synthetic",
    "seed": 7,
    "epochs": 1,
    "timesteps": 2,
    "batch_size": 64,
    "hidden": [8],
}


def _check_failure(job: TrainingJob, code: str | None, message: str) -> None:
    """Match the event with the expected worker code and the final in-memory status."""
    time_limit = runpy.run_path(str(Path(__file__).resolve().parents[2] / "tools/host_limits.py"))[
        "time_limit"
    ]
    deadline = time.monotonic() + time_limit(120)
    event = job.metrics.get(timeout=time_limit(120))
    assert event["event"] == "error", event["event"]
    assert event["data"] == {
        "failure_schema": "studio.worker.failure.v1",
        "refusal_code": code,
        "message": message,
    }
    # The in-process worker publishes the event just before setting its terminal state.
    while job.status == "running" and time.monotonic() < deadline:
        time.sleep(0.01)
    assert job.status == "failed" and job.metrics.empty()
    assert job.final_metrics is None and job.weight_checkpoint is None


def _check_files(job: TrainingJob, directory: Path, message: str) -> None:
    """Check the same job's persisted public status and evidence after failure."""
    status = json.loads((directory / "training/status.json").read_text())
    evidence = json.loads((directory / "training/evidence.json").read_text())
    assert status["job_id"] == job.id
    assert status["status"] == evidence["status"] == "failed"
    assert status["error"] == evidence["error_message"] == message
    assert status["weight_checkpoint"] is None
    assert not (directory / "training/model_state.pt").exists()


def _exercise(config: dict[str, object], code: str | None, message: str) -> None:
    """Run a real refusal or an incompatible network through both supported workers."""
    weights = None
    if code is None:
        from sc_neurocore.training import SpikingNet

        weights = SpikingNet(n_input=64, n_hidden=16, n_output=10, n_layers=1).state_dict()
    job = TrainingJob(config, initial_state_dict=weights)
    job.start()
    _check_failure(job, code, message)

    with tempfile.TemporaryDirectory() as folder:
        directory = Path(folder) / "sj_installed_training"
        directory.mkdir()
        context = StudioJobContext(
            job_id=directory.name,
            work_dir=directory,
            cancel_event=threading.Event(),
            max_artifact_bytes=50_000_000,
        )
        worker = TrainingJob(config, job_id=context.job_id, initial_state_dict=weights)
        try:
            worker.run_blocking(context)
        except ValueError as error:
            if code is None:
                assert type(error) is ValueError
                assert "incompatible with the target architecture" in str(error)
                assert str(error) != message
            else:
                assert isinstance(error, TrainingRefusal)
                assert str(error) == message
            assert worker.error == job.error == str(error)
        else:
            raise AssertionError("A refused training request produced a result")
        _check_failure(worker, code, message)
        _check_files(worker, directory, message)


def main() -> None:
    """Check the selected installation and print only the verified public outcomes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=["base", "cpu"])
    profile: str = parser.parse_args().profile
    if not __debug__ or not sys.flags.isolated:
        raise RuntimeError("Run with -I and assertions enabled")
    assert (profile == "cpu") == HAS_TORCH
    if profile == "base":
        code = "training_needs_pytorch"
        _exercise(_CONFIG, code, TRAINING_NEEDS_PYTORCH)
    else:
        code = "training_mnist_torchvision"
        _exercise({**_CONFIG, "dataset": "mnist"}, code, _MISSING_VISION)
        _exercise(_CONFIG, None, "Studio job failed.")
    print(json.dumps({"profile": profile, "refusal": code, "interpreter": sys.executable}))


if __name__ == "__main__":
    main()
