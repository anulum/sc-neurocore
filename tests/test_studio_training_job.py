# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio training-job execution tests

"""Exercise real TrainingJob execution, artefacts, and optional backends."""

from __future__ import annotations

import io
import json
import math
import queue
import struct
import subprocess
import sys
import threading
import time
from importlib import import_module
from pathlib import Path
from typing import cast

import pytest

from sc_neurocore.studio.platform.jobs import StudioJobCancelled, StudioJobContext
from sc_neurocore.studio.platform.jobs_worker_refusals import (
    WORKER_FAILURE_SCHEMA,
    worker_job_error,
)
from sc_neurocore.studio.platform.training_process import run_training_process_task
from sc_neurocore.studio.platform.training_weights import (
    TRAINING_WEIGHT_ARTIFACT_PATH,
    TRAINING_WEIGHT_METADATA_ARTIFACT_PATH,
)
from sc_neurocore.studio.training import TRAINING_EVENT_LOG_ARTIFACT_PATH, TrainingJob
from sc_neurocore.studio.training_refusals import TRAINING_NEEDS_PYTORCH
from tests.studio_reduced_interpreter import (
    PACKAGE_ROOT,
    reduced_interpreter,
    run_in_reduced_interpreter,
)
from tools.host_limits import time_limit

#: The seed now travels in the request rather than in ambient process state,
#: so a checkpoint's recorded seed is what actually produced the run.
_SYNTHETIC_CONFIG = {
    "dataset": "synthetic",
    "epochs": 1,
    "batch_size": 64,
    "hidden": [8],
    "timesteps": 2,
    "seed": 20260714,
}


def _context(tmp_path: Path, job_id: str, *, cancelled: bool = False) -> StudioJobContext:
    work_dir = tmp_path / job_id
    work_dir.mkdir()
    cancel_event = threading.Event()
    if cancelled:
        cancel_event.set()
    return StudioJobContext(
        job_id=job_id,
        work_dir=work_dir,
        cancel_event=cancel_event,
        max_artifact_bytes=50_000_000,
    )


# Reproducible weight-artefact contract. The raw serialised-tensor bytes are NOT
# reproducible across the heterogeneous CI runner fleet: single-precision training
# gives identical metrics to six decimals on every CPU, but AVX-512 vs AVX2 FMA
# rounding perturbs the low bits, so a sha256 byte digest is a runner lottery (seen
# 0c1133b… on one runner, 24b6f6c… on another for the same commit + torch pin). Pin
# the reproducible contract instead: the state-dict structure (keys/dtype/shape) and
# each tensor's L2 norm within a tolerance the six-decimal-stable metrics prove holds
# (abs=1e-3 is ~60x the ~1.6e-5 cross-arch float32 accumulation spread). NEVER a byte
# pin on a hardware-nondeterministic tensor.
_EXPECTED_WEIGHT_STATE: dict[str, tuple[str, tuple[int, ...], float]] = {
    "lifs.0._beta_val": ("torch.float32", (), 0.9),
    "lifs.0._threshold_val": ("torch.float32", (), 1.0),
    "lifs.1._beta_val": ("torch.float32", (), 0.9),
    "lifs.1._threshold_val": ("torch.float32", (), 1.0),
    "linears.0.bias": ("torch.float32", (8,), 0.208001),
    "linears.0.weight": ("torch.float32", (8, 64), 1.642043),
    "linears.1.bias": ("torch.float32", (10,), 0.625640),
    "linears.1.weight": ("torch.float32", (10, 8), 1.703802),
}


def _assert_weight_state(
    weights_payload: bytes, expected: dict[str, tuple[str, tuple[int, ...], float]]
) -> None:
    torch = import_module("torch")
    checkpoint = torch.load(io.BytesIO(weights_payload), map_location="cpu", weights_only=True)
    state_dict = checkpoint["model_state_dict"]
    assert set(state_dict) == set(expected)
    for name, (dtype, shape, norm) in expected.items():
        tensor = state_dict[name].detach().cpu().contiguous()
        assert str(tensor.dtype) == dtype
        assert tuple(tensor.shape) == shape
        assert torch.isfinite(tensor).all()
        assert float(tensor.float().norm()) == pytest.approx(norm, abs=1e-3)


def _wait_for_terminal(job: TrainingJob) -> None:
    deadline = time.monotonic() + time_limit(300)
    while job.status not in {"completed", "failed", "stopped"}:
        if time.monotonic() >= deadline:
            pytest.fail("training job did not reach a terminal state")
        time.sleep(0.01)


def test_seeded_synthetic_training_preserves_metrics_and_weight_artifact(
    tmp_path: Path,
) -> None:
    """A seeded real run pins the parent-compatible metrics and tensor state."""
    import_module("torch")
    context = _context(tmp_path, "sj_training_seeded")

    result = run_training_process_task(context, dict(_SYNTHETIC_CONFIG))

    expected_metrics = {
        "train_accuracy": 0.1172,
        "train_loss": 2.302585,
        "val_accuracy": 0.125,
        "val_loss": 2.302585,
    }
    assert result["training_status"] == "completed"
    assert result["final_metrics"] == expected_metrics
    metadata = json.loads(
        (tmp_path / context.job_id / TRAINING_WEIGHT_METADATA_ARTIFACT_PATH).read_text()
    )
    assert metadata["architecture"] == "64->8->10"
    assert metadata["parameter_count"] == 610
    weights = (tmp_path / context.job_id / TRAINING_WEIGHT_ARTIFACT_PATH).read_bytes()
    _assert_weight_state(weights, _EXPECTED_WEIGHT_STATE)
    events = [
        json.loads(line)
        for line in (tmp_path / context.job_id / TRAINING_EVENT_LOG_ARTIFACT_PATH)
        .read_text()
        .splitlines()
    ]
    assert [event["event"] for event in events] == ["config", "epoch", "completed"]


def test_every_epoch_reports_a_rate_for_every_spiking_layer(tmp_path: Path) -> None:
    """Even one timestep runs every layer, so no epoch leaves a layer out.

    The expected names are those that the monitor finds in a network of the same shape: a layer
    that is registered and never runs would be missing from the reported rates.
    """
    training = import_module("sc_neurocore.training")
    network = training.SpikingNet(n_input=16, n_hidden=[8, 4], n_output=10, n_layers=2)
    registered = set(training.SpikeMonitor(network).layer_names)
    context = _context(tmp_path, "sj_training_layer_rates")
    config = {**_SYNTHETIC_CONFIG, "epochs": 2, "hidden": [8, 4], "timesteps": 1}

    run_training_process_task(context, config)

    log = tmp_path / context.job_id / TRAINING_EVENT_LOG_ARTIFACT_PATH
    events = [json.loads(line) for line in log.read_text().splitlines()]
    epochs = [event["data"]["layer_spike_rates"] for event in events if event["event"] == "epoch"]
    assert registered == {"lifs.0", "lifs.1", "lifs.2"}
    assert [set(rates) for rates in epochs] == [registered] * 2
    assert all(0.0 <= rate <= 1.0 for rates in epochs for rate in rates.values())


@pytest.mark.parametrize(
    ("batch_size", "trained", "validated"),
    [(103, 309, 103), (104, 312, 103), (409, 409, 103), (410, 409, 103), (100_000, 409, 103)],
)
def test_no_batch_size_leaves_a_split_unused(
    tmp_path: Path, batch_size: int, trained: int, validated: int
) -> None:
    """Every batch size trains and validates on real samples; only a spare part batch is left out.

    The accuracies are whole counts of correct samples over the samples served.
    """
    import_module("torch")
    context = _context(tmp_path, f"sj_training_batch_{batch_size}")
    config = {**_SYNTHETIC_CONFIG, "batch_size": batch_size}

    metrics = run_training_process_task(context, config)["final_metrics"]

    assert isinstance(metrics, dict)
    for split, served in (("train", trained), ("val", validated)):
        assert metrics[f"{split}_loss"] == pytest.approx(math.log(10), abs=0.05)
        correct = round(metrics[f"{split}_accuracy"] * served)
        assert correct > 0
        assert metrics[f"{split}_accuracy"] == round(correct / served, 4)


def test_bounded_metric_queue_keeps_latest_event() -> None:
    """A saturated metric queue evicts old events without blocking training."""
    torch = import_module("torch")
    torch.manual_seed(7)
    job = TrainingJob(
        {
            "dataset": "synthetic",
            "epochs": 1,
            "batch_size": 1024,
            "hidden": [8],
            "timesteps": 1,
            "learn_beta": True,
            "learn_threshold": True,
            "max_grad_norm": 0.0,
        },
        job_id="sj_training_bounded_queue",
    )
    job.metrics = queue.Queue(maxsize=1)

    job.start()
    _wait_for_terminal(job)

    assert job.status == "completed"
    assert job.final_metrics is not None
    assert job.final_metrics["train_loss"] > 0 and job.final_metrics["val_loss"] > 0
    deadline = time.monotonic() + time_limit(300)
    terminal_event: dict[str, object] | None = None
    while terminal_event is None:
        try:
            event = job.metrics.get_nowait()
        except queue.Empty:
            if time.monotonic() >= deadline:
                pytest.fail("training job did not publish its terminal metric event")
            time.sleep(0.01)
            continue
        if event["event"] == "completed":
            terminal_event = cast(dict[str, object], event)
    assert terminal_event["event"] == "completed"


_WITHOUT_TORCH = """
import importlib.util
import json
import sys
import time

from sc_neurocore.studio import training

job = training.TrainingJob({"dataset": "synthetic"}, job_id="sj_no_torch")
job.start()
deadline = time.monotonic() + float(sys.argv[1])
while job.status not in {"completed", "failed", "stopped"} and time.monotonic() < deadline:
    time.sleep(0.01)
print(json.dumps({
    "origin": training.__file__,
    "torch_installed": importlib.util.find_spec("torch") is not None,
    "has_torch": training.HAS_TORCH,
    "status": job.status,
    "error": job.error,
}))
"""


def test_training_job_fails_cleanly_when_torch_is_unavailable(tmp_path: Path) -> None:
    """Without PyTorch installed, a training job ends with an actionable error.

    The job runs in an interpreter where Torch, and torchvision which needs it,
    are genuinely not installed.
    """
    python = reduced_interpreter(tmp_path / "without-torch", withheld=["torch"])

    answer = run_in_reduced_interpreter(python, _WITHOUT_TORCH, str(time_limit(300)))

    assert Path(answer["origin"]).is_relative_to(PACKAGE_ROOT)
    assert answer["torch_installed"] is False
    assert answer["has_torch"] is False
    assert answer["status"] == "failed"
    assert answer["error"] == TRAINING_NEEDS_PYTORCH


def test_an_analysis_worker_does_not_import_torch() -> None:
    """Importing the analysis task, and the Studio routers with it, leaves Torch unloaded.

    Workers run under an address-space limit; a Torch build with its GPU
    libraries maps gigabytes that an analysis never uses.
    """
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "import sc_neurocore.studio.api.analysis_jobs\n"
            "import sc_neurocore.studio.training\n"
            "print('torch' in sys.modules)",
        ],
        capture_output=True,
        text=True,
        timeout=time_limit(1800),
        check=True,
    )
    assert probe.stdout.strip() == "False"


_WITH_MNIST_FILES = """
import json
import sys
import threading
from pathlib import Path

import torch

from sc_neurocore.studio.platform.jobs import StudioJobContext
from sc_neurocore.studio.training import TrainingJob

work_dir = Path(sys.argv[1])
work_dir.mkdir()
torch.manual_seed(11)
context = StudioJobContext(
    job_id=work_dir.name,
    work_dir=work_dir,
    cancel_event=threading.Event(),
    max_artifact_bytes=50_000_000,
)
job = TrainingJob(
    {
        "dataset": "mnist",
        "epochs": 1,
        "batch_size": 4,
        "hidden": [4],
        "timesteps": 1,
        "max_grad_norm": 0.0,
    },
    job_id=context.job_id,
)
print(json.dumps({"status": job.run_blocking(context)["training_status"]}))
"""


def test_mnist_adapter_trains_through_a_protocol_compatible_dataset(tmp_path: Path) -> None:
    """The MNIST route reads real MNIST files through the real torchvision dataset, end to end.

    A small dataset in the MNIST file format sits where Studio looks for it,
    ``~/.cache/mnist`` under the home directory of a child process, so torchvision
    finds the files present and loads them without downloading anything.
    """
    import_module("torchvision")
    home = tmp_path / "home"
    raw = home / ".cache" / "mnist" / "MNIST" / "raw"
    raw.mkdir(parents=True)
    for prefix, count in (("train", 8), ("t10k", 4)):
        pixels = bytes((index * 7) % 256 for index in range(count * 28 * 28))
        (raw / f"{prefix}-images-idx3-ubyte").write_bytes(
            struct.pack(">IIII", 2051, count, 28, 28) + pixels
        )
        (raw / f"{prefix}-labels-idx1-ubyte").write_bytes(
            struct.pack(">II", 2049, count) + bytes(index % 10 for index in range(count))
        )
    work_dir = tmp_path / "sj_training_mnist"

    answer = run_in_reduced_interpreter(
        Path(sys.executable), _WITH_MNIST_FILES, str(work_dir), environment={"HOME": str(home)}
    )

    assert answer["status"] == "completed"
    metadata = json.loads((work_dir / TRAINING_WEIGHT_METADATA_ARTIFACT_PATH).read_text())
    assert metadata["architecture"] == "784->4->10"


_WITHOUT_TORCHVISION = """
import importlib.util
import json
import sys
import threading
from pathlib import Path

from sc_neurocore.studio.platform.jobs import StudioJobContext
from sc_neurocore.studio.platform.jobs_worker_refusals import worker_refusal_code
from sc_neurocore.studio.training import TrainingJob
from sc_neurocore.studio.training_refusals import TrainingRefusal

work_dir = Path(sys.argv[1])
work_dir.mkdir()
context = StudioJobContext(
    job_id=work_dir.name,
    work_dir=work_dir,
    cancel_event=threading.Event(),
    max_artifact_bytes=50_000_000,
)
job = TrainingJob(
    {"dataset": "mnist", "epochs": 1, "batch_size": 1024, "hidden": [8], "timesteps": 1},
    job_id=context.job_id,
)
answer = {
    "torch_installed": importlib.util.find_spec("torch") is not None,
    "torchvision_installed": importlib.util.find_spec("torchvision") is not None,
}
try:
    job.run_blocking(context)
except TrainingRefusal as refusal:
    answer.update(refusal=str(refusal), code=worker_refusal_code(refusal))
answer["status"] = job.status
print(json.dumps(answer))
"""


def test_mnist_without_torchvision_fails_instead_of_training_on_other_data(
    tmp_path: Path,
) -> None:
    """A run that asked for MNIST never trains on anything else under that name.

    The job runs in an interpreter where Torch is installed and torchvision
    genuinely is not.
    """
    import_module("torch")
    python = reduced_interpreter(tmp_path / "without-torchvision", withheld=["torchvision"])
    work_dir = tmp_path / "sj_training_mnist_missing"

    answer = run_in_reduced_interpreter(python, _WITHOUT_TORCHVISION, str(work_dir))

    assert answer["torch_installed"] is True
    assert answer["torchvision_installed"] is False
    refusal = answer["refusal"]
    assert "needs torchvision" in refusal
    assert "No other data was substituted" in refusal
    assert answer["status"] == "failed"
    status = json.loads((work_dir / "training" / "status.json").read_text())
    assert status["status"] == "failed"
    # The reason is an owned training refusal, so the readable status repeats it whole.
    assert status["error"] == refusal
    # A process worker reports this reason as a finite code and the supervisor
    # renders the same source-owned text for it.
    assert answer["code"] == "training_mnist_torchvision"
    rendered = worker_job_error(
        {"failure_schema": WORKER_FAILURE_SCHEMA, "refusal_code": "training_mnist_torchvision"},
        diagnostic="private",
    )
    assert rendered.public_message == refusal
    assert not (work_dir / TRAINING_WEIGHT_METADATA_ARTIFACT_PATH).exists()


def test_initial_state_dict_loads_strictly_and_rejects_incompatible_state(
    tmp_path: Path,
) -> None:
    """Initial weights load through the real model and fail closed on mismatch."""
    torch = import_module("torch")
    from sc_neurocore.training import SpikingNet

    model = SpikingNet(n_input=64, n_hidden=8, n_output=10, n_layers=1)
    valid_context = _context(tmp_path, "sj_training_initial_valid")
    valid_job = TrainingJob(
        {**_SYNTHETIC_CONFIG, "batch_size": 1024},
        job_id=valid_context.job_id,
        initial_state_dict=model.state_dict(),
    )

    valid_result = valid_job.run_blocking(valid_context)

    assert valid_result["training_status"] == "completed"
    assert any(event["event"] == "attach" for event in list(valid_job.metrics.queue))

    invalid_context = _context(tmp_path, "sj_training_initial_invalid")
    invalid_job = TrainingJob(
        {**_SYNTHETIC_CONFIG, "batch_size": 1024},
        job_id=invalid_context.job_id,
        initial_state_dict={"not-a-model-key": torch.zeros(1)},
    )
    with pytest.raises(ValueError, match="incompatible with the target architecture"):
        invalid_job.run_blocking(invalid_context)
    evidence = json.loads(
        (tmp_path / invalid_context.job_id / "training/evidence.json").read_text()
    )
    assert evidence["status"] == "failed"


def test_cancellation_is_honoured_at_epoch_and_batch_boundaries(tmp_path: Path) -> None:
    """Process and injected cancellation probes stop at their documented boundaries."""
    import_module("torch")
    cancelled_context = _context(tmp_path, "sj_training_cancelled", cancelled=True)
    with pytest.raises(StudioJobCancelled, match="stopped"):
        run_training_process_task(cancelled_context, dict(_SYNTHETIC_CONFIG))
    cancelled_events = [
        json.loads(line)
        for line in (tmp_path / cancelled_context.job_id / TRAINING_EVENT_LOG_ARTIFACT_PATH)
        .read_text()
        .splitlines()
    ]
    assert [event["event"] for event in cancelled_events] == ["config", "stopped"]

    checks = 0

    def cancel_during_first_batch() -> bool:
        nonlocal checks
        checks += 1
        return checks >= 2

    batch_context = _context(tmp_path, "sj_training_batch_cancel")
    batch_job = TrainingJob(
        {**_SYNTHETIC_CONFIG, "timesteps": 1},
        job_id=batch_context.job_id,
        cancelled=cancel_during_first_batch,
    )
    with pytest.raises(StudioJobCancelled, match="stopped"):
        batch_job.run_blocking(batch_context)

    # A stop inside the first batch ends the run there: no epoch is reported as
    # trained and no metrics or weights are published for the partial epoch.
    assert batch_job.status == "stopped"
    assert batch_job.final_metrics is None
    assert batch_job.weight_checkpoint is None
    batch_events = []
    while not batch_job.metrics.empty():
        batch_events.append(batch_job.metrics.get_nowait())
    assert (batch_events[-1]["event"], batch_events[-1]["data"]) == ("stopped", {"epoch": 0})
    assert "epoch" not in [event["event"] for event in batch_events]
    evidence = json.loads((tmp_path / batch_context.job_id / "training/evidence.json").read_text())
    assert evidence["status"] == "cancelled"
