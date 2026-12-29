# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio training job lifecycle

"""Focused suite: TestJobLifecycle from former test_studio_training.py."""

from __future__ import annotations

from sc_neurocore.studio.platform.jobs_failures import GENERIC_JOB_FAILURE
from pathlib import Path
import itertools
import json
import math
import pytest
import threading
from tests.studio_training_support import (
    STUDIO_ACTION_EVIDENCE_SCHEMA_VERSION,
    StudioJobCancelled,
    StudioJobContext,
    StudioJobManager,
    TrainingJob,
    get_training_status,
    list_jobs,
    start_training,
    stop_training,
)
from tools.host_limits import time_limit


# The smallest synthetic network the training contract admits, one epoch.
_SMALLEST_RUN = {
    "dataset": "synthetic",
    "epochs": 1,
    "batch_size": 64,
    "hidden": [4],
    "timesteps": 1,
}


def _context(job_id: str, work_dir: Path) -> StudioJobContext:
    """Return a job context with room for a small run's weights.

    Parameters
    ----------
    job_id : str
        The platform job identifier.
    work_dir : pathlib.Path
        The job's working directory; created when absent.

    Returns
    -------
    StudioJobContext
        A context whose cancel event is not set.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    return StudioJobContext(
        job_id=job_id,
        work_dir=work_dir,
        cancel_event=threading.Event(),
        max_artifact_bytes=1_000_000,
    )


class TestJobLifecycle:
    """Exercise training creation, control and terminal evidence compatibility."""

    def test_create_job(self) -> None:
        """A newly constructed training job has no failure diagnostic."""
        job = TrainingJob({"epochs": 1, "dataset": "synthetic"})
        assert job.status == "pending"
        assert job.id.startswith("j")
        assert job.error is None

    def test_start_training_returns_job_id(self) -> None:
        """Starting a legacy training run returns its stable identifier."""
        result = start_training({"epochs": 1, "dataset": "synthetic", "batch_size": 32})
        assert "job_id" in result
        assert result["status"] == "running"

    def test_job_appears_in_list(self) -> None:
        """A started training job appears in the local registry."""
        result = start_training({"epochs": 1, "dataset": "synthetic"})
        jobs = list_jobs()
        ids = [j["job_id"] for j in jobs]
        assert result["job_id"] in ids

    def test_get_status_existing_job(self) -> None:
        """The status reader reports the recorded training state."""
        result = start_training({"epochs": 1, "dataset": "synthetic"})
        status = get_training_status(result["job_id"])
        assert status["job_id"] == result["job_id"]
        # A durable ledger reports the job's committed state rather than a
        # snapshot that has not caught up, so a run that fails immediately —
        # for instance because the optional training runtime is absent — is
        # visible here at once. Both outcomes are legitimate; a status outside
        # this set would not be.
        assert status["status"] in ("running", "completed", "pending", "failed")
        if status["status"] == "failed":
            assert status["error"]

    def test_get_status_nonexistent(self) -> None:
        """Unknown training identifiers produce the missing-job response."""
        status = get_training_status("nonexistent_id")
        assert "error" in status

    def test_stop_training(self) -> None:
        """A known legacy training job accepts a stop request."""
        result = start_training({"epochs": 50, "dataset": "synthetic"})
        stop_result = stop_training(result["job_id"])
        assert stop_result["status"] == "stopping"

    def test_stop_nonexistent(self) -> None:
        """Unknown training identifiers cannot be stopped."""
        result = stop_training("nonexistent_id")
        assert "error" in result

    def test_stop_a_local_job_the_platform_never_recorded(self, tmp_path: Path) -> None:
        """A run started without a manager has no platform record to cancel.

        The manager raises for an identifier it has never seen; that is not a
        failure of the stop request, and the local job still stops.
        """
        manager = StudioJobManager(
            root=tmp_path / "jobs",
            allowed_kinds=frozenset({"training"}),
            default_timeout_seconds=time_limit(120),
        )
        result = start_training({"epochs": 50, "dataset": "synthetic"})

        stop_result = stop_training(result["job_id"], manager)

        assert stop_result == {"job_id": result["job_id"], "status": "stopping"}

    def test_validation_stop_does_not_publish_completion(self, tmp_path: Path) -> None:
        """A real validation-phase stop seals cancelled evidence, not success."""
        torch = pytest.importorskip("torch")
        context = StudioJobContext(
            job_id="sj_training_validation_stop",
            work_dir=tmp_path,
            cancel_event=threading.Event(),
            max_artifact_bytes=1_000_000,
        )
        job = TrainingJob(
            {
                "dataset": "synthetic",
                "epochs": 1,
                "batch_size": 64,
                "hidden": [4],
                "timesteps": 1,
            },
            job_id=context.job_id,
            cancelled=lambda: not torch.is_grad_enabled(),
        )

        with pytest.raises(StudioJobCancelled, match="stopped"):
            job.run_blocking(context)

        assert job.status == "stopped"
        assert job.final_metrics is None
        assert job.weight_checkpoint is None
        evidence = json.loads((tmp_path / "training" / "evidence.json").read_text())
        assert evidence["status"] == "cancelled"

    @pytest.mark.parametrize(
        ("boundary", "epochs_reported"),
        [(1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 1)],
        ids=[
            "before the epoch",
            "before the batch",
            "after the last batch",
            "before validation",
            "after validation",
            "after the last epoch",
        ],
    )
    def test_a_stop_is_honoured_at_every_boundary_of_a_run(
        self, tmp_path: Path, boundary: int, epochs_reported: int
    ) -> None:
        """Whichever boundary first sees the request ends the run, without a result.

        One epoch of one training batch and one validation batch asks for a stop six times.
        """
        pytest.importorskip("torch")
        asked = itertools.count(1)
        context = _context(f"sj_training_stop_{boundary}", tmp_path)
        job = TrainingJob(
            {**_SMALLEST_RUN, "batch_size": 100_000},
            job_id=context.job_id,
            cancelled=lambda: next(asked) >= boundary,
        )

        with pytest.raises(StudioJobCancelled, match="stopped"):
            job.run_blocking(context)

        assert next(asked) == boundary + 1
        assert (job.status, job.final_metrics, job.weight_checkpoint) == ("stopped", None, None)
        events = [job.metrics.get_nowait()["event"] for _ in range(job.metrics.qsize())]
        assert events.count("epoch") == epochs_reported
        assert events.count("stopped") == 1 and "completed" not in events

    def test_blocking_training_writes_terminal_evidence(self, tmp_path: Path) -> None:
        """A real bounded run writes its weights, status and action evidence.

        The smallest synthetic network trains for one epoch, reading
        cancellation through the probe the training process gives it.
        """
        pytest.importorskip("torch")
        context = _context("sj_training", tmp_path)
        job = TrainingJob(_SMALLEST_RUN, job_id="sj_training", cancelled=lambda: context.cancelled)

        result = job.run_blocking(context)

        assert result["training_status"] == "completed"
        metrics = result["final_metrics"]
        assert isinstance(metrics, dict)
        assert set(metrics) == {"train_loss", "train_accuracy", "val_loss", "val_accuracy"}
        assert all(math.isfinite(value) for value in metrics.values())
        assert [entry.relative_path for entry in context.artifacts] == [
            "training/model_state.pt",
            "training/model_state.json",
            "training/status.json",
            "training/evidence.json",
        ]
        evidence = json.loads((tmp_path / "training" / "evidence.json").read_text())
        assert evidence["schema_version"] == STUDIO_ACTION_EVIDENCE_SCHEMA_VERSION
        assert evidence["action_kind"] == "studio.training.run"
        assert evidence["evidence_classification"] == "training"
        assert evidence["job_id"] == "sj_training"
        assert evidence["replay_route"] == "POST /api/training/start"
        assert evidence["status"] == "completed"
        assert evidence["artifacts"][0]["relative_path"] == "training/status.json"

    def test_blocking_training_failure_writes_error_evidence(self, tmp_path: Path) -> None:
        """Failed bounded training writes failed evidence before propagating.

        A real run of a wider network supplies the weights; attaching them to
        the narrower network fails before the first optimisation step.
        """
        torch = pytest.importorskip("torch")
        wide = _context("sj_training_wide", tmp_path / "wide")
        TrainingJob(
            {**_SMALLEST_RUN, "hidden": [8]},
            job_id="sj_training_wide",
            cancelled=lambda: wide.cancelled,
        ).run_blocking(wide)
        checkpoint = torch.load(
            tmp_path / "wide" / "training" / "model_state.pt", weights_only=True
        )
        context = _context("sj_training_failed", tmp_path / "narrow")
        job = TrainingJob(
            _SMALLEST_RUN,
            job_id="sj_training_failed",
            cancelled=lambda: context.cancelled,
            initial_state_dict=checkpoint["model_state_dict"],
        )

        with pytest.raises(ValueError, match="incompatible with the target architecture"):
            job.run_blocking(context)

        evidence = json.loads((tmp_path / "narrow" / "training" / "evidence.json").read_text())
        assert evidence["error_message"] == GENERIC_JOB_FAILURE
        assert job.error == "Training weight attach is incompatible with the target architecture."
        assert evidence["status"] == "failed"

    def test_blocking_training_stop_writes_cancelled_evidence(self, tmp_path: Path) -> None:
        """A stop requested before the first epoch boundary seals cancelled evidence.

        The platform's cancel event is set before the run, and the job reads it
        through the probe the training process gives it.
        """
        pytest.importorskip("torch")
        stop = threading.Event()
        stop.set()
        context = StudioJobContext(
            job_id="sj_training_stopped",
            work_dir=tmp_path,
            cancel_event=stop,
            max_artifact_bytes=1_000_000,
        )
        job = TrainingJob(
            _SMALLEST_RUN, job_id="sj_training_stopped", cancelled=lambda: context.cancelled
        )

        with pytest.raises(StudioJobCancelled, match="stopped"):
            job.run_blocking(context)

        assert job.status == "stopped"
        assert job.final_metrics is None
        assert job.weight_checkpoint is None
        assert [entry.relative_path for entry in context.artifacts] == [
            "training/status.json",
            "training/evidence.json",
        ]
        evidence = json.loads((tmp_path / "training" / "evidence.json").read_text())
        assert evidence["status"] == "cancelled"
