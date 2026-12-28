# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio training exact resume

"""Continuing a run must reach the same place as never stopping it.

The acceptance case is a real one: train two epochs; separately train one,
stop, and resume for the second. If the resume is exact the two agree on every
metric, and if it is only a warm start they do not — because a warm start
throws away the optimiser's moment estimates and restarts the shuffle order.
These cases hold both halves of that, and hold the refusals that stop a saved
position being restored into a run it does not belong to.
"""

from __future__ import annotations

import io
import json
import os
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.datasets.encoders import EventBinning
from sc_neurocore.datasets.manifest import build_manifest
from sc_neurocore.datasets.splits import group_split
from sc_neurocore.studio.event_training_contract import EventTrainingContract
from sc_neurocore.studio.event_training_data import DATASET_ROOT_ENV
from sc_neurocore.studio.platform.training_process import run_training_process_task
from sc_neurocore.studio.platform.training_weight_loader import load_training_resume_block
from sc_neurocore.studio.platform.jobs import StudioJobContext
from sc_neurocore.studio.training import TRAINING_EVENT_LOG_ARTIFACT_PATH, TrainingJob
from sc_neurocore.studio.platform.training_weights import TRAINING_WEIGHT_ARTIFACT_PATH
from sc_neurocore.studio.training_resume import (
    TRAINING_RESUME_SCHEMA_VERSION,
    apply_resume_state,
    capture_resume_state,
    TrainingResumeMismatch,
    TrainingResumeState,
    dataset_fingerprint,
    resume_state_from_payload,
)
from tests.event_dataset_support import write_shd
from tools.host_limits import time_limit

pytest.importorskip("torch")

#: Small enough to run twice in a test, long enough for the optimiser to hold
#: state that a warm start would discard.
_CONFIG: dict[str, Any] = {
    "dataset": "synthetic",
    "epochs": 2,
    "batch_size": 64,
    "hidden": [8],
    "timesteps": 2,
    "seed": 11,
}


def _context(tmp_path: Path, job_id: str) -> StudioJobContext:
    """Use the same bounded job directory for training and its saved artefacts."""
    root = tmp_path / job_id
    root.mkdir()
    return StudioJobContext(
        job_id=job_id,
        work_dir=root,
        cancel_event=threading.Event(),
        max_artifact_bytes=50_000_000,
    )


def _saved_checkpoint(tmp_path: Path, job_id: str, config: dict[str, Any]) -> dict[str, Any]:
    """Run a job to completion and return its loaded weight checkpoint."""
    import torch

    context = _context(tmp_path, job_id)
    result = run_training_process_task(context, dict(config))
    blob = (tmp_path / job_id / TRAINING_WEIGHT_ARTIFACT_PATH).read_bytes()
    loaded = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    return {"result": result, "checkpoint": loaded, "blob": blob}


def _resumed(
    tmp_path: Path,
    job_id: str,
    config: dict[str, Any],
    saved: dict[str, Any],
    resume: TrainingResumeState | None,
) -> dict[str, Any]:
    """Continue (or warm-start) from a saved checkpoint and run to completion."""
    context = _context(tmp_path, job_id)
    job = TrainingJob(
        dict(config),
        job_id=context.job_id,
        cancelled=lambda: context.cancelled,
        event_sink=lambda event: context.append_artifact_event(
            TRAINING_EVENT_LOG_ARTIFACT_PATH, event
        ),
        initial_state_dict=saved["checkpoint"]["model_state_dict"],
        resume_state=resume,
    )
    return job.run_blocking(context)


@pytest.fixture
def two_event_splits(tmp_path: Path) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
    """Return two run configurations over the same real recordings, split by two seeds."""
    root = tmp_path / "recordings"
    write_shd(root, {"train": [0, 0, 1, 1, 2, 2, 3, 3], "test": [4]})
    manifest = build_manifest("shd", root, version="generated-format-fixture")
    configurations = [
        {
            **_CONFIG,
            "dataset": "shd",
            "epochs": 1,
            "batch_size": 3,
            "timesteps": 4,
            "event_data": EventTrainingContract(
                manifest,
                group_split(manifest, fractions={"train": 0.5, "evaluation": 0.5}, seed=seed),
                EventBinning(1.0, 4, 700, 1, "merge"),
                "train",
                "evaluation",
            ).to_dict(),
        }
        for seed in (7, 8)
    ]
    previous = os.environ.get(DATASET_ROOT_ENV)
    os.environ[DATASET_ROOT_ENV] = str(root)
    try:
        yield configurations[0], configurations[1]
    finally:
        if previous is None:
            os.environ.pop(DATASET_ROOT_ENV, None)
        else:
            os.environ[DATASET_ROOT_ENV] = previous


class TestExactResume:
    """A resumed run continues exactly where the stopped run was."""

    def test_resuming_reaches_the_same_place_as_never_stopping(self, tmp_path: Path) -> None:
        """The acceptance case, and the reason this contract exists."""
        uninterrupted = _saved_checkpoint(tmp_path, "sj_whole", _CONFIG)
        first = _saved_checkpoint(tmp_path, "sj_first", {**_CONFIG, "epochs": 1})
        resume = resume_state_from_payload(first["checkpoint"]["resume_state"])

        resumed = _resumed(tmp_path, "sj_resumed", _CONFIG, first, resume)

        assert resume.epochs_completed == 1
        assert resumed["final_metrics"] == uninterrupted["result"]["final_metrics"]

    def test_two_resumes_can_reuse_one_saved_position(self, tmp_path: Path) -> None:
        """Both continuations must match the full run and leave the source untouched."""
        import torch

        from studio.frontend.e2e.event_training_state import same_state

        whole = _saved_checkpoint(tmp_path, "sj_reference", _CONFIG)
        first = _saved_checkpoint(tmp_path, "sj_source", {**_CONFIG, "epochs": 1})
        position = resume_state_from_payload(first["checkpoint"]["resume_state"])
        original = load_training_resume_block(first["blob"])
        for name in ("sj_branch_one", "sj_branch_two"):
            _resumed(tmp_path, name, _CONFIG, first, position)
            result = torch.load(
                tmp_path / name / TRAINING_WEIGHT_ARTIFACT_PATH,
                weights_only=True,
                map_location="cpu",
            )
            assert same_state(result, whole["checkpoint"]), name
            assert same_state(position.optimiser_state, original["optimiser_state"]), name

    def test_captured_adam_moments_survive_the_next_step(self) -> None:
        """A running optimiser may keep training after a checkpoint is captured."""
        import torch

        parameter = torch.nn.Parameter(torch.tensor([1.0]))
        optimiser = torch.optim.Adam([parameter], lr=0.01)
        torch.autograd.backward(parameter.square().sum())
        optimiser.step()
        saved = capture_resume_state(
            epochs_completed=1,
            architecture="1->1",
            config=_CONFIG,
            optimiser=optimiser,
            dataset_fingerprint="single-parameter",
        )
        reference = optimiser.state[parameter]["exp_avg"].clone()
        optimiser.zero_grad()
        torch.autograd.backward(parameter.square().sum())
        optimiser.step()
        assert not torch.equal(optimiser.state[parameter]["exp_avg"], reference)
        restored = torch.optim.Adam([torch.nn.Parameter(torch.tensor([1.0]))])
        apply_resume_state(saved, optimiser=restored, architecture="1->1", config=_CONFIG)
        state = restored.state_dict()["state"][0]
        assert state["step"].item() == 1
        assert torch.equal(state["exp_avg"], reference)

    def test_a_concurrent_in_process_run_does_not_disturb_an_exact_resume(
        self, tmp_path: Path
    ) -> None:
        """The generators are process-global, so a second run must wait its turn.

        A legacy in-process run left training in this process drew from the same
        generators while the runs below trained; the resumed run then no longer
        matched the uninterrupted one. The background run is mid-training (its
        first epoch has been reported) when the runs below start.
        """
        background = TrainingJob({**_CONFIG, "epochs": 50, "seed": 3})

        def wait_for_event(expected: str, seconds: float) -> None:
            """Require the public event or fail at the first unexpected terminal state."""
            deadline = time.monotonic() + time_limit(seconds)
            while True:
                remaining = deadline - time.monotonic()
                assert remaining > 0, f"training did not report {expected}"
                event = background.metrics.get(timeout=remaining)
                if event["event"] == expected:
                    return
                assert event["event"] not in ("stopped", "error", "completed"), event

        background.start()
        try:
            wait_for_event("epoch", 120.0)
            uninterrupted = _saved_checkpoint(tmp_path, "sj_whole_busy", _CONFIG)
            first = _saved_checkpoint(tmp_path, "sj_first_busy", {**_CONFIG, "epochs": 1})
            resume = resume_state_from_payload(first["checkpoint"]["resume_state"])
            resumed = _resumed(tmp_path, "sj_resumed_busy", _CONFIG, first, resume)
            wait_for_event("completed", 300.0)
        finally:
            background.stop()

        assert background.status == "completed"
        assert resumed["final_metrics"] == uninterrupted["result"]["final_metrics"]

    def test_a_warm_start_is_a_different_run_and_does_not_pretend_otherwise(
        self, tmp_path: Path
    ) -> None:
        """Weights alone restart the optimiser and the shuffle order."""
        uninterrupted = _saved_checkpoint(tmp_path, "sj_whole_warm", _CONFIG)
        first = _saved_checkpoint(tmp_path, "sj_first_warm", {**_CONFIG, "epochs": 1})

        warm = _resumed(tmp_path, "sj_warm", {**_CONFIG, "epochs": 1}, first, None)

        assert warm["final_metrics"] != uninterrupted["result"]["final_metrics"]

    def test_a_resume_starts_after_the_epochs_already_done(self, tmp_path: Path) -> None:
        """Neither repeating nor skipping the interrupted run's work."""
        first = _saved_checkpoint(tmp_path, "sj_first_epochs", {**_CONFIG, "epochs": 1})
        resume = resume_state_from_payload(first["checkpoint"]["resume_state"])

        context = _context(tmp_path, "sj_epoch_events")
        events: list[dict[str, object]] = []

        def sink(event: dict[str, object]) -> None:
            events.append(event)
            context.append_artifact_event(TRAINING_EVENT_LOG_ARTIFACT_PATH, event)

        job = TrainingJob(
            dict(_CONFIG),
            job_id=context.job_id,
            cancelled=lambda: context.cancelled,
            event_sink=sink,
            initial_state_dict=first["checkpoint"]["model_state_dict"],
            resume_state=resume,
        )
        job.run_blocking(context)

        config_data = next(event["data"] for event in events if event["event"] == "config")
        assert isinstance(config_data, dict) and config_data["start_epoch"] == 1
        epoch_data = [event["data"] for event in events if event["event"] == "epoch"]
        assert all(isinstance(item, dict) for item in epoch_data)
        assert [item["epoch"] for item in epoch_data if isinstance(item, dict)] == [1]


class TestResumeRefusals:
    """A saved position that does not belong to the run being started is refused."""

    def test_a_resume_into_a_different_network_is_refused(self, tmp_path: Path) -> None:
        """The saved optimiser belongs to a network this run does not have."""
        import torch

        first = _saved_checkpoint(tmp_path, "sj_arch_source", {**_CONFIG, "epochs": 1})
        resume = resume_state_from_payload(first["checkpoint"]["resume_state"])
        other = torch.optim.Adam([torch.zeros(1, requires_grad=True)], lr=1e-3)

        with pytest.raises(TrainingResumeMismatch) as raised:
            apply_resume_state(
                resume,
                optimiser=other,
                architecture="64->16->10",
                config=resume.config,
            )

        assert raised.value.field == "architecture"
        assert raised.value.to_public_detail()["error"] == "training_resume_mismatch"

    def test_a_run_whose_weights_do_not_fit_is_refused_before_the_resume(
        self, tmp_path: Path
    ) -> None:
        """The strict weight load fires first, and says so in its own words."""
        first = _saved_checkpoint(tmp_path, "sj_arch_weights", {**_CONFIG, "epochs": 1})
        resume = resume_state_from_payload(first["checkpoint"]["resume_state"])

        with pytest.raises(ValueError, match="incompatible with the target architecture"):
            _resumed(tmp_path, "sj_arch_target", {**_CONFIG, "hidden": [16]}, first, resume)

    def test_a_resume_into_a_different_configuration_is_refused(self, tmp_path: Path) -> None:
        """A different learning rate is a different experiment."""
        first = _saved_checkpoint(tmp_path, "sj_cfg_source", {**_CONFIG, "epochs": 1})
        resume = resume_state_from_payload(first["checkpoint"]["resume_state"])

        with pytest.raises(TrainingResumeMismatch) as raised:
            _resumed(tmp_path, "sj_cfg_target", {**_CONFIG, "lr": 0.5}, first, resume)

        assert raised.value.field == "configuration"

    def test_a_resume_onto_another_event_split_is_refused_before_training(
        self, tmp_path: Path, two_event_splits: tuple[dict[str, Any], dict[str, Any]]
    ) -> None:
        """The same recordings split another way are other training data."""
        config, other = two_event_splits
        first = _saved_checkpoint(tmp_path, "sj_events", config)
        resume = resume_state_from_payload(first["checkpoint"]["resume_state"])

        with pytest.raises(TrainingResumeMismatch) as refused:
            _resumed(tmp_path, "sj_other_split", {**other, "epochs": 2}, first, resume)

        assert refused.value.field == "event data contract"
        assert refused.value.expected == resume.dataset_fingerprint != refused.value.actual
        log = tmp_path / "sj_other_split" / TRAINING_EVENT_LOG_ARTIFACT_PATH
        events = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
        assert "epoch" not in [json.loads(event)["event"] for event in events]
        continued = _resumed(tmp_path, "sj_same_split", {**config, "epochs": 2}, first, resume)
        assert continued["training_status"] == "completed"

    def test_continuing_for_more_epochs_is_not_a_mismatch(self, tmp_path: Path) -> None:
        """Asking for more epochs is the ordinary reason to resume."""
        first = _saved_checkpoint(tmp_path, "sj_more_source", {**_CONFIG, "epochs": 1})
        resume = resume_state_from_payload(first["checkpoint"]["resume_state"])

        result = _resumed(tmp_path, "sj_more_target", {**_CONFIG, "epochs": 3}, first, resume)

        assert result["training_status"] == "completed"

    def test_a_checkpoint_without_a_position_supports_only_a_warm_start(self) -> None:
        """A checkpoint without a resume block is refused as a resume and supports only a warm start."""
        with pytest.raises(TrainingResumeMismatch, match="resume state"):
            resume_state_from_payload({})

    def test_a_position_from_another_resume_schema_is_refused(self) -> None:
        """A position written by another resume schema is refused."""
        with pytest.raises(TrainingResumeMismatch, match="resume schema"):
            resume_state_from_payload({"schema_version": "studio.training-resume.v99"})

    @pytest.mark.parametrize(
        ("name", "value", "found", "kind"),
        [
            ("epochs_completed", "3", "str", "int"),
            ("epochs_completed", True, "bool", "int"),
            ("epochs_completed", 3.0, "float", "int"),
            ("config", [], "list", "table"),
            ("optimiser_state", None, "NoneType", "table"),
            ("rng_state", "seeded", "str", "table"),
        ],
        ids=[
            "text-count",
            "boolean-count",
            "float-count",
            "list-config",
            "null-optimiser",
            "text-rng",
        ],
    )
    def test_a_damaged_position_is_refused_field_by_field(
        self, name: str, value: object, found: str, kind: str
    ) -> None:
        """A position whose saved field has the wrong type is refused, never converted."""
        payload: dict[str, object] = {
            "schema_version": TRAINING_RESUME_SCHEMA_VERSION,
            "epochs_completed": 2,
            "architecture": "snn-mlp",
            "config": {"epochs": 2},
            "optimiser_state": {"state": {}},
            "rng_state": {"python": []},
            "dataset_fingerprint": "sha256:0",
        }
        assert resume_state_from_payload(payload).epochs_completed == 2
        payload[name] = value
        with pytest.raises(TrainingResumeMismatch) as refused:
            resume_state_from_payload(payload)
        assert (refused.value.field, refused.value.expected, refused.value.actual) == (
            f"resume {name}",
            found,
            kind,
        )


class TestSavedPosition:
    """A weight checkpoint carries the position a resume needs."""

    def test_the_checkpoint_carries_what_a_resume_needs(self, tmp_path: Path) -> None:
        """The resume block holds the schema, position, configuration, optimiser, generators and dataset."""
        saved = _saved_checkpoint(tmp_path, "sj_position", {**_CONFIG, "epochs": 1})

        block = saved["checkpoint"]["resume_state"]
        assert set(block) == {
            "architecture",
            "config",
            "dataset_fingerprint",
            "epochs_completed",
            "optimiser_state",
            "rng_state",
            "schema_version",
        }
        assert block["schema_version"] == TRAINING_RESUME_SCHEMA_VERSION
        assert set(block["rng_state"]) == {"numpy", "python", "torch"}
        assert block["dataset_fingerprint"].startswith("sha256:")

    def test_the_position_loads_under_the_weights_only_boundary(self, tmp_path: Path) -> None:
        """A checkpoint arrives from a user; unpickling one is not an option.

        The generator states are integers and a hex string, and the optimiser
        state is tensors, precisely so this loader keeps working.
        """
        saved = _saved_checkpoint(tmp_path, "sj_weights_only", {**_CONFIG, "epochs": 1})

        block = load_training_resume_block(saved["blob"])

        assert block["schema_version"] == TRAINING_RESUME_SCHEMA_VERSION

    def test_a_checkpoint_with_no_position_yields_an_empty_block(self) -> None:
        """A checkpoint saved without a position yields an empty resume block."""
        import torch

        buffer = io.BytesIO()
        torch.save(
            {
                "schema_version": "studio.training.torch-state-dict.v1",
                "model_state_dict": {"w": torch.zeros(1)},
            },
            buffer,
        )

        assert load_training_resume_block(buffer.getvalue()) == {}

    @pytest.mark.parametrize(
        ("saved", "reason"),
        [
            ("pickled-path", "could not be deserialized"),
            ("tensor-list", "is not a checkpoint object"),
            ("older-schema", "schema is unsupported"),
            ("resume-list", "invalid resume block"),
        ],
    )
    def test_a_payload_that_is_not_a_saved_position_is_refused(
        self, saved: str, reason: str
    ) -> None:
        """Refuse each payload the loader's boundary does not admit, with its own reason.

        A pickled path needs a global the ``weights_only`` unpickler does not allow;
        the others load but are not a checkpoint of this schema with a position.

        Parameters
        ----------
        saved : str
            Which object ``torch.save`` writes.
        reason : str
            The refusal the loader states.
        """
        import torch

        objects: dict[str, object] = {
            "pickled-path": Path("checkpoint"),
            "tensor-list": [torch.zeros(1)],
            "older-schema": {
                "schema_version": "studio.training.torch-state-dict.v0",
                "model_state_dict": {"w": torch.zeros(1)},
            },
            "resume-list": {
                "schema_version": "studio.training.torch-state-dict.v1",
                "model_state_dict": {"w": torch.zeros(1)},
                "resume_state": [1, 2],
            },
        }
        buffer = io.BytesIO()
        torch.save(objects[saved], buffer)

        with pytest.raises(ValueError, match=reason):
            load_training_resume_block(buffer.getvalue())


class TestSavedPositionSurface:
    """A rebuilt position re-resolves its configuration and publishes no tensors."""

    def test_a_saved_position_re_resolves_its_configuration(self, tmp_path: Path) -> None:
        """A rebuilt position resolves the saved configuration again."""
        saved = _saved_checkpoint(tmp_path, "sj_position_config", {**_CONFIG, "epochs": 1})
        resume = resume_state_from_payload(saved["checkpoint"]["resume_state"])

        assert resume.resolved_config().hidden_widths == (8,)

    def test_the_public_summary_omits_the_tensors(self, tmp_path: Path) -> None:
        """A status document carries what a reader can act on, not buffers."""
        saved = _saved_checkpoint(tmp_path, "sj_position_public", {**_CONFIG, "epochs": 1})
        resume = resume_state_from_payload(saved["checkpoint"]["resume_state"])

        summary = resume.to_public_dict()

        assert set(summary) == {
            "architecture",
            "dataset_fingerprint",
            "epochs_completed",
            "schema_version",
        }

    def test_a_schema_mismatch_is_caught_when_the_state_is_applied(self) -> None:
        """Not only when it is loaded: a state built in memory is checked too."""
        import torch

        state = TrainingResumeState(
            schema_version="studio.training-resume.v0",
            epochs_completed=1,
            architecture="64->8->10",
            config={},
            optimiser_state={},
            rng_state={},
            dataset_fingerprint="sha256:none",
        )
        optimiser = torch.optim.Adam([torch.zeros(1, requires_grad=True)], lr=1e-3)

        with pytest.raises(TrainingResumeMismatch, match="resume schema"):
            apply_resume_state(state, optimiser=optimiser, architecture="64->8->10", config={})


class TestPartialState:
    """Capturing without a position, or restoring part of a generator state, touches only what is given."""

    def test_capturing_without_a_position_writes_weights_alone(self, tmp_path: Path) -> None:
        """A conversion run writes loadable weights without a continuation."""
        from sc_neurocore.conversion.checkpoint_network import build_qcfs_classifier
        from sc_neurocore.conversion.loss_report import source_sha256

        config = {**_CONFIG, "model_kind": "qcfs_conversion", "timesteps": 4}
        saved = _saved_checkpoint(tmp_path, "sj_conversion", config)
        loaded = saved["checkpoint"]
        assert "resume_state" not in loaded
        assert saved["result"]["weight_checkpoint"]["architecture"] == "64->8->10"
        network = build_qcfs_classifier(64, (8,), 10, 4)
        network.load_state_dict(loaded["model_state_dict"], strict=True)
        report = tmp_path / "sj_conversion" / "training" / "conversion_report.json"
        assert source_sha256(network) == json.loads(report.read_bytes())["source_sha256"]

    def test_restoring_a_partial_generator_state_leaves_the_rest_alone(self) -> None:
        """A state naming only one generator moves only that one."""
        import random

        import numpy as np
        import torch

        from dataclasses import replace

        optimiser = torch.optim.Adam([torch.zeros(1, requires_grad=True)])

        def capture() -> TrainingResumeState:
            """Capture the three generators at the current optimiser position."""
            return capture_resume_state(
                epochs_completed=1,
                architecture="1->1",
                config=_CONFIG,
                optimiser=optimiser,
                dataset_fingerprint="single-parameter",
            )

        def restore(state: TrainingResumeState) -> None:
            """Pass the stored position through the same operation as a continuation."""
            assert (
                apply_resume_state(state, optimiser=optimiser, architecture="1->1", config=_CONFIG)
                == 1
            )

        original = capture()
        try:
            random.seed(5)
            np.random.seed(5)
            torch.manual_seed(5)
            saved = capture()
            expected_python = random.random()
            random.seed(99)
            np.random.seed(99)
            torch.manual_seed(99)
            expected_numpy = float(np.random.rand())
            expected_torch = float(torch.rand(1))
            np.random.seed(99)
            torch.manual_seed(99)

            restore(replace(saved, rng_state={"python": saved.rng_state["python"]}))
            restore(replace(saved, rng_state={}))
            assert random.random() == expected_python
            assert float(np.random.rand()) == expected_numpy
            assert float(torch.rand(1)) == expected_torch
        finally:
            restore(original)


class TestDatasetFingerprint:
    """A dataset fingerprint tells datasets apart and names one that cannot be read."""

    def test_a_different_dataset_fingerprints_differently(self) -> None:
        """Two datasets with different values fingerprint differently."""
        import torch
        from torch.utils.data import DataLoader, TensorDataset

        first = DataLoader(TensorDataset(torch.zeros(8, 3), torch.zeros(8, dtype=torch.long)))
        second = DataLoader(TensorDataset(torch.ones(8, 3), torch.zeros(8, dtype=torch.long)))

        assert dataset_fingerprint(first) != dataset_fingerprint(second)

    def test_the_same_dataset_fingerprints_identically(self) -> None:
        """Two copies of the same dataset fingerprint identically."""
        import torch
        from torch.utils.data import DataLoader, TensorDataset

        features = torch.arange(24, dtype=torch.float32).reshape(8, 3)
        labels = torch.zeros(8, dtype=torch.long)
        first = DataLoader(TensorDataset(features, labels))
        second = DataLoader(TensorDataset(features.clone(), labels.clone()))

        assert dataset_fingerprint(first) == dataset_fingerprint(second)

    def test_a_loader_without_a_dataset_says_so(self) -> None:
        """A loader without a dataset is fingerprinted as unavailable."""
        assert dataset_fingerprint(object()) == "sha256:unavailable"

    def test_an_empty_dataset_still_fingerprints(self) -> None:
        """An empty dataset still has a fingerprint."""
        import torch
        from torch.utils.data import DataLoader, TensorDataset

        empty = DataLoader(TensorDataset(torch.zeros(0, 3), torch.zeros(0, dtype=torch.long)))

        assert dataset_fingerprint(empty).startswith("sha256:")

    def test_a_non_tensor_sample_is_fingerprinted_by_its_value(self) -> None:
        """A dataset of plain values is fingerprinted by those values."""
        from torch.utils.data import DataLoader, Dataset

        class Words(Dataset[str]):
            """A dataset whose samples are plain text rather than tensors."""

            def __init__(self, words: list[str]) -> None:
                self._words = words

            def __len__(self) -> int:
                """Return the number of samples."""
                return len(self._words)

            def __getitem__(self, index: int) -> str:
                """Return one sample."""
                return self._words[index]

        first: DataLoader[str] = DataLoader(Words(["first", "second", "third"]), batch_size=1)
        second: DataLoader[str] = DataLoader(Words(["first", "second", "other"]), batch_size=1)
        again: DataLoader[str] = DataLoader(Words(["first", "second", "third"]), batch_size=1)

        assert dataset_fingerprint(first) != dataset_fingerprint(second)
        assert dataset_fingerprint(first) == dataset_fingerprint(again)
