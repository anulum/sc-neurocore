# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — What an exact continuation of a Studio training needs

"""An exact continuation needs the whole saved position and the same data, and checks both first."""

from __future__ import annotations

import copy
import os
import random
import struct
import threading
from collections.abc import Iterator
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sc_neurocore.studio.platform.jobs import StudioJobContext
from sc_neurocore.studio.platform.jobs_failures import job_failure, public_job_error
from sc_neurocore.studio.platform.jobs_worker_refusals import worker_refusal_code
from sc_neurocore.studio.platform.training_weights import TRAINING_WEIGHT_ARTIFACT_PATH
from sc_neurocore.studio.training import TrainingJob
from sc_neurocore.studio.training_refusals import (
    TRAINING_RESUME_INCOMPLETE,
    TRAINING_RESUME_OTHER_DATA,
    TRAINING_RESUME_OTHER_SETTINGS,
)
from sc_neurocore.studio.training_resume import (
    TRAINING_RESUME_SCHEMA_VERSION,
    TrainingResumeMismatch,
    TrainingResumeState,
    apply_resume_state,
    capture_resume_state,
    dataset_fingerprint,
    resume_state_from_payload,
)
from studio.frontend.e2e.event_training_state import same_state

torch = pytest.importorskip("torch")

NAN = float("nan")
CONFIG: dict[str, Any] = {"epochs": 1, "lr": 0.01}
TRAINING: dict[str, Any] = {
    "dataset": "mnist",
    "epochs": 1,
    "batch_size": 4,
    "hidden": [4],
    "timesteps": 2,
    "seed": 5,
}


def _optimiser() -> Any:
    """Return an Adam optimiser over two parameters after one step."""
    parameters = [torch.nn.Parameter(torch.ones(2, 3)), torch.nn.Parameter(torch.ones(3))]
    optimiser = torch.optim.Adam(parameters, lr=0.01)
    torch.autograd.backward(sum(parameter.square().sum() for parameter in parameters))
    optimiser.step()
    return optimiser


def _captured(optimiser: Any) -> TrainingResumeState:
    """Save the position of an optimiser after its first epoch."""
    return capture_resume_state(
        epochs_completed=1,
        architecture="3->2",
        config=CONFIG,
        optimiser=optimiser,
        dataset_fingerprint="sha256:data",
    )


def _apply(state: TrainingResumeState, optimiser: Any, **changes: Any) -> int:
    """Continue from a saved position with the run it belongs to, or with another."""
    run = {
        "architecture": "3->2",
        "config": CONFIG,
        "dataset_fingerprint": "sha256:data",
        "steps_per_epoch": 1,
    }
    return apply_resume_state(state, optimiser=optimiser, **{**run, **changes})


def _draws() -> tuple[float, float, float]:
    """Draw one number from each global generator."""
    return random.random(), float(np.random.rand()), float(torch.rand(1))


@pytest.fixture(autouse=True)
def generators_as_before() -> Iterator[None]:
    """Give the process its generators back after each case."""
    python, generator, sampler = (
        random.getstate(),
        np.random.get_bit_generator(),
        torch.get_rng_state(),
    )
    state = generator.state
    yield
    random.setstate(python)
    np.random.set_bit_generator(generator)
    generator.state = state
    torch.set_rng_state(sampler)


@pytest.fixture
def mnist(tmp_path: Path) -> Iterator[Path]:
    """Write a small data set in the MNIST file format where Studio looks for it."""
    import_module("torchvision")
    raw = tmp_path / ".cache" / "mnist" / "MNIST" / "raw"
    raw.mkdir(parents=True)
    for prefix, count in (("train", 16), ("t10k", 8)):
        pixels = bytes((place * 7) % 256 for place in range(count * 28 * 28))
        (raw / f"{prefix}-images-idx3-ubyte").write_bytes(
            struct.pack(">IIII", 2051, count, 28, 28) + pixels
        )
        (raw / f"{prefix}-labels-idx1-ubyte").write_bytes(
            struct.pack(">II", 2049, count) + bytes(place % 10 for place in range(count))
        )
    before = os.environ.get("HOME")
    os.environ["HOME"] = str(tmp_path)
    yield raw
    if before is None:
        del os.environ["HOME"]
    else:
        os.environ["HOME"] = before


def _trained(folder: Path, epochs: int, source: dict[str, Any] | None = None) -> dict[str, Any]:
    """Train in this process, from a saved checkpoint if there is one, and return the new one."""
    folder.mkdir()
    context = StudioJobContext(
        job_id=folder.name,
        work_dir=folder,
        cancel_event=threading.Event(),
        max_artifact_bytes=50_000_000,
    )
    begun: dict[str, Any] = {}
    if source is not None:
        begun = {
            "initial_state_dict": source["model_state_dict"],
            "resume_state": resume_state_from_payload(source["resume_state"]),
        }
    TrainingJob({**TRAINING, "epochs": epochs}, job_id=folder.name, **begun).run_blocking(context)
    checkpoint = torch.load(folder / TRAINING_WEIGHT_ARTIFACT_PATH, weights_only=True)
    assert isinstance(checkpoint, dict)
    return checkpoint


def _without(table: Any, *path: Any) -> Any:
    """Return a copy of nested tables without the entry at a path."""
    copied = copy.deepcopy(table)
    inner = copied
    for name in path[:-1]:
        inner = inner[name]
    del inner[path[-1]]
    return copied


def _with(table: Any, value: object, *path: Any) -> Any:
    """Return a copy of nested tables with another value at a path."""
    copied = copy.deepcopy(table)
    inner = copied
    for name in path[:-1]:
        inner = inner[name]
    inner[path[-1]] = value
    return copied


def test_a_continuation_on_the_same_files_reaches_the_same_weights(
    tmp_path: Path, mnist: Path
) -> None:
    """Two epochs, and one continued by the second, give the same tensors."""
    whole = _trained(tmp_path / "whole", 2)
    continued = _trained(tmp_path / "continued", 2, _trained(tmp_path / "first", 1))
    assert mnist.is_dir()
    assert same_state(continued, whole)


@pytest.mark.parametrize(
    ("name", "place"),
    [
        ("train-labels-idx1-ubyte", 8 + 8),
        ("train-labels-idx1-ubyte", 8),
        ("train-images-idx3-ubyte", 16 + 7 * 28 * 28 + 300),
        ("t10k-labels-idx1-ubyte", 8 + 3),
    ],
    ids=["label-inside", "first-label", "pixel-inside", "label-of-the-evaluation"],
)
def test_one_changed_byte_of_the_data_is_refused(
    tmp_path: Path, mnist: Path, name: str, place: int
) -> None:
    """No other data are taken for those of the stored run, wherever they differ."""
    first = _trained(tmp_path / "first", 1)
    changed = bytearray((mnist / name).read_bytes())
    changed[place] = (changed[place] + 1) % 10
    (mnist / name).write_bytes(changed)
    with pytest.raises(TrainingResumeMismatch) as refused:
        _trained(tmp_path / "continued", 2, first)
    assert refused.value.field == "data set"
    assert refused.value.expected == first["resume_state"]["dataset_fingerprint"]
    assert refused.value.actual.startswith("sha256:")
    assert public_job_error(job_failure(refused.value)) == TRAINING_RESUME_OTHER_DATA
    assert worker_refusal_code(refused.value) == "training_resume_other_data"


OPTIMISER = "optimiser_state"
GENERATORS = "rng_state"


@pytest.mark.parametrize(
    ("part", "value", "path", "named"),
    [
        (GENERATORS, None, ("torch",), "state of the torch generator is 'absent'"),
        (GENERATORS, None, ("numpy",), "state of the numpy generator is 'absent'"),
        (GENERATORS, None, ("python",), "state of the python generator is 'absent'"),
        (GENERATORS, "", ("torch",), "state of the torch generator is 'damaged'"),
        (GENERATORS, "00" * 5056, ("torch",), "state of the torch generator is 'damaged'"),
        (GENERATORS, 7, ("torch",), "state of the torch generator is 'damaged'"),
        (GENERATORS, None, ("numpy", "keys"), "state of the numpy generator is 'damaged'"),
        (GENERATORS, 1.5, ("numpy", "keys", 3), "state of the numpy generator is 'damaged'"),
        (GENERATORS, -1, ("numpy", "keys", 3), "state of the numpy generator is 'damaged'"),
        (GENERATORS, 2**32 + 5, ("numpy", "keys", 3), "state of the numpy generator is 'damaged'"),
        (GENERATORS, [1] * 625, ("numpy", "keys"), "state of the numpy generator is 'damaged'"),
        (GENERATORS, [0] * 624, ("numpy", "keys"), "state of the numpy generator is 'damaged'"),
        (GENERATORS, 625, ("numpy", "position"), "state of the numpy generator is 'damaged'"),
        (GENERATORS, -1, ("numpy", "position"), "state of the numpy generator is 'damaged'"),
        (GENERATORS, 2, ("numpy", "has_gauss"), "state of the numpy generator is 'damaged'"),
        (GENERATORS, NAN, ("numpy", "cached_gaussian"), "of the numpy generator is 'damaged'"),
        (GENERATORS, "PCG64", ("numpy", "kind"), "state of the numpy generator is 'damaged'"),
        (GENERATORS, 2, ("python", "version"), "state of the python generator is 'damaged'"),
        (GENERATORS, "0", ("python", "gauss_next"), "state of the python generator is 'damaged'"),
        (GENERATORS, NAN, ("python", "gauss_next"), "state of the python generator is 'damaged'"),
        (GENERATORS, 1, ("python", "gauss_next"), "state of the python generator is 'damaged'"),
        (GENERATORS, [1, 2], ("python", "keys"), "state of the python generator is 'damaged'"),
        (GENERATORS, [0] * 625, ("python", "keys"), "state of the python generator is 'damaged'"),
        (GENERATORS, 2**32 + 5, ("python", "keys", 3), "of the python generator is 'damaged'"),
        (GENERATORS, 625, ("python", "keys", 624), "state of the python generator is 'damaged'"),
        (OPTIMISER, None, ("param_groups",), "resume param_groups is 'absent'"),
        (OPTIMISER, [], ("param_groups",), "optimiser state is 'incomplete'"),
        (OPTIMISER, 5, ("param_groups",), "optimiser state is 'incomplete'"),
        (OPTIMISER, ({},), ("param_groups",), "optimiser state is 'incomplete'"),
        (OPTIMISER, None, ("param_groups", 0, "params"), "needs 'the same params'"),
        (OPTIMISER, None, ("param_groups", 0, "lr"), "needs 'the same lr'"),
        (OPTIMISER, None, ("param_groups", 0, "betas"), "needs 'the same betas'"),
        (OPTIMISER, None, ("param_groups", 0, "eps"), "needs 'the same eps'"),
        (OPTIMISER, None, ("param_groups", 0, "weight_decay"), "needs 'the same weight_decay'"),
        (OPTIMISER, 5, ("param_groups", 0), "needs 'the same params, lr, betas, eps, "),
        (OPTIMISER, 0.5, ("param_groups", 0, "lr"), "needs 'the same lr'"),
        (OPTIMISER, torch.ones(2), ("param_groups", 0, "lr"), "needs 'the same lr'"),
        (OPTIMISER, (torch.ones(2), 0.999), ("param_groups", 0, "betas"), "the same betas"),
        (OPTIMISER, None, ("state",), "resume state is 'absent'"),
        (OPTIMISER, {}, ("state",), "step of parameter 0 in the optimiser state is 'absent'"),
        (OPTIMISER, None, ("state", 1), "step of parameter 1 in the optimiser state is 'absent'"),
        (OPTIMISER, None, ("state", 0, "exp_avg"), "exp_avg of parameter 0"),
        (OPTIMISER, torch.ones(3), ("state", 0, "exp_avg_sq"), "exp_avg_sq of parameter 0"),
        (OPTIMISER, 1, ("state", 0, "step"), "step of parameter 0"),
        (OPTIMISER, torch.tensor(0.0), ("state", 0, "step"), "optimiser state is '0' but"),
        (OPTIMISER, torch.tensor(-1.0), ("state", 1, "step"), "optimiser state is '-1' but"),
        (OPTIMISER, torch.tensor(2.0), ("state", 1, "step"), "optimiser state is '2' but"),
        (OPTIMISER, torch.tensor(NAN), ("state", 1, "step"), "optimiser state is 'not finite'"),
        (OPTIMISER, torch.tensor(1), ("state", 0, "step"), "state is 'torch.int64 ()' but"),
        (OPTIMISER, torch.full((3,), NAN), ("state", 1, "exp_avg"), "state is 'not finite' but"),
        (OPTIMISER, NAN, ("state", 1, "exp_avg", 1), "state is 'not finite' but"),
        (OPTIMISER, float("inf"), ("state", 1, "exp_avg_sq", 1), "state is 'not finite' but"),
        (OPTIMISER, torch.full((3,), -1.0), ("state", 1, "exp_avg_sq"), "state is 'negative'"),
        (OPTIMISER, -1e-9, ("state", 1, "exp_avg_sq", 1), "state is 'negative'"),
        (
            OPTIMISER,
            torch.full((3,), 1e300, dtype=torch.float64),
            ("state", 1, "exp_avg"),
            "state is 'torch.float64, not torch.float32' but",
        ),
        (
            OPTIMISER,
            torch.sparse_coo_tensor([[0]], [1.0], (3,), check_invariants=True),
            ("state", 1, "exp_avg_sq"),
            "state is 'no plain tensor' but",
        ),
        (OPTIMISER, {}, ("state", 2), "is 'one with moments of 2'"),
    ],
)
def test_a_position_without_a_part_is_refused_before_anything_changes(
    part: str, value: object, path: tuple[Any, ...], named: str
) -> None:
    """The missing part is named, and the optimiser and the generators stay as they were.

    Parameters
    ----------
    part : str
        The table of the saved position that is damaged.
    value : object
        What it holds instead, or ``None`` where the entry is taken out.
    path : tuple[Any, ...]
        The entry.
    named : str
        What the refusal says.
    """
    saved = _captured(_optimiser())
    table = getattr(saved, part)
    damaged = _without(table, *path) if value is None else _with(table, value, *path)
    fresh = _optimiser()
    # A step more than the saved one: moments loaded before the refusal would be seen.
    fresh.step()
    before = copy.deepcopy(fresh.state_dict())
    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    expected = _draws()
    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    with pytest.raises(TrainingResumeMismatch) as refused:
        _apply(replace(saved, **{part: damaged}), fresh)
    assert named in str(refused.value)
    assert _draws() == expected
    assert same_state(fresh.state_dict(), before)
    assert public_job_error(job_failure(refused.value)) == TRAINING_RESUME_INCOMPLETE
    assert worker_refusal_code(refused.value) == "training_resume_incomplete"


@pytest.mark.parametrize("payload", [[1], "position", 5, None, {}])
def test_a_position_that_is_no_table_is_refused(payload: Any) -> None:
    """A checkpoint may hold any value where its position belongs.

    Parameters
    ----------
    payload : Any
        What stands in place of the position.
    """
    with pytest.raises(TrainingResumeMismatch, match="absent"):
        resume_state_from_payload(payload)


@pytest.mark.parametrize("generator", ["numpy", "python"])
def test_the_largest_word_of_a_generator_is_a_word(generator: str) -> None:
    """Every 32-bit number may stand in the state of a generator.

    Parameters
    ----------
    generator : str
        The generator whose state holds it.
    """
    optimiser = _optimiser()
    saved = _captured(optimiser)
    state = _with(saved.rng_state, 2**32 - 1, generator, "keys", 3)
    assert _apply(replace(saved, rng_state=state), optimiser) == 1


def test_a_whole_position_is_restored_and_a_setting_of_a_newer_torch_does_not_matter() -> None:
    """The draws after the capture come again, and the moments are those that were saved."""
    source = _optimiser()
    saved = _captured(source)
    expected = _draws()
    older = _without(saved.optimiser_state, "param_groups", 0, "maximize")
    target = torch.optim.Adam(
        [torch.nn.Parameter(torch.ones(2, 3)), torch.nn.Parameter(torch.ones(3))], lr=0.01
    )
    assert _apply(replace(saved, optimiser_state=older), target) == 1
    assert _draws() == expected
    assert same_state(target.state_dict()["state"], source.state_dict()["state"])


@pytest.mark.parametrize("epochs", [0, -1])
def test_there_is_no_position_before_the_end_of_the_first_epoch(epochs: int) -> None:
    """A run that has done nothing yet begins; it does not continue."""
    fresh = torch.optim.Adam([torch.nn.Parameter(torch.ones(3))], lr=0.01)
    with pytest.raises(TrainingResumeMismatch, match=f"epochs_completed is '{epochs}'"):
        _apply(replace(_captured(fresh), epochs_completed=epochs), fresh)


def test_the_steps_are_those_of_the_saved_epochs() -> None:
    """Three epochs of two batches are six steps, not the one that this position counts."""
    optimiser = _optimiser()
    saved = replace(_captured(optimiser), epochs_completed=3)
    with pytest.raises(TrainingResumeMismatch, match="step of parameter 0") as refused:
        _apply(saved, optimiser, steps_per_epoch=2)
    assert (refused.value.expected, refused.value.actual) == ("1", "6")


@pytest.mark.parametrize(("counted", "whole"), [(2.0**24, True), (2.0**24 - 1, False)])
def test_a_counter_that_can_go_no_further_is_the_right_one(counted: float, whole: bool) -> None:
    """Adding 1 to 2**24 changes no single-precision number, so a longer run stays there."""
    assert torch.tensor(2.0**24) + 1 == torch.tensor(2.0**24)
    optimiser = _optimiser()
    saved = _captured(optimiser)
    for number in (0, 1):
        table = _with(saved.optimiser_state, torch.tensor(counted), "state", number, "step")
        saved = replace(saved, optimiser_state=table)
    if whole:
        assert _apply(saved, optimiser, steps_per_epoch=2**25) == 1
    else:
        with pytest.raises(TrainingResumeMismatch, match="step of parameter 0"):
            _apply(saved, optimiser, steps_per_epoch=2**25)


def test_a_position_of_another_kind_of_device_is_refused() -> None:
    """The same operations round differently there, so the run would not be the same one."""
    optimiser = _optimiser()
    saved = _captured(optimiser)
    assert saved.device == "cpu"
    with pytest.raises(TrainingResumeMismatch, match="saved device is 'cuda'") as refused:
        _apply(replace(saved, device="cuda"), optimiser)
    assert public_job_error(job_failure(refused.value)) == TRAINING_RESUME_OTHER_SETTINGS


def test_a_position_without_the_weights_it_belongs_to_starts_no_run() -> None:
    """The moments of one network would otherwise move the fresh weights of another."""
    with pytest.raises(ValueError, match="needs the weights saved with its position"):
        TrainingJob(TRAINING, resume_state=_captured(_optimiser()))


@pytest.mark.parametrize(
    ("changes", "sentence"),
    [
        ({"architecture": "3->4"}, TRAINING_RESUME_OTHER_SETTINGS),
        ({"config": {"epochs": 1, "lr": 0.5}}, TRAINING_RESUME_OTHER_SETTINGS),
        ({"dataset_fingerprint": "sha256:other"}, TRAINING_RESUME_OTHER_DATA),
    ],
)
def test_the_reader_of_a_job_is_told_what_differs(changes: dict[str, Any], sentence: str) -> None:
    """The sentence quotes nothing of the checkpoint; the exception itself does."""
    optimiser = _optimiser()
    with pytest.raises(TrainingResumeMismatch) as refused:
        _apply(_captured(optimiser), optimiser, **changes)
    assert public_job_error(job_failure(refused.value)) == sentence
    assert refused.value.expected in str(refused.value)


def test_data_that_nobody_can_name_are_not_the_same_data() -> None:
    """Two loaders that do not say what they serve may serve anything.

    Such a position lacks a part. A run whose own data have no name is told that they are others.
    """
    unknown = dataset_fingerprint(object())
    optimiser = _optimiser()
    named = _captured(optimiser)
    for state, sentence in (
        (replace(named, dataset_fingerprint=unknown), TRAINING_RESUME_INCOMPLETE),
        (named, TRAINING_RESUME_OTHER_DATA),
    ):
        with pytest.raises(TrainingResumeMismatch, match="data set") as refused:
            _apply(state, optimiser, dataset_fingerprint=unknown)
        assert public_job_error(job_failure(refused.value)) == sentence


@pytest.mark.parametrize(
    "name", ["architecture", "config", "dataset_fingerprint", "device", OPTIMISER]
)
def test_a_field_that_was_not_saved_is_named(name: str) -> None:
    """An absent field is refused like a damaged one."""
    payload: dict[str, object] = {
        "schema_version": TRAINING_RESUME_SCHEMA_VERSION,
        "epochs_completed": 1,
        "architecture": "3->2",
        "config": CONFIG,
        "optimiser_state": {},
        "rng_state": {},
        "dataset_fingerprint": "sha256:data",
        "device": "cpu",
    }
    del payload[name]
    with pytest.raises(TrainingResumeMismatch, match=f"resume {name} is 'absent'"):
        resume_state_from_payload(payload)


def test_another_global_generator_of_the_process_is_left_alone(tmp_path: Path, mnist: Path) -> None:
    """A run trains the same way under it, saves its position, and hands it back as it was."""
    assert mnist.is_dir()
    usual = _trained(tmp_path / "usual", 1)
    np.random.set_bit_generator(np.random.PCG64(3))
    untouched = np.random.PCG64(3).state
    first = _trained(tmp_path / "first", 1)
    assert same_state(first, usual)
    assert np.random.get_bit_generator().state == untouched
    assert same_state(_trained(tmp_path / "more", 2, first), _trained(tmp_path / "whole", 2))
    assert np.random.get_bit_generator().state == untouched


def test_a_direct_caller_with_another_global_generator_is_told_so() -> None:
    """Neither saving nor continuing pretends to hold a state that it cannot hold."""
    optimiser = _optimiser()
    saved = _captured(optimiser)
    np.random.set_bit_generator(np.random.PCG64(3))
    with (
        pytest.warns(RuntimeWarning, match="MT19937"),
        pytest.raises(TypeError, match="needs MT19937 as NumPy's global generator, not PCG64"),
    ):
        _captured(optimiser)
    with pytest.raises(TrainingResumeMismatch, match="NumPy generator is 'MT19937'") as refused:
        _apply(saved, optimiser)
    assert refused.value.actual == "PCG64"


@pytest.mark.parametrize("model_kind", ["spiking", "qcfs_conversion"])
def test_a_run_names_the_data_that_it_is_judged_on(
    tmp_path: Path, mnist: Path, model_kind: str
) -> None:
    """Another label of the evaluation makes other data for both kinds of a run.

    Parameters
    ----------
    tmp_path : Path
        Directory of the two runs.
    mnist : Path
        The files that they read.
    model_kind : str
        What is trained.
    """
    labels = mnist / "t10k-labels-idx1-ubyte"
    named = []
    for number in range(2):
        folder = tmp_path / str(number)
        folder.mkdir()
        job = TrainingJob({**TRAINING, "model_kind": model_kind}, job_id=f"run-{number}")
        job.run_blocking(
            StudioJobContext(
                job_id=job.id,
                work_dir=folder,
                cancel_event=threading.Event(),
                max_artifact_bytes=50_000_000,
            )
        )
        begun = job.metrics.get_nowait()
        assert begun["event"] == "config"
        named.append(begun["data"]["dataset_fingerprint"])
        content = bytearray(labels.read_bytes())
        content[-1] = (content[-1] + 1) % 10
        labels.write_bytes(content)
    assert named[0] != named[1]
    assert all(name.startswith("sha256:") for name in named)
    assert "sha256:unavailable" not in named


class Rows:
    """A data set that hands out its samples one by one."""

    def __init__(self, rows: list[Any]) -> None:
        self._rows = rows

    def __len__(self) -> int:
        """Return the number of samples."""
        return len(self._rows)

    def __getitem__(self, place: int) -> Any:
        """Return one sample."""
        return self._rows[place]


def test_every_sample_of_every_loader_counts() -> None:
    """A change in the middle, and the order of the two loaders, make other data."""
    rows = [(torch.tensor([float(place)]), place) for place in range(5)]
    changed = [*rows[:2], (torch.tensor([9.0]), 2), *rows[3:]]
    first, second, again = (
        torch.utils.data.DataLoader(Rows(part), batch_size=2) for part in (rows, changed, rows)
    )
    assert dataset_fingerprint(first) == dataset_fingerprint(again) != dataset_fingerprint(second)
    assert dataset_fingerprint(first, second) != dataset_fingerprint(second, first)
    assert dataset_fingerprint(first, object()) == "sha256:unavailable"


def test_the_size_of_a_batch_counts() -> None:
    """The same samples in other batches give other steps."""
    rows = Rows([(torch.tensor([float(place)]), place) for place in range(6)])
    two, three = (
        dataset_fingerprint(torch.utils.data.DataLoader(rows, batch_size=size)) for size in (2, 3)
    )
    assert two != three


class HalfStored(Rows):
    """A data set whose inputs are a tensor and whose labels are a list."""

    data = torch.ones(3)
    targets = [1]


def test_a_data_set_with_one_stored_tensor_is_read_sample_by_sample() -> None:
    """Its tensor alone does not say what it serves."""
    one, other = (
        dataset_fingerprint(torch.utils.data.DataLoader(HalfStored([(torch.tensor([value]), 0)])))
        for value in (0.0, 1.0)
    )
    assert one != other


def test_the_type_of_an_array_counts() -> None:
    """The same bytes as numbers of another type are other values."""
    content = np.array([1, 2], dtype=np.int64)
    prints = {
        dataset_fingerprint(torch.utils.data.DataLoader(Rows([content.view(kind)])))
        for kind in ("int32", "uint32", "float32")
    }
    assert len(prints) == 3


@pytest.mark.parametrize(
    "wrap",
    [
        lambda values: (values, 1),
        lambda values: [torch.from_numpy(values), 1],
        lambda values: {"values": torch.from_numpy(values), "label": np.int64(1)},
        lambda values: ([b"kept", {"inner": (values, None)}],),
    ],
    ids=["array", "list", "table", "nested"],
)
def test_a_long_array_counts_whole_wherever_a_sample_holds_it(wrap: Any) -> None:
    """One value in the middle of two thousand makes other data; printed text would hide it."""
    usual, changed = np.zeros(2000), np.zeros(2000)
    changed[1000] = 1.0
    one, same, other = (
        dataset_fingerprint(torch.utils.data.DataLoader(Rows([wrap(values)])))
        for values in (usual, usual.copy(), changed)
    )
    assert one == same != other
    assert one != "sha256:unavailable"


def test_the_kind_and_the_borders_of_values_count() -> None:
    """Values that look alike in a row, but are of another type or grouped otherwise, differ."""
    samples: list[Any] = [
        [1, 2],
        [1.0, 2.0],
        [True, 2],
        ["1", "2"],
        [[1], 2],
        [[1, 2]],
        ["12"],
        np.array([1, 2], dtype=np.int32),
        np.array([1, 2], dtype=np.int64),
        np.array([[1, 2]], dtype=np.int64),
    ]
    prints = {
        dataset_fingerprint(torch.utils.data.DataLoader(Rows([sample]))) for sample in samples
    }
    assert len(prints) == len(samples)
    assert "sha256:unavailable" not in prints


def test_the_borders_between_samples_count() -> None:
    """The same three numbers, divided otherwise, are other samples."""
    first, second = (
        dataset_fingerprint(torch.utils.data.DataLoader(Rows(rows)))
        for rows in ([(1, 2), (3,)], [(1,), (2, 3)])
    )
    assert first != second


@pytest.mark.parametrize(
    "sample",
    [
        object(),
        np.array([object()]),
        [1, {2}],
        torch.ones(3, dtype=torch.bfloat16),
        torch.ones(2, dtype=torch.complex64).conj(),
    ],
    ids=["object", "array-of-objects", "set", "type-without-an-array", "unresolved-conjugate"],
)
def test_a_sample_of_an_unknown_kind_makes_the_data_unnamed(sample: Any) -> None:
    """Such data can be trained on, but no later run can show that it has the same."""
    loader = torch.utils.data.DataLoader(Rows([(torch.ones(1), 0), sample]))
    assert dataset_fingerprint(loader) == "sha256:unavailable"


def test_the_transform_of_stored_tensors_counts(mnist: Path) -> None:
    """The same files with another normalisation are other inputs."""
    from torchvision import datasets, transforms

    root = str(mnist.parents[1])
    plain = transforms.ToTensor()
    shifted = transforms.Compose([plain, transforms.Normalize((0.5,), (0.5,))])
    one, same, other = (
        torch.utils.data.DataLoader(datasets.MNIST(root, transform=transform))
        for transform in (plain, transforms.ToTensor(), shifted)
    )
    assert dataset_fingerprint(one) == dataset_fingerprint(same) != dataset_fingerprint(other)


class Shifted:
    """A transform of labels that says by how much it moves them."""

    def __init__(self, distance: int) -> None:
        self._distance = distance

    def __call__(self, label: int) -> int:
        """Return the moved label."""
        return (label + self._distance) % 10

    def __repr__(self) -> str:
        """Name the transform with its distance."""
        return f"Shifted({self._distance})"


def test_the_transform_of_stored_labels_counts(mnist: Path) -> None:
    """The same files with other labels are other data.

    Parameters
    ----------
    mnist : Path
        The files.
    """
    from torchvision import datasets

    root = str(mnist.parents[1])
    one, same, other = (
        dataset_fingerprint(
            torch.utils.data.DataLoader(datasets.MNIST(root, target_transform=Shifted(distance)))
        )
        for distance in (1, 1, 2)
    )
    assert one == same != other
