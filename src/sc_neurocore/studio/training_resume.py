# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio training resume state

"""Continuing a run is not the same as starting one from its weights.

Restoring weights alone gives a **warm start**: a new run that happens to begin
from a trained network, with a fresh optimiser, a fresh generator and epoch
zero. Adam's first and second moment estimates are gone, so the first steps
after a warm start move differently from the steps that would have followed;
the shuffle order restarts; and the run reports epoch 1 of N when it is
actually further along than that.

An **exact resume** carries what a warm start drops: the optimiser's state, the
Python, NumPy and Torch generator states as they stood at the epoch boundary,
and how many epochs are already done. Resuming a run and never interrupting it
produce the same weights and the same metrics, which is the property this
module exists to make true and testable.

The two are named separately on purpose. A resume into a different
configuration, a different network or other data is refused rather than
approximated: the state being restored belongs to a run that no longer exists.
A position that lacks a part is refused too, and everything is checked before
the optimiser or a generator is changed. A run that is to begin from the weights
alone is a warm start.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import math
from operator import index
from typing import Any

from sc_neurocore.studio.platform.jobs_worker_refusals import WorkerRunRefused
from sc_neurocore.studio.training_contract import (
    ResolvedTrainingConfig,
    resolve_training_config,
)
from sc_neurocore.studio.training_refusals import (
    TRAINING_RESUME_INCOMPLETE,
    TRAINING_RESUME_OTHER_DATA,
    TRAINING_RESUME_OTHER_SETTINGS,
)

#: Resume contract version. The state a resume needs is part of it, so adding
#: a required field is a new version rather than an optional extra. Version 1
#: identified the data by their first and last sample only and named no device.
TRAINING_RESUME_SCHEMA_VERSION = "studio.training-resume.v2"

#: The fingerprint of a loader that does not say what it serves.
_UNKNOWN_DATA = "sha256:unavailable"

#: What every Adam group holds. Torch fills in only the settings that came later.
_GROUP_SETTINGS = ("params", "lr", "betas", "eps", "weight_decay")

#: Words in the table of an MT19937 generator; Python and NumPy share the algorithm.
_TWISTER_WORDS = 624


class TrainingResumeMismatch(WorkerRunRefused):
    """Raised when saved run state cannot be continued exactly by the run being started.

    Parameters
    ----------
    field : str
        What differs or is missing: the configuration, the architecture, the
        data, the schema or a part of the position.
    expected : str
        What the saved state holds.
    actual : str
        What the run being started needs.
    sentence : str, default=TRAINING_RESUME_INCOMPLETE
        What the reader of a job is told. The text of the exception also quotes
        values of the checkpoint, and stays with the job.
    """

    def __init__(
        self,
        field: str,
        expected: str,
        actual: str,
        *,
        sentence: str = TRAINING_RESUME_INCOMPLETE,
    ) -> None:
        super().__init__(
            sentence,
            diagnostic=f"cannot resume: the saved {field} is {expected!r} but this run needs "
            f"{actual!r}. Start a warm run from these weights instead, which does not claim "
            "to continue.",
        )
        self.field = field
        self.expected = expected
        self.actual = actual

    def to_public_detail(self) -> dict[str, object]:
        """Return the path-free public error detail."""
        return {
            "actual": self.actual,
            "error": "training_resume_mismatch",
            "expected": self.expected,
            "field": self.field,
            "schema_version": TRAINING_RESUME_SCHEMA_VERSION,
        }


@dataclass(frozen=True, slots=True)
class TrainingResumeState:
    """Everything a run needs to continue where another one stopped.

    Attributes
    ----------
    schema_version : str
        Resume contract version.
    epochs_completed : int
        How many epochs finished before this state was taken. A resume starts
        at this index, so it neither repeats nor skips one.
    architecture : str
        Layer sizes of the network the state belongs to.
    config : Mapping[str, object]
        The resolved configuration of the run being continued.
    optimiser_state : Mapping[str, object]
        The optimiser's ``state_dict``. Dropping it is what makes a warm start
        a different run: Adam's moment estimates are part of where the run is.
    rng_state : Mapping[str, object]
        Python, NumPy and Torch generator states at the epoch boundary, so the
        shuffle order and any stochastic layer continue rather than restart.
    dataset_fingerprint : str
        Digest of the data the run was trained and judged on; a resume onto
        different data is a different experiment.
    device : str
        Kind of device that trained the run, such as ``cpu`` or ``cuda``. The
        same operations round differently on another kind.
    """

    schema_version: str
    epochs_completed: int
    architecture: str
    config: Mapping[str, object]
    optimiser_state: Mapping[str, object]
    rng_state: Mapping[str, object]
    dataset_fingerprint: str
    device: str

    def resolved_config(self) -> ResolvedTrainingConfig:
        """Return the configuration this state belongs to, re-resolved."""
        return resolve_training_config(dict(self.config))

    def to_public_dict(self) -> dict[str, object]:
        """Return the JSON-safe summary a status payload may carry.

        The optimiser and generator states are tensors and byte buffers; they
        travel in the weight checkpoint, not in a status document, so only
        what a reader can act on appears here.
        """
        return {
            "architecture": self.architecture,
            "dataset_fingerprint": self.dataset_fingerprint,
            "epochs_completed": self.epochs_completed,
            "schema_version": self.schema_version,
        }


def capture_resume_state(
    *,
    epochs_completed: int,
    architecture: str,
    config: Mapping[str, object],
    optimiser: Any,
    dataset_fingerprint: str,
) -> TrainingResumeState:
    """Take the state a later run needs in order to continue this one.

    Parameters
    ----------
    epochs_completed : int
        Epochs finished at the moment of capture.
    architecture : str
        Layer sizes of the network being trained.
    config : Mapping[str, object]
        The resolved configuration of the run.
    optimiser : Any
        The live Torch optimiser. Its next step must leave the saved moments intact.
    dataset_fingerprint : str
        Digest of the data the run is trained and judged on.

    Returns
    -------
    TrainingResumeState
        Captured at an epoch boundary, which is the only point where the
        generator states describe a clean position in the run.

    Raises
    ------
    TypeError
        NumPy's global generator is no MT19937, so a saved position cannot hold
        its state. A Studio run draws from an MT19937 generator of its own.
    """
    return TrainingResumeState(
        schema_version=TRAINING_RESUME_SCHEMA_VERSION,
        epochs_completed=epochs_completed,
        architecture=architecture,
        config=dict(config),
        # Adam updates the tensors returned by state_dict in place.
        optimiser_state=deepcopy(optimiser.state_dict()),
        rng_state=_generator_states(),
        dataset_fingerprint=dataset_fingerprint,
        device=_device_kind(optimiser),
    )


def apply_resume_state(
    state: TrainingResumeState,
    *,
    optimiser: Any,
    architecture: str,
    config: Mapping[str, object],
    dataset_fingerprint: str,
    steps_per_epoch: int,
) -> int:
    """Restore a saved position and return the epoch to start from.

    Everything is checked first. A refused position leaves the optimiser and the
    generators as they were.

    Parameters
    ----------
    state : TrainingResumeState
        The saved position.
    optimiser : Any
        The Torch Adam optimiser to load. Each continuation owns its moment tensors.
    architecture : str
        Layer sizes of the network this run built.
    config : Mapping[str, object]
        The resolved configuration of this run.
    dataset_fingerprint : str
        Digest of the data of this run.
    steps_per_epoch : int
        Batches that the training loader of this run serves in an epoch.

    Returns
    -------
    int
        The epoch index to begin at.

    Raises
    ------
    TrainingResumeMismatch
        The saved state belongs to a different schema, network, configuration,
        kind of device or data set, or a part of the position is missing or
        damaged. Resuming all the same would report a continuation of a run that
        never existed.
    """
    if state.schema_version != TRAINING_RESUME_SCHEMA_VERSION:
        raise TrainingResumeMismatch(
            "resume schema", state.schema_version, TRAINING_RESUME_SCHEMA_VERSION
        )
    _require_epoch_count(state.epochs_completed)
    if state.architecture != architecture:
        raise TrainingResumeMismatch(
            "architecture",
            state.architecture,
            architecture,
            sentence=TRAINING_RESUME_OTHER_SETTINGS,
        )
    saved = _comparable_config(state.config)
    current = _comparable_config(config)
    if saved != current:
        raise TrainingResumeMismatch(
            "configuration",
            _describe(saved),
            _describe(current),
            sentence=TRAINING_RESUME_OTHER_SETTINGS,
        )
    device = _device_kind(optimiser)
    if state.device != device:
        raise TrainingResumeMismatch(
            "device", state.device, device, sentence=TRAINING_RESUME_OTHER_SETTINGS
        )
    if state.dataset_fingerprint == _UNKNOWN_DATA:
        raise TrainingResumeMismatch("data set", _UNKNOWN_DATA, "named")
    if state.dataset_fingerprint != dataset_fingerprint:
        raise TrainingResumeMismatch(
            "data set",
            state.dataset_fingerprint,
            dataset_fingerprint,
            sentence=TRAINING_RESUME_OTHER_DATA,
        )
    _require_group_settings(state, optimiser)
    _require_moments(state, optimiser, steps_per_epoch)
    continue_there = _saved_generators(state.rng_state)
    # A same-device load can retain references to the saved tensors.
    optimiser.load_state_dict(deepcopy(dict(state.optimiser_state)))
    continue_there()
    return state.epochs_completed


def _saved_field(payload: Mapping[str, object], name: str) -> object:
    """Return a saved field, refusing a position without it."""
    if name not in payload:
        raise TrainingResumeMismatch(f"resume {name}", "absent", "present")
    return payload[name]


def _require_epoch_count(count: int) -> None:
    """Refuse a position before the end of the first epoch; no run saves one."""
    if count < 1:
        raise TrainingResumeMismatch("resume epochs_completed", str(count), "1 or more")


def _saved_count(payload: Mapping[str, object], name: str) -> int:
    """Return a saved number of epochs, refusing one below 1 and any other type.

    A position this build wrote holds an integer here; anything else is a damaged
    or foreign checkpoint, which is refused rather than converted.
    """
    value = _saved_field(payload, name)
    if isinstance(value, bool) or not isinstance(value, int):
        raise TrainingResumeMismatch(f"resume {name}", type(value).__name__, "int")
    _require_epoch_count(value)
    return value


def _saved_table(payload: Mapping[str, object], name: str) -> dict[str, object]:
    """Return a copy of a saved table field, refusing a value that is not a table."""
    value = _saved_field(payload, name)
    if not isinstance(value, Mapping):
        raise TrainingResumeMismatch(f"resume {name}", type(value).__name__, "table")
    return dict(value)


def resume_state_from_payload(payload: Mapping[str, object]) -> TrainingResumeState:
    """Rebuild a saved position from a weight checkpoint payload.

    Parameters
    ----------
    payload : Mapping[str, object]
        A loaded weight checkpoint's ``resume_state`` block.

    Returns
    -------
    TrainingResumeState
        The position the run was in when the checkpoint was written.

    Raises
    ------
    TrainingResumeMismatch
        The block or one of its fields is absent, or it was written by a
        different resume schema. A checkpoint from a build that recorded no
        position supports a warm start and nothing more, and saying so is the
        point.
    """
    if not isinstance(payload, Mapping) or not payload:
        raise TrainingResumeMismatch("resume state", "absent", TRAINING_RESUME_SCHEMA_VERSION)
    version = payload.get("schema_version")
    if version != TRAINING_RESUME_SCHEMA_VERSION:
        raise TrainingResumeMismatch("resume schema", str(version), TRAINING_RESUME_SCHEMA_VERSION)
    return TrainingResumeState(
        schema_version=str(version),
        epochs_completed=_saved_count(payload, "epochs_completed"),
        architecture=str(_saved_field(payload, "architecture")),
        config=_saved_table(payload, "config"),
        optimiser_state=_saved_table(payload, "optimiser_state"),
        rng_state=_saved_table(payload, "rng_state"),
        dataset_fingerprint=str(_saved_field(payload, "dataset_fingerprint")),
        device=str(_saved_field(payload, "device")),
    )


def dataset_fingerprint(*loaders: Any) -> str:
    """Return a digest of all data that the loaders of a run serve.

    Parameters
    ----------
    *loaders : Any
        The training loader, and the loader of the data the run is judged on.

    Returns
    -------
    str
        ``sha256`` over the length, the batch size and every sample of each data
        set, or ``sha256:unavailable`` for a loader that names no data set or
        serves something other than tensors, arrays, numbers, text and tables or
        sequences of these.

    Notes
    -----
    A data set that holds its samples as tensors, such as ``TensorDataset`` or
    the MNIST of torchvision, is read as those tensors and the description of its
    transforms. This takes a fraction of a second for MNIST. Any other data set
    is read sample by sample, once.
    """
    digest = hashlib.sha256()
    for loader in loaders:
        dataset = getattr(loader, "dataset", None)
        if dataset is None:
            return _UNKNOWN_DATA
        batch_size = getattr(loader, "batch_size", None)
        digest.update(f"length={len(dataset)},batch_size={batch_size};".encode())
        for element in _stored_elements(dataset):
            try:
                payload = _element_bytes(element)
            except (RuntimeError, TypeError):
                return _UNKNOWN_DATA
            digest.update(f"{len(payload)}:".encode())
            digest.update(payload)
    return f"sha256:{digest.hexdigest()}"


def _stored_elements(dataset: Any) -> Iterator[Any]:
    """Yield everything that decides which samples a data set serves."""
    from torch import Tensor

    tensors = getattr(dataset, "tensors", None)
    if tensors is not None:
        yield from tensors
        return
    stored = (getattr(dataset, "data", None), getattr(dataset, "targets", None))
    if all(isinstance(part, Tensor) for part in stored):
        yield from stored
        yield repr(getattr(dataset, "transform", None))
        yield repr(getattr(dataset, "target_transform", None))
        return
    for number in range(len(dataset)):
        yield dataset[number]


def _element_bytes(element: Any) -> bytes:
    """Return the kind and the whole content of an element, refusing one of an unknown kind."""
    import numpy as np
    from torch import Tensor

    if isinstance(element, Tensor):
        element = element.detach().cpu().numpy()
    if isinstance(element, np.ndarray | np.generic) and not element.dtype.hasobject:
        return f"{element.dtype}{element.shape}".encode() + element.tobytes()
    if isinstance(element, bool | int | float | complex | str | bytes | None):
        return f"{type(element).__name__}:{element!r}".encode()
    if isinstance(element, Mapping):
        parts = [part for item in element.items() for part in item]
    elif isinstance(element, list | tuple):
        parts = list(element)
    else:
        raise TypeError(f"a sample of the type {type(element).__name__} has no known content")
    payloads = [_element_bytes(part) for part in parts]
    kind = f"{type(element).__name__}{[len(payload) for payload in payloads]}"
    return b"".join([kind.encode(), *payloads])


def _device_kind(optimiser: Any) -> str:
    """Return the kind of device that holds the parameters of an optimiser."""
    return str(optimiser.param_groups[0]["params"][0].device.type)


def _generator_states() -> dict[str, object]:
    """Capture the three generator states as plain data.

    Deliberately not the objects the libraries hand out: those are opaque
    tuples and arrays that only unpickle, and the weight artefact they travel
    in is loaded with ``weights_only=True`` because it arrives from a user.
    Keeping the state as integers and a hex string preserves that guarantee and
    makes a saved position readable.
    """
    import random

    import numpy as np
    import torch

    python_version, python_keys, python_gauss = random.getstate()
    numpy_state = np.random.get_state(legacy=True)
    if not isinstance(numpy_state, tuple):
        kind = type(np.random.get_bit_generator()).__name__
        raise TypeError(f"a saved position needs MT19937 as NumPy's global generator, not {kind}")
    return {
        "python": {
            "gauss_next": python_gauss,
            "keys": [int(key) for key in python_keys],
            "version": int(python_version),
        },
        "numpy": {
            "cached_gaussian": float(numpy_state[4]),
            "has_gauss": int(numpy_state[3]),
            "keys": [int(key) for key in numpy_state[1]],
            "kind": str(numpy_state[0]),
            "position": int(numpy_state[2]),
        },
        "torch": torch.get_rng_state().numpy().tobytes().hex(),
    }


def _plain(setting: object) -> object:
    """Return a setting whose comparison is one truth value, also when a tensor holds it."""
    if isinstance(setting, list | tuple):
        return [_plain(part) for part in setting]
    listed = getattr(setting, "tolist", None)
    return setting if listed is None else listed()


def _require_group_settings(state: TrainingResumeState, optimiser: Any) -> None:
    """Refuse parameter groups that are not those of this optimiser."""
    groups = _saved_field(state.optimiser_state, "param_groups")
    own_groups = optimiser.state_dict()["param_groups"]
    if not isinstance(groups, list) or len(groups) != len(own_groups):
        raise TrainingResumeMismatch("optimiser state", "incomplete", "one of the same groups")
    for saved, own in zip(groups, own_groups, strict=True):
        held = saved if isinstance(saved, Mapping) else {}
        absent = [name for name in _GROUP_SETTINGS if name not in held]
        # Any other setting that the saved group does not have is one of a newer Torch.
        differing = [
            name for name, value in own.items() if _plain(held.get(name, value)) != _plain(value)
        ]
        if absent or differing:
            raise TrainingResumeMismatch(
                "optimiser state", "incomplete", f"the same {', '.join(absent or differing)}"
            )


def _require_moments(state: TrainingResumeState, optimiser: Any, steps_per_epoch: int) -> None:
    """Refuse moments that Adam cannot hold for these parameters after the saved epochs."""
    moments: Mapping[Any, object] = _saved_table(state.optimiser_state, "state")
    parameters = [parameter for group in optimiser.param_groups for parameter in group["params"]]
    if surplus := set(moments) - set(range(len(parameters))):
        raise TrainingResumeMismatch(
            "optimiser state",
            f"one with moments of {', '.join(sorted(map(str, surplus)))}",
            f"moments of {len(parameters)} parameters",
        )
    steps = state.epochs_completed * steps_per_epoch
    for number, parameter in enumerate(parameters):
        table = moments.get(number)
        held = table if isinstance(table, Mapping) else {}
        for name in ("step", "exp_avg", "exp_avg_sq"):
            fault = _moment_fault(name, held.get(name), parameter, steps)
            if fault is not None:
                raise TrainingResumeMismatch(
                    f"{name} of parameter {number} in the optimiser state",
                    fault,
                    str(steps) if name == "step" else str(tuple(parameter.shape)),
                )


def _moment_fault(name: str, moment: object, parameter: Any, steps: int) -> str | None:
    """Return what is wrong with a saved moment of a parameter, or None."""
    import torch

    if not isinstance(moment, torch.Tensor) or moment.layout != torch.strided:
        return "absent" if moment is None else "no plain tensor"
    shape = () if name == "step" else parameter.shape
    if moment.shape != shape or not moment.is_floating_point():
        return f"{moment.dtype} {tuple(moment.shape)}"
    if not torch.isfinite(moment).all():
        return "not finite"
    if name == "step":
        return None if float(moment) == _counted(steps, moment.dtype) else f"{float(moment):g}"
    if moment.dtype != parameter.dtype:
        return f"{moment.dtype}, not {parameter.dtype}"
    return "negative" if name == "exp_avg_sq" and (moment < 0).any() else None


def _counted(steps: int, dtype: Any) -> float:
    """Return what a counter of this type shows after so many steps of one."""
    import torch

    # From here on, adding 1 no longer changes a number of this type.
    return min(steps, 2 / torch.finfo(dtype).eps)


@contextmanager
def _saved_generator(states: Mapping[str, object], name: str) -> Iterator[Any]:
    """Yield the saved state of a generator, refusing one that is missing or does not fit it."""
    field = f"state of the {name} generator"
    if name not in states:
        raise TrainingResumeMismatch(field, "absent", "complete")
    try:
        yield states[name]
    except (ArithmeticError, LookupError, RuntimeError, TypeError, ValueError) as exc:
        raise TrainingResumeMismatch(field, "damaged", "complete") from exc


def _saved_generators(states: Mapping[str, object]) -> Callable[[], None]:
    """Return a call that puts the three global generators at their saved positions.

    Every state is judged here by a generator of its own, so that a refusal leaves
    the global ones as they are.
    """
    import random

    import numpy as np
    import torch

    own = type(np.random.get_bit_generator()).__name__
    if own != "MT19937":
        raise TrainingResumeMismatch("NumPy generator", "MT19937", own)
    python, numpy_state, sampler = random.Random(), np.random.RandomState(), torch.Generator()
    with _saved_generator(states, "python") as saved:
        *words, place = saved["keys"]
        gauss = saved["gauss_next"]
        if saved["version"] != python.getstate()[0] or not isinstance(gauss, float | None):
            raise ValueError("another form of the state")
        _require_twister(words, place, 0.0 if gauss is None else gauss)
        python.setstate((saved["version"], (*words, place), gauss))
    with _saved_generator(states, "numpy") as saved:
        words, place, waiting = saved["keys"], saved["position"], saved["has_gauss"]
        _require_twister(words, place, saved["cached_gaussian"])
        if index(waiting) not in (0, 1):
            raise ValueError("a second normal number either waits or does not")
        keys = np.array(words, dtype=np.uint32)
        numpy_state.set_state((saved["kind"], keys, place, waiting, saved["cached_gaussian"]))
    with _saved_generator(states, "torch") as saved:
        sampler.set_state(torch.frombuffer(bytearray.fromhex(saved), dtype=torch.uint8).clone())

    def continue_there() -> None:
        random.setstate(python.getstate())
        np.random.set_state(numpy_state.get_state())
        torch.set_rng_state(sampler.get_state())

    return continue_there


def _require_twister(words: list[Any], place: Any, gauss: Any) -> None:
    """Refuse a table and a place that no MT19937 generator can have.

    Older versions of NumPy take any place, and then read memory outside the table.
    """
    if len(words) != _TWISTER_WORDS or not all(0 <= index(word) < 2**32 for word in words):
        raise ValueError("the table does not hold 624 words of 32 bits")
    if not any(words):
        raise ValueError("no seed gives a table of zeros, which draws the same number for ever")
    if not 0 <= index(place) <= _TWISTER_WORDS or not math.isfinite(gauss):
        raise ValueError("the place is outside the table, or the waiting number is not finite")


def _comparable_config(config: Mapping[str, object]) -> dict[str, object]:
    """Return the configuration fields a resume must match on.

    ``epochs`` is excluded deliberately: continuing a run for more epochs than
    it was first given is the ordinary reason to resume. ``event_data`` is
    excluded because its digest is the fingerprint of the data, which is
    compared on its own.
    """
    left_out = {"epochs", "event_data"}
    return {key: value for key, value in sorted(config.items()) if key not in left_out}


def _describe(config: Mapping[str, object]) -> str:
    return ", ".join(f"{key}={value!r}" for key, value in sorted(config.items()))


__all__ = [
    "TRAINING_RESUME_SCHEMA_VERSION",
    "TrainingResumeMismatch",
    "TrainingResumeState",
    "apply_resume_state",
    "capture_resume_state",
    "dataset_fingerprint",
    "resume_state_from_payload",
]
