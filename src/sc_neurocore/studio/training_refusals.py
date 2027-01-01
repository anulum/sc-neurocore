# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Authored training lifecycle refusals

"""Mark deliberate training admission and weight lifecycle refusals."""

from __future__ import annotations

from typing import Literal

from sc_neurocore.refusals import AuthoredRefusal

_INSTALL_PYTORCH = (
    "PyTorch, which is not installed here. Install it with: pip install sc-neurocore[research]"
)
TRAINING_NEEDS_PYTORCH = f"Training needs {_INSTALL_PYTORCH}"
STORED_WEIGHTS_NEED_PYTORCH = f"Reading stored training weights needs {_INSTALL_PYTORCH}"
TRAINING_SPLIT_EMPTY = "The training split served no samples; a run cannot be fitted on none."
VALIDATION_SPLIT_EMPTY = "The validation split served no samples; a run cannot be judged on none."
TRAINING_WEIGHT_DIVERGED = (
    "The training diverged: a weight of the network is no longer a finite number. "
    "Start again with a lower learning rate."
)
TRAINING_THRESHOLD_DIVERGED = (
    "The training diverged: a firing threshold of the network is no longer a finite number "
    "above zero. Start again with a lower learning rate."
)
TRAINING_RESUME_FINISHED = (
    "The stored run already finished as many epochs as this run asks for in total. "
    "Ask for more epochs, or start a warm run from these weights."
)
TRAINING_RESUME_OTHER_DATA = (
    "The data of this run are not those that the stored run was trained and judged on, so it "
    "cannot be continued exactly. Bring back its data, or start a warm run from these weights."
)
TRAINING_RESUME_OTHER_SETTINGS = (
    "The stored run had another configuration, another network or another kind of device, so it "
    "cannot be continued exactly. Use those of the stored run, or start a warm run from these "
    "weights."
)
TRAINING_RESUME_INCOMPLETE = (
    "The stored run holds no complete position, so it cannot be continued exactly. "
    "Start a warm run from these weights."
)
STORED_WEIGHTS_UNREADABLE = "Training weight payload could not be deserialized."
STORED_WEIGHTS_NO_CHECKPOINT = "Training weight payload is not a checkpoint object."
STORED_WEIGHTS_SCHEMA = "Training weight payload schema is unsupported."
STORED_WEIGHTS_NO_MODEL = "Training weight payload is missing a model state dict."
STORED_WEIGHTS_KEY = "Training weight payload has an invalid state key."
STORED_WEIGHTS_RESUME = "Training weight payload has an invalid resume block."


class TrainingRefusal(AuthoredRefusal):
    """A training validation message that may cross the HTTP boundary.

    Producers raise this only with source-owned messages. Generated parser,
    conversion and worker diagnostic text must not be used as the marker's
    message. Existing ValueError handlers remain compatible.
    """


def require_remaining_epochs(finished: int, total: int) -> None:
    """Refuse to continue a run that has no epoch left.

    Such a run would train nothing and have no loss to report.

    Parameters
    ----------
    finished : int
        Epochs that the stored run has behind it.
    total : int
        Epochs that the new run asks for, those of the stored run included.

    Raises
    ------
    TrainingRefusal
        The total does not exceed the finished epochs.
    """
    if total <= finished:
        raise TrainingRefusal(TRAINING_RESUME_FINISHED)


def require_served_samples(split: Literal["training", "validation"], served: int) -> None:
    """Refuse to go on with a split that served no samples.

    A loss averaged over nothing would read as a perfect zero, so a run asks this
    before it reports a figure for the split.

    Parameters
    ----------
    split : Literal["training", "validation"]
        The split the samples came from.
    served : int
        How many samples its loader served.

    Raises
    ------
    TrainingRefusal
        The split served none.
    """
    if served < 1:
        raise TrainingRefusal(
            TRAINING_SPLIT_EMPTY if split == "training" else VALIDATION_SPLIT_EMPTY
        )
