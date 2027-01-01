# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Worker job refusal codes

"""Render known job-policy reasons without trusting worker-supplied error text.

Workers may select a finite code; its public wording belongs to this source.
Unknown codes, legacy output and arbitrary text never acquire authored status.
Cross-domain failures outside this vocabulary use the fixed fallback while
their diagnostic text remains in custody. The training reasons that tell the
caller how to start the run again, and those for which stored weights cannot
be loaded, are part of the vocabulary; no other training reason crosses the
process boundary.
"""

from sc_neurocore.refusals import AuthoredRefusal
from sc_neurocore.studio.evidence_refusals import EVIDENCE_OF_JOB_UNUSABLE
from sc_neurocore.studio.platform.jobs_failures import (
    GENERIC_JOB_FAILURE,
    StudioJobError,
)
from sc_neurocore.studio.platform.jobs_models import StudioJobRefused
from sc_neurocore.studio.platform.recording_limits import MAX_RECORDING_BYTES
from sc_neurocore.studio.platform.worker_host import WorkerStartLate
from sc_neurocore.studio.recording_refusals import (
    RECORDING_DECODED_LIMIT,
    RECORDING_REFUSED,
    RECORDING_SEED_CHANGED,
)
from sc_neurocore.studio.training_refusals import (
    STORED_WEIGHTS_KEY,
    STORED_WEIGHTS_NEED_PYTORCH,
    STORED_WEIGHTS_NO_CHECKPOINT,
    STORED_WEIGHTS_NO_MODEL,
    STORED_WEIGHTS_RESUME,
    STORED_WEIGHTS_SCHEMA,
    STORED_WEIGHTS_UNREADABLE,
    TRAINING_NEEDS_PYTORCH,
    TRAINING_RESUME_FINISHED,
    TRAINING_RESUME_INCOMPLETE,
    TRAINING_RESUME_OTHER_DATA,
    TRAINING_RESUME_OTHER_SETTINGS,
    TRAINING_SPLIT_EMPTY,
    TRAINING_THRESHOLD_DIVERGED,
    TRAINING_WEIGHT_DIVERGED,
    VALIDATION_SPLIT_EMPTY,
)

WORKER_FAILURE_SCHEMA = "studio.worker.failure.v1"
HOST_TOO_BUSY = (
    "The host of the service was too busy to start this work in time. "
    "Nothing was computed; try again."
)
SPIKE_LOG_UNAVAILABLE = "Spike Log inspection is unavailable in this Studio installation."
SPIKE_LOG_WIRE_FAILED = "Spike Log wire inspection failed."
SPIKE_LOG_EVIDENCE_REFUSED = "Spike Log detached evidence could not be verified."
NWB_UNAVAILABLE = "NWB processing is unavailable in this Studio installation."
NWB_IMPORT_REFUSED = "Studio could not verify the selected NWB recording or import evidence."
AEDAT4_UNAVAILABLE = "AEDAT 4.0 processing is unavailable in this Studio installation."
AEDAT4_IMPORT_REFUSED = (
    "Studio could not verify the selected AEDAT 4.0 recording or import evidence."
)
NMNIST_UNAVAILABLE = "N-MNIST processing is unavailable in this Studio installation."
NMNIST_IMPORT_REFUSED = (
    "Studio could not verify the selected N-MNIST sample or its import evidence."
)
PROPHESEE_RAW_UNAVAILABLE = "Prophesee RAW processing is unavailable in this Studio installation."
PROPHESEE_RAW_IMPORT_REFUSED = (
    "Studio could not verify the selected Prophesee RAW recording or its import evidence."
)
PROPHESEE_HDF5_UNAVAILABLE = "Prophesee HDF5 processing is unavailable in this Studio installation."
PROPHESEE_HDF5_IMPORT_REFUSED = (
    "Studio could not verify the selected Prophesee HDF5 recording or its import evidence."
)
TABULAR_DVS_UNAVAILABLE = "DVS event table processing is unavailable in this Studio installation."
TABULAR_DVS_IMPORT_REFUSED = (
    "DVS event table import requires the exact selected original and its format and clock profile."
)
AEDAT31_UNAVAILABLE = "AEDAT 3.1 processing is unavailable in this Studio installation."
AEDAT31_IMPORT_REFUSED = "AEDAT 3.1 import requires an exact selected recording and packet profile."
AEDAT2_UNAVAILABLE = "AEDAT 2.0 processing is unavailable in this Studio installation."
AEDAT2_IMPORT_REFUSED = (
    "Studio could not verify the selected AEDAT 2.0 recording or its import evidence."
)
HEATMAP_INCOMPLETE_MESSAGE = (
    "The heatmap could not measure every requested point. Check both sweep parameters and ranges."
)
ANALYSIS_INPUT_REFUSED = (
    "The model or the equations refused an input of this analysis. "
    "Check the parameters, the drive and the swept range."
)
ANALYSIS_RUN_FAILED = (
    "A run of this analysis could not compute a finite result. "
    "Check the parameters, the timestep and the swept range."
)
_MESSAGES = {
    "host_too_busy": HOST_TOO_BUSY,
    "analysis_input": ANALYSIS_INPUT_REFUSED,
    "analysis_run": ANALYSIS_RUN_FAILED,
    "heatmap_incomplete": HEATMAP_INCOMPLETE_MESSAGE,
    "aedat2_unavailable": AEDAT2_UNAVAILABLE,
    "aedat31_unavailable": AEDAT31_UNAVAILABLE,
    "tabular_dvs_unavailable": TABULAR_DVS_UNAVAILABLE,
    "aedat2_import": AEDAT2_IMPORT_REFUSED,
    "aedat31_import": AEDAT31_IMPORT_REFUSED,
    "tabular_dvs_import": TABULAR_DVS_IMPORT_REFUSED,
    "prophesee_hdf5_unavailable": PROPHESEE_HDF5_UNAVAILABLE,
    "prophesee_hdf5_import": PROPHESEE_HDF5_IMPORT_REFUSED,
    "prophesee_raw_unavailable": PROPHESEE_RAW_UNAVAILABLE,
    "prophesee_raw_import": PROPHESEE_RAW_IMPORT_REFUSED,
    "nmnist_unavailable": NMNIST_UNAVAILABLE,
    "nmnist_import": NMNIST_IMPORT_REFUSED,
    "aedat4_unavailable": AEDAT4_UNAVAILABLE,
    "aedat4_import": AEDAT4_IMPORT_REFUSED,
    "spike_log_unavailable": SPIKE_LOG_UNAVAILABLE,
    "spike_log_wire": SPIKE_LOG_WIRE_FAILED,
    "spike_log_evidence": SPIKE_LOG_EVIDENCE_REFUSED,
    "nwb_unavailable": NWB_UNAVAILABLE,
    "nwb_import": NWB_IMPORT_REFUSED,
    "graph_json_size": "Graph job JSON exceeds its byte limit.",
    "graph_json": "Graph job requires finite UTF-8 JSON.",
    "graph_portability": "Graph job request cannot be sealed portably.",
    "graph_envelope": "Graph job envelope is invalid.",
    "graph_request_digest": "Graph job request digest does not match.",
    "graph_seed_json": "Graph job seed JSON is invalid.",
    "graph_spec_digest": "Graph job specification digest does not match.",
    "artifact_size": "Studio job artifact exceeds configured size limit.",
    "artifact_absent": "Studio job artifact is unavailable.",
    "event_json": "Studio job event payload must be JSON.",
    "event_size": "Studio job event log exceeds configured size limit.",
    "seed_absent": "Studio job seed input is unavailable.",
    "seed_size": "Studio job seed input exceeds configured size limit.",
    "control_seed_absent": "Studio job control seed is unavailable.",
    "control_seed_size": "Studio job control seed exceeds configured size limit.",
    "control_size": "Studio job control command exceeds configured size limit.",
    "control_json": "Studio job control command is not valid JSON.",
    "control_object": "Studio job control command must be a JSON object.",
    "artifact_path": "Studio job artifact path escapes the job directory.",
    "seed_path": "Studio job seed-input path escapes the seed directory.",
    "control_seed_path": "Studio job control-seed path escapes the control-seed directory.",
    "job_path": "Studio job path escapes the job root.",
    "relative_path": "Path must be a confined relative path.",
    "training_mnist_torchvision": (
        "The MNIST dataset needs torchvision, which is not installed here; "
        "install it or choose the synthetic dataset. No other data was substituted."
    ),
    "training_needs_pytorch": TRAINING_NEEDS_PYTORCH,
    "training_resume_finished": TRAINING_RESUME_FINISHED,
    "training_resume_other_data": TRAINING_RESUME_OTHER_DATA,
    "training_resume_other_settings": TRAINING_RESUME_OTHER_SETTINGS,
    "training_resume_incomplete": TRAINING_RESUME_INCOMPLETE,
    "training_split_empty": TRAINING_SPLIT_EMPTY,
    "training_validation_empty": VALIDATION_SPLIT_EMPTY,
    "training_weight_diverged": TRAINING_WEIGHT_DIVERGED,
    "training_threshold_diverged": TRAINING_THRESHOLD_DIVERGED,
    "stored_weights_need_pytorch": STORED_WEIGHTS_NEED_PYTORCH,
    "stored_weights_unreadable": STORED_WEIGHTS_UNREADABLE,
    "stored_weights_no_checkpoint": STORED_WEIGHTS_NO_CHECKPOINT,
    "stored_weights_schema": STORED_WEIGHTS_SCHEMA,
    "stored_weights_no_model": STORED_WEIGHTS_NO_MODEL,
    "stored_weights_key": STORED_WEIGHTS_KEY,
    "stored_weights_resume": STORED_WEIGHTS_RESUME,
    "evidence_of_job_unusable": EVIDENCE_OF_JOB_UNUSABLE,
    "dataset_export": "The selected signed DVS dataset could not be exported.",
    "recording_source": "Recording source is unavailable or exceeds its limit.",
    "recording_result_size": "Recording result exceeds its configured size limit.",
    "recording_seed_changed": RECORDING_SEED_CHANGED,
    "recording_decoded_limit": RECORDING_DECODED_LIMIT,
    **{f"recording_{reason}": sentence for reason, sentence in RECORDING_REFUSED.items()},
}
_CODES = {message: code for code, message in _MESSAGES.items()}


class SpikeLogWireRefused(StudioJobRefused):
    """Signal a wire-reader refusal with its observed bounded byte position.

    Parameters
    ----------
    offset : int
        Position in the bytes at which reading stopped.
    """

    def __init__(self, offset: int) -> None:
        super().__init__(SPIKE_LOG_WIRE_FAILED)
        self.offset = offset


class WorkerRunRefused(AuthoredRefusal):
    """Pair a sentence of the worker vocabulary with the diagnostic that it stands for.

    The sentence is what a caller reads; the text of the exception is the diagnostic,
    which stays in the custody of the job.

    Parameters
    ----------
    sentence : str
        A sentence of the reviewed vocabulary.
    diagnostic : str
        The refusal or failure of the run itself.
    """

    def __init__(self, sentence: str, *, diagnostic: str) -> None:
        super().__init__(diagnostic)
        self.sentence = sentence


def worker_refusal_code(error: BaseException) -> str | None:
    """Encode a typed authored refusal or a late start in the reviewed worker vocabulary.

    Parameters
    ----------
    error : BaseException
        Source-produced exception, whose type and exact authored wording are checked. A
        late start is known by its type alone.

    Returns
    -------
    str | None
        Finite refusal code, or no code for an unmarked or cross-domain fault.
    """
    if isinstance(error, WorkerStartLate):
        return _CODES[HOST_TOO_BUSY]
    if isinstance(error, WorkerRunRefused):
        return _CODES.get(error.sentence)
    return _CODES.get(str(error)) if isinstance(error, AuthoredRefusal) else None


def worker_job_error(payload: dict[object, object], *, diagnostic: str) -> StudioJobError:
    """Retain worker diagnostics and render a known code from the versioned contract.

    A code conveys a worker's reported reason, not proof of the incident. Public
    wording always comes from source, even if the worker forges the code. A
    Spike Log wire fault may include one bounded integer cursor position.
    A worker ``public_error`` field is deliberately ignored.

    Parameters
    ----------
    payload : dict[object, object]
        Untrusted worker fields. Only the expected schema and a known code select
        source-owned wording; their presence does not prove the incident.
    diagnostic : str
        Retained original diagnostic, absent from the public projection.

    Returns
    -------
    StudioJobError
        Private diagnostic paired with finite source wording or the fixed fallback.
    """
    code = payload.get("refusal_code")
    message = GENERIC_JOB_FAILURE
    if payload.get("failure_schema") == WORKER_FAILURE_SCHEMA and isinstance(code, str):
        message = _MESSAGES.get(code, GENERIC_JOB_FAILURE)
        offset = payload.get("wire_byte_offset")
        if code == "spike_log_wire" and type(offset) is int and 0 <= offset <= MAX_RECORDING_BYTES:
            message = f"Spike Log wire inspection stopped at byte {offset}."
    return StudioJobError(diagnostic, public_message=message)
