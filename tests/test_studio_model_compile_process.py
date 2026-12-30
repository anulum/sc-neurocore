# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio catalogue-model compiler process contracts

"""The catalogue-model compile worker writes RTL and its evidence, or refuses before writing any."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import cast

import pytest

from sc_neurocore.neurons.universal_dsl import load_schema
from sc_neurocore.studio.model_catalogue import get_model_detail
from sc_neurocore.studio.model_compile_configuration import (
    ModelCompileRefused,
    resolve_model_compile_configuration,
)
from sc_neurocore.studio.platform.jobs import StudioJobContext
from sc_neurocore.studio.platform.model_compile_process import run_model_compile_process_task
from tests.studio_linked_installation import linked_installation, run_in_installation


def _context(tmp_path: Path) -> StudioJobContext:
    work_dir = tmp_path / "job"
    work_dir.mkdir()
    return StudioJobContext(
        job_id="sj_model_compile_test",
        work_dir=work_dir,
        cancel_event=threading.Event(),
        max_artifact_bytes=2 * 1024 * 1024,
    )


def test_model_compile_process_writes_rtl_and_action_evidence(tmp_path: Path) -> None:
    """A compile writes the RTL, the configuration and profile it was built from, and its evidence.

    Parameters
    ----------
    tmp_path : Path
        Test-owned job directory.
    """
    context = _context(tmp_path)

    result = run_model_compile_process_task(
        context,
        {
            "model_name": "SCLapicqueLIFNeuron",
            "params": {"tau": 15.0},
            "dt": 1.0,
            "integrator": "exp_euler",
            "q_format": "Q16.16",
            "module_name": "sc_lapicque_selected",
            "function_lowering": "lut-v1",
        },
    )

    assert "module sc_lapicque_selected" in cast(str, result["verilog"])
    assert result["chars"] == len(cast(str, result["verilog"]))
    traceability = cast(dict[str, object], result["compile_traceability"])
    source_payload = cast(dict[str, object], traceability["source_payload"])
    configuration = dict(cast(dict[str, object], result["compile_configuration"]))
    profile = cast(dict[str, object], configuration.pop("profile"))
    contract = cast(dict[str, object], configuration.pop("numeric_contract"))
    assert (contract["q_format"], contract["representable"]) == ("Q16.16", True)
    assert source_payload["function_lowering"] == contract["function_lowering"] == "lut-v1"
    assert configuration == {
        "dt": 1.0,
        "function_lowering": "lut-v1",
        "integrator": "exp_euler",
        "model_name": "SCLapicqueLIFNeuron",
        "q_format": "Q16.16",
        # A deterministic model's RTL starts no LFSR, so it records no seed.
        "rng_seed": None,
        "schema_name": "sc_lapicque_lif",
        "schema_sha256": source_payload["schema_sha256"],
    }
    # The evidence records the realisation the RTL was generated from: the authored
    # exact-flow exponential-Euler profile, not a derived override.
    assert profile["contract"] == "sc-neurocore.model-profile.v1"
    assert profile["declared_method"] == "exp_euler"
    assert profile["method"] == "exp_euler"
    assert profile["exactness"] == "exact-linear-relaxation"
    assert profile["macro_step"] == 1.0
    assert profile["randomness"] == "none"
    assert profile["derived"] is False
    assert [artifact.relative_path for artifact in context.artifacts] == [
        "compiler/model-result.json",
        "compiler/model-evidence.json",
    ]
    evidence = json.loads((tmp_path / "job/compiler/model-evidence.json").read_text())
    assert evidence["action_kind"] == "studio.models.compile"
    assert evidence["replay_route"] == "POST /api/models/compile"


def test_model_compile_process_uses_schema_defaults(tmp_path: Path) -> None:
    """A request naming only the model and format takes the schema's step, integrator and module name.

    Parameters
    ----------
    tmp_path : Path
        Test-owned job directory.
    """
    context = _context(tmp_path)

    result = run_model_compile_process_task(
        context,
        {"model_name": "SCLapicqueLIFNeuron", "q_format": "Q8.8"},
    )

    assert result["module_name"] == "sc_sc_lapicque_lif_neuron"
    configuration = cast(dict[str, object], result["compile_configuration"])
    assert configuration["dt"] == 1.0
    assert configuration["function_lowering"] == "v2"
    assert configuration["integrator"] == "exp_euler"
    assert configuration["schema_name"] == "sc_lapicque_lif"


@pytest.mark.parametrize(
    "payload, message",
    [
        ({}, "model_name"),
        ({"model_name": "MissingNeuron"}, "Unknown Studio model"),
        ({"model_name": "SCLapicqueLIFNeuron", "function_lowering": "lut"}, "function_lowering"),
        ({"model_name": "ATypeKNeuron"}, "no canonical schema"),
        ({"model_name": "SCLapicqueLIFNeuron", "integrator": "rk4"}, "not declared"),
        ({"model_name": "SCLapicqueLIFNeuron", "params": {"missing": 1}}, "Unknown schema"),
        ({"model_name": "SCLapicqueLIFNeuron", "q_format": "Q1.0"}, "between 2 and 64"),
        ({"model_name": "SCLapicqueLIFNeuron", "integrator": 1}, "integrator"),
        ({"model_name": "SCLapicqueLIFNeuron", "params": []}, "params"),
        ({"model_name": "SCLapicqueLIFNeuron", "params": {"tau": True}}, "finite numbers"),
        ({"model_name": "SCLapicqueLIFNeuron", "params": {"tau": float("nan")}}, "finite numbers"),
        ({"model_name": "SCLapicqueLIFNeuron", "dt": "slow"}, "positive number"),
        ({"model_name": "SCLapicqueLIFNeuron", "dt": 0}, "positive number"),
    ],
)
def test_model_compile_process_rejects_invalid_payloads(
    tmp_path: Path, payload: dict[str, object], message: str
) -> None:
    """An invalid request is refused with a message naming the fault, and nothing is written.

    Parameters
    ----------
    tmp_path : Path
        Test-owned job directory.
    payload : dict[str, object]
        The invalid request.
    message : str
        A pattern the refusal's message must match.
    """
    context = _context(tmp_path)

    with pytest.raises(ValueError, match=message):
        run_model_compile_process_task(context, payload)

    assert context.artifacts == ()


def catalogue_record() -> dict[str, object]:
    """Read the compiler settings from the distributed Lapicque model.

    Returns
    -------
    dict[str, object]
        The public catalogue detail, with a separate mapping of compiler choices.
    """
    detail = get_model_detail("SCLapicqueLIFNeuron")
    assert detail is not None
    return {**detail, "compile_configuration": dict(detail["compile_configuration"])}


def test_model_compile_process_rejects_corrupt_catalogue_configuration() -> None:
    """An empty list of integrators in a catalogue record is a fault in that record."""
    detail = catalogue_record()
    configuration = cast(dict[str, object], detail["compile_configuration"])
    configuration["integrators"] = []
    catalogue = {"SCLapicqueLIFNeuron": detail}
    with pytest.raises(ValueError, match="configuration 'integrators' is invalid") as fault:
        resolve_model_compile_configuration(
            {"model_name": "SCLapicqueLIFNeuron"}, detail_getter=catalogue.get
        )
    assert not isinstance(fault.value, ModelCompileRefused)


@pytest.mark.parametrize("section", ["integration", "parameters"])
def test_model_compile_process_rejects_corrupt_schema_sections(
    tmp_path: Path, section: str
) -> None:
    """A previously valid record can refer to a damaged schema on disk.

    Parameters
    ----------
    tmp_path : Path
        Directory for the schema copy.
    section : str
        Section whose new value is an array instead of an object.
    """
    detail = catalogue_record()
    configuration = cast(dict[str, object], detail["compile_configuration"])
    schema_path = tmp_path / "sc_lapicque_lif.json"
    schema = load_schema("sc_lapicque_lif")
    schema[section] = []
    schema_path.write_text(json.dumps(schema), encoding="utf-8")
    configuration["schema_name"] = str(schema_path)
    catalogue = {"SCLapicqueLIFNeuron": detail}
    with pytest.raises(ValueError, match=f"invalid {section}") as fault:
        resolve_model_compile_configuration(
            {"model_name": "SCLapicqueLIFNeuron"}, detail_getter=catalogue.get
        )
    assert not isinstance(fault.value, ModelCompileRefused)


#: Read a replacement schema in a fresh installation, then ask its compiler worker for RTL.
COMPILE_IN_INSTALLATION = """
import json
import threading
from pathlib import Path

from sc_neurocore.neurons import universal_dsl
from sc_neurocore.studio.model_compile_configuration import ModelCompileRefused
from sc_neurocore.studio.platform.jobs import StudioJobContext
from sc_neurocore.studio.platform.model_compile_process import run_model_compile_process_task

work_dir = Path("job")
work_dir.mkdir()
job = StudioJobContext(
    job_id="sj_schema_check",
    work_dir=work_dir,
    cancel_event=threading.Event(),
    max_artifact_bytes=2 * 1024 * 1024,
)
try:
    run_model_compile_process_task(job, {"model_name": "SCLapicqueLIFNeuron"})
except ModelCompileRefused as error:
    print(json.dumps({
        "loaded": universal_dsl.load_schema("sc_lapicque_lif"),
        "reason": str(error),
        "artifacts": [item.relative_path for item in job.artifacts],
    }))
else:
    raise AssertionError("The worker produced a circuit from a damaged installation")
"""


@pytest.mark.parametrize("section", ["integration", "parameters", "extensions"])
def test_installed_worker_leaves_no_output_for_bad_schema(tmp_path: Path, section: str) -> None:
    """The real catalogue withholds a damaged model before the worker can emit RTL.

    Parameters
    ----------
    tmp_path : Path
        Directory for the installation and its job store.
    section : str
        Malformed section of the bundled schema, including invalid integrator options.
    """
    source = linked_installation(
        tmp_path / "installation",
        real_files=("neurons/universal_dsl.py", "studio/platform/model_compile_process.py"),
        withheld=(
            "neurons/model_schemas/sc_lapicque_lif.toml",
            "neurons/model_schemas/sc_lapicque_lif.json",
        ),
    )
    schema = load_schema("sc_lapicque_lif")
    if section == "extensions":
        schema["extensions"]["integrator_options"] = "map"
    else:
        schema[section] = []
    path = source / "sc_neurocore" / "neurons" / "model_schemas" / "sc_lapicque_lif.json"
    with path.open("x", encoding="utf-8") as handle:
        json.dump(schema, handle)
    answer = run_in_installation(source, COMPILE_IN_INSTALLATION)
    assert answer["loaded"] == schema
    assert answer["reason"] == "Studio model 'SCLapicqueLIFNeuron' has no canonical schema."
    assert answer["artifacts"] == []
    assert list((source.parent / "job").iterdir()) == []
