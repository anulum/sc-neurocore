# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the command line of the neuron models

"""Ask the command line about bundled models, own files and requests it cannot meet."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
from contextlib import chdir
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.compiler.platforms import get_profile, list_profiles
from sc_neurocore.neurons.dsl_cli import PRECISION_MODES, main
from sc_neurocore.neurons.universal_dsl import UniversalNeuron, list_bundled_schemas
from tests.studio_linked_installation import SOURCE_PACKAGE, linked_installation
from tools.host_limits import time_limit

REPOSITORY = Path(__file__).resolve().parents[1]
UNKNOWN = "'list' names the bundled ones, and a file is named with its ending"
Captured = pytest.CaptureFixture[str]


def _schema(**sections: Any) -> dict[str, Any]:
    """Describe a decay to zero, with other sections in place of its own."""
    return {
        "metadata": {"schema_version": 1, "name": "decay"},
        "state": {"v": 1.0},
        "parameters": {"rate": 0.5},
        "dynamics": {"v": "-rate * v"},
        "integration": {"dt": 0.5, "method": "euler"},
    } | sections


def _file(folder: Path, **sections: Any) -> str:
    """Write such a schema and return its path."""
    path = folder / "decay.json"
    path.write_text(json.dumps(_schema(**sections)), encoding="utf-8")
    return str(path)


def _refused(capsys: Captured, *command: str, status: int = 1) -> str:
    """Return what the error stream says of a command that is refused, without an output."""
    with pytest.raises(SystemExit) as ended:
        main(command)
    answer = capsys.readouterr()
    assert (ended.value.code, answer.out) == (status, "")
    return answer.err


@pytest.mark.parametrize("module", ["sc_neurocore.neurons", "sc_neurocore.neurons.dsl_cli"])
def test_the_program_lists_every_bundled_model(module: str) -> None:
    """Both ways to start it name each model once and mark the ones that cannot be run."""
    ended = subprocess.run(
        [sys.executable, "-m", module, "list"],
        capture_output=True,
        encoding="utf-8",
        timeout=time_limit(120),
        check=False,
    )
    assert ended.returncode == 0, ended.stderr
    title, *lines = ended.stdout.splitlines()
    names = list_bundled_schemas()
    assert title == f"Bundled model schemas: {len(names)}"
    assert [line.split()[0] for line in lines] == names
    marked = {line.split()[0] for line in lines if line.endswith("  (description only)")}
    assert {"benda_herz", "larter_breakspear"} <= marked
    assert not {"lif", "izhikevich", "hodgkin_huxley"} & marked
    lif = next(line for line in lines if line.split()[0] == "lif")
    assert "state=[v]" in lif and "doi=" in lif


def test_a_model_is_shown_with_its_equations(capsys: Captured) -> None:
    """The page of a model holds what its schema states."""
    main(["info", "izhikevich"])
    shown = capsys.readouterr().out
    neuron = UniversalNeuron.from_schema("izhikevich")
    assert f"Model: {neuron.name}\n" in shown and f"DOI: {neuron.doi}\n" in shown
    assert "State variables: ['v', 'u']\n" in shown
    for variable, equation in neuron.list_equations().items():
        assert f"  d{variable}/dt = {equation}\n" in shown
    assert "\nThreshold: " in shown and "\nReset:\n  v ← " in shown
    assert "Description only" not in shown


def test_a_described_model_is_shown_with_the_reason(capsys: Captured) -> None:
    """A model that cannot be run has its page too, and the page says why."""
    main(["info", "benda_herz"])
    shown = capsys.readouterr().out
    assert "ODEs:\n  d" in shown
    assert "\nDescription only: schema 'BendaHerzNeuron' is a descriptive record: " in shown
    for command in ("simulate", "compile", "precision"):
        said = _refused(capsys, command, "benda_herz")
        assert said.startswith("error: schema 'BendaHerzNeuron' is a descriptive record: ")


def test_an_own_file_is_shown_with_what_it_leaves_out(tmp_path: Path, capsys: Captured) -> None:
    """A schema without a threshold, a reset or a source has no such lines."""
    path = _file(tmp_path, extensions={"laboratory": "own"})
    main(["info", path])
    shown = capsys.readouterr().out
    assert "Author: —\nYear: —\nDOI: —\nDescription: —\n" in shown
    assert "Threshold" not in shown and "Reset" not in shown
    assert shown.endswith("\nExtensions: {'laboratory': 'own'}\n")


def test_the_simulation_counts_the_spikes_of_the_model(capsys: Captured) -> None:
    """The program and the model agree on every spike and on the state at the end."""
    neuron = UniversalNeuron.from_schema("izhikevich")
    spikes = [step for step in range(200) if neuron.step(I=10.0)]
    assert 1 < len(spikes) < 200
    main(["simulate", "izhikevich", "-n", "200", "-I", "10"])
    shown = capsys.readouterr().out
    assert [int(step) for step in re.findall(r"SPIKE at step (\d+)", shown)] == spikes
    end = (
        f"\nModel: {neuron.name}\nSteps: 200, Current: 10.0\n"
        f"Spikes: {len(spikes)}\nFinal state: {neuron.state}\n"
    )
    assert shown.endswith(end)
    main(["simulate", "izhikevich", "-n", "200", "-I", "10", "--quiet"])
    assert capsys.readouterr().out == end


def test_a_simulation_without_a_value_ends_with_the_reason(capsys: Captured) -> None:
    """A current that is no number ends the first step."""
    said = _refused(capsys, "simulate", "lif", "-I", "nan")
    assert said == "error: 'v' became non-finite (nan) after a euler step\n"


@pytest.mark.parametrize("steps", ["0", "-5", "many", "1.5"])
def test_a_number_of_steps_is_a_whole_number(steps: str, capsys: Captured) -> None:
    """A simulation without a step is a slip in the command line."""
    said = _refused(capsys, "simulate", "lif", f"--steps={steps}", status=2)
    assert said.endswith(f"argument --steps/-n: '{steps}' is not a whole number from 1 on\n")


def test_a_model_is_compiled_as_its_method_compiles_it(tmp_path: Path, capsys: Captured) -> None:
    """The file holds the same text as the standard output, and its size is counted in bytes."""
    text = UniversalNeuron.from_schema("lif").to_verilog(data_width=16, fraction=8)
    main(["compile", "lif"])
    assert capsys.readouterr().out == text + "\n"
    target = tmp_path / "lif.v"
    main(["compile", "lif", "-o", str(target)])
    assert target.read_bytes() == text.encode("utf-8")
    assert capsys.readouterr().out == (
        f"Written: {target} ({target.stat().st_size} bytes, Q8.8, "
        "overflow=saturate, rounding=truncate)\n"
    )


def test_a_target_brings_its_format_and_an_option_changes_one_part(
    tmp_path: Path, capsys: Captured
) -> None:
    """Overflow and rounding of the command line stand above those of the target."""
    profile = get_profile("loihi2")
    assert (profile.overflow, profile.rounding) != ("saturate", "bankers")
    target = tmp_path / "lif.v"
    main(["compile", "lif", "--target", "loihi2", "-o", str(target)])
    assert (
        f"{profile.q_format_label} ({profile.name}), overflow={profile.overflow}, "
        f"rounding={profile.rounding})"
    ) in capsys.readouterr().out
    options = ["--overflow", "saturate", "--rounding", "bankers", "--module-name", "own_name"]
    main(["compile", "lif", "-t", "loihi2", *options, "-o", str(target)])
    assert "overflow=saturate, rounding=bankers)" in capsys.readouterr().out
    expected = UniversalNeuron.from_schema("lif").to_verilog(
        module_name="own_name",
        data_width=profile.data_width,
        fraction=profile.fraction,
        overflow="saturate",
        rounding="bankers",
    )
    assert target.read_text(encoding="utf-8") == expected


def test_what_cannot_be_compiled_is_named(tmp_path: Path, capsys: Captured) -> None:
    """The reason comes from the compiler, the list of targets or the file system."""
    said = _refused(capsys, "compile", "lif", "-p", "q115")
    assert said.startswith("error: the model does not compile: equation v: divisor 'tau_m' ")
    said = _refused(capsys, "compile", "lif", "--rounding", "stochastic")
    assert "stochastic product rounding is not supported" in said
    said = _refused(capsys, "compile", "lif", "--target", "abacus")
    assert said == "error: there is no hardware target 'abacus'; 'platforms' names them\n"
    said = _refused(capsys, "compile", "lif", "-t", "artix7", "-p", "q88", status=2)
    assert "not allowed with argument --target/-t" in said
    nowhere = str(tmp_path / "none" / "lif.v")
    said = _refused(capsys, "compile", "lif", "-o", nowhere)
    assert said == f"error: cannot write {nowhere!r}: No such file or directory\n"


@pytest.mark.parametrize("command", ["info", "validate", "compile", "simulate", "precision"])
def test_a_model_that_is_not_there_is_named(command: str, tmp_path: Path, capsys: Captured) -> None:
    """A slip in a name or a path ends with a sentence."""
    for name in ("lief", str(tmp_path / "none.toml")):
        assert _refused(capsys, command, name) == f"error: there is no model {name!r}; {UNKNOWN}\n"


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        ("{", "is not a TOML or JSON file with a schema this version reads"),
        ("[1]", "is not a TOML or JSON file with a schema this version reads"),
        (
            json.dumps(_schema(metadata={"schema_version": 9})),
            "is not a TOML or JSON file with a schema this version reads",
        ),
        (
            json.dumps(_schema(metadata={"schema_version": [1]})),
            "is not a TOML or JSON file with a schema this version reads",
        ),
        (
            json.dumps(_schema(state=[1.0])),
            "is not a model schema: one of its sections is not a table",
        ),
    ],
    ids=["damaged", "another file", "another version", "no version", "a list for a table"],
)
def test_a_file_that_is_no_schema_is_refused(
    content: str, reason: str, tmp_path: Path, capsys: Captured
) -> None:
    """The file is named, and what it is not."""
    path = tmp_path / "model.json"
    path.write_text(content, encoding="utf-8")
    for command in ("info", "validate"):
        assert _refused(capsys, command, str(path)) == f"error: {str(path)!r} {reason}\n"


@pytest.mark.parametrize("substeps", ["two", float("inf")])
def test_a_schema_with_a_mistake_is_shown_and_not_run(
    substeps: object, tmp_path: Path, capsys: Captured
) -> None:
    """The page of the model stays readable, and the check it leads to names the fault."""
    reason = "the model cannot be built from its schema; 'validate' names the faults"
    path = _file(tmp_path, integration={"dt": 0.5, "method": "euler", "substeps": substeps})
    main(["info", path])
    assert capsys.readouterr().out.endswith(f"\nDescription only: {reason}\n")
    assert _refused(capsys, "simulate", path) == f"error: {reason}\n"
    assert _errors_of(path, capsys) == [
        f"[profile] integration.substeps must be a positive integer, got {substeps!r}"
    ]


@pytest.mark.parametrize("dt", [None, 0.001])
def test_the_precision_is_judged_at_the_step_of_the_model(
    dt: float | None, tmp_path: Path, capsys: Captured
) -> None:
    """A schema that states no step runs with 0.1, which Q8.8 holds and 0.001 does not."""
    path = _file(tmp_path, integration={} if dt is None else {"dt": dt})
    main(["precision", path])
    shown = capsys.readouterr().out
    assert [mode[2] in shown for mode in PRECISION_MODES.values()] == [True] * len(PRECISION_MODES)
    compatible = re.search(r"^Compatible modes: (.*)$", shown, re.M)
    assert compatible is not None
    assert ("Q8.8" in compatible[1].split(", ")) is (dt is None)


def test_the_recommendation_is_the_smallest_format(tmp_path: Path, capsys: Captured) -> None:
    """The most precise format has a line of its own only where it is another one."""
    main(["precision", "lif"])
    shown = capsys.readouterr().out
    assert "\nRecommendation: Q8.8 (smallest compatible format)\n" in shown
    assert shown.endswith("  For max precision: Q8.24\n")
    main(["precision", _file(tmp_path, state={"v": 1000.0}, integration={"dt": 0.000005})])
    assert capsys.readouterr().out.endswith("Recommendation: Q18.18 (smallest compatible format)\n")
    main(["precision", _file(tmp_path, state={"v": 1e9})])
    assert capsys.readouterr().out.endswith(
        "Compatible modes: NONE\nRecommendation: Use custom (data_width, fraction) via API\n"
    )


def test_every_hardware_target_is_listed_once(capsys: Captured) -> None:
    """The headings count the targets below them."""
    main(["platforms"])
    shown = capsys.readouterr().out
    profiles = list_profiles()
    names = [line.split()[0] for line in shown.splitlines() if re.match(r"  [a-z0-9]", line)]
    assert sorted(names) == sorted(profile.name for profile in profiles)
    counts = [int(count) for count in re.findall(r"^[A-Z0-9_]+ \((\d+) targets\):$", shown, re.M)]
    assert sum(counts) == len(profiles) and 0 not in counts
    assert f"\nTotal: {len(profiles)} hardware profiles\n" in shown


def test_a_class_without_a_target_has_no_heading(tmp_path: Path) -> None:
    """Own profiles in place of the simulation targets leave that class empty."""
    script = """
import sys
from pathlib import Path
from sc_neurocore.compiler.platforms import list_profiles, load_toml_profile
from sc_neurocore.neurons.dsl_cli import main
for profile in list_profiles(platform_class="simulation"):
    path = Path(sys.argv[1]) / f"{profile.name}.toml"
    path.write_text(
        f'[profile]\\nname = "{profile.name}"\\nvendor = "Own"\\nfamily = "Own"\\n'
        'platform_class = "fpga"\\ndata_width = 16\\nfraction = 8\\n'
        'overflow = "saturate"\\nrounding = "truncate"\\n'
    )
    load_toml_profile(str(path))
main(["platforms"])
"""
    ended = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        capture_output=True,
        encoding="utf-8",
        timeout=time_limit(120),
        check=False,
    )
    assert ended.returncode == 0, ended.stderr
    assert "SIMULATION" not in ended.stdout and "\nFPGA (" in ended.stdout
    assert f"\nTotal: {len(list_profiles())} hardware profiles\n" in ended.stdout


def _errors_of(path: str, capsys: Captured) -> list[str]:
    """Return the errors that the check of a file prints, whose number and status agree."""
    with pytest.raises(SystemExit) as ended:
        main(["validate", path])
    shown = capsys.readouterr().out
    errors = re.findall(r"^  ERROR: (.*)$", shown, re.M)
    assert ended.value.code == 1
    assert shown.endswith(f"\n✗ {path}: {len(errors)} error(s)\n")
    return errors


def test_an_own_file_is_validated(tmp_path: Path, capsys: Captured) -> None:
    """A file that runs passes, and one whose model does not build says why."""
    path = _file(tmp_path)
    main(["validate", path])
    assert capsys.readouterr().out.endswith(f"\n✓ {path}: OK (4 warning(s))\n")
    for sections, reason in (
        ({"dynamics": {"v": "-rate * ("}}, "Invalid equation syntax: '-rate * ('"),
        ({"reset": {"w": "0"}}, "the reset assigns 'w', which is not a state of this neuron"),
    ):
        assert _errors_of(_file(tmp_path, **sections), capsys) == [f"[model] {reason}"]


def test_the_schemas_are_validated_one_by_one_and_together(capsys: Captured) -> None:
    """A schema without a fault passes, and a description is no fault."""
    main(["validate", "lif"])
    assert re.search(r"^✓ lif: OK \(\d+ warning\(s\)\)$", capsys.readouterr().out, re.M)
    main(["validate"])
    count = len(list_bundled_schemas())
    assert f"\nTotal: {count} schemas, 0 error(s), " in capsys.readouterr().out
    main(["validate", "benda_herz"])
    shown = capsys.readouterr().out
    assert "WARNING: [profile] descriptive record, not executable" in shown
    assert re.search(r"^✓ benda_herz: OK ", shown, re.M)


def test_an_installation_with_a_damaged_schema_fails_its_check(tmp_path: Path) -> None:
    """The check of all schemas names the damaged one and ends with status 1."""
    source = linked_installation(
        tmp_path,
        real_files=["neurons/universal_dsl.py", "neurons/schema_validator.py"],
        withheld=["neurons/model_schemas"],
    )
    schemas = source / "sc_neurocore" / "neurons" / "model_schemas"
    schemas.mkdir()
    for entry in (SOURCE_PACKAGE / "neurons" / "model_schemas").iterdir():
        if not entry.name.startswith(("lif.", "adex.")):
            continue
        (schemas / entry.name).write_bytes(entry.read_bytes())
    for entry in schemas.glob("lif.*"):
        entry.write_text(entry.read_text("utf-8").replace("v_rest", "v_nowhere", 1), "utf-8")
    ended = subprocess.run(
        [sys.executable, "-B", "-m", "sc_neurocore.neurons", "validate"],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(source)},
        capture_output=True,
        encoding="utf-8",
        timeout=time_limit(120),
        check=False,
    )
    assert ended.returncode == 1, ended.stderr
    assert re.search(r"^  ✓ adex +0 error\(s\)", ended.stdout, re.M)
    assert re.search(r"^  ✗ lif +[1-9]\d* error\(s\)", ended.stdout, re.M)
    assert re.search(r"^\nTotal: 2 schemas, [1-9]\d* error\(s\)", ended.stdout, re.M)


def _documented() -> list[str]:
    """Return every command of this program that a page shows with its values."""
    found = set()
    for page in sorted((REPOSITORY / "docs").rglob("*.md")):
        for line in page.read_text(encoding="utf-8").splitlines():
            command = re.search(r"python -m sc_neurocore\.neurons ([a-z][^`#|<]*)$", line)
            if command:
                found.add(command[1].strip())
    return sorted(found)


def test_every_command_on_the_pages_works(tmp_path: Path, capsys: Captured) -> None:
    """A reader who copies a line from the documentation gets a result."""
    commands = _documented()
    assert len(commands) > 15
    with chdir(tmp_path):
        for command in commands:
            main(shlex.split(command))
            assert capsys.readouterr().out, command
