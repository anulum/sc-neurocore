#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hosted step: Studio balanced network exact coverage

set -eo pipefail

: "${COVERAGE_RCFILE:?the step of the workflow names the coverage configuration}"

namespace="$RUNNER_TEMP/studio-ei-network"
mkdir -p "$namespace"
# Each run must reach its own lines of the module, found by their code rather
# than by number: the engine call (native), the engine-free fallback
# (python-only) and the refusal of an engine without the decimal clock
# (legacy). Each run writes into its own directory, because the repository's
# coverage settings may write a parallel file beside the named one; every
# data file of the run is read and printed with its measured-file count.
# Every run names this step's configuration explicitly, so all three record
# branch data for the one module and can be combined.
cat > "$namespace/verify_run.py" <<'PY'
import ast
import sys
from pathlib import Path

from coverage import CoverageData

source = "src/sc_neurocore/studio/network.py"
run_dir, run = Path(sys.argv[1]), sys.argv[2]
tree = ast.parse(open(source, encoding="utf-8").read())


def raised(message):
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Raise)
            and isinstance(node.exc, ast.Call)
            and node.exc.args
            and isinstance(node.exc.args[0], ast.Constant)
            and node.exc.args[0].value == message
        ):
            return node.lineno
    raise SystemExit(f"{source} no longer raises {message!r}")


def function(name):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise SystemExit(f"{source} no longer defines {name}")


def engine_call():
    for node in ast.walk(function("_simulate_rust")):
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "simulate"
        ):
            return node.lineno
    raise SystemExit(f"{source} no longer calls the engine simulator")


def first_statement(name):
    body = function(name).body
    if isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    return body[0].lineno


expected = {
    "native": {engine_call()},
    "python-only": {
        raised("Studio Rust E-I network simulator unavailable"),
        first_statement("_simulate_numpy"),
    },
    "legacy": {raised("Installed E-I engine cannot execute the requested decimal grid")},
}[run]
files = sorted([*run_dir.glob(".coverage"), *run_dir.glob(".coverage.*")])
if not files:
    raise SystemExit(f"The {run} run wrote no coverage data file in {run_dir}")
lines = set()
for path in files:
    data = CoverageData(basename=str(path))
    data.read()
    own = data.lines(source) or []
    lines.update(own)
    print(f"{run}: {path.name} measured {len(data.measured_files())} files, {len(own)} lines of {source}")
missing = sorted(expected - lines)
if missing:
    raise SystemExit(f"The {run} run did not reach its own lines {missing} of {source}")
PY
mkdir -p "$namespace/runs/native" "$namespace/runs/python-only" "$namespace/runs/legacy"
COVERAGE_FILE="$namespace/runs/native/.coverage" python -m coverage run \
  --rcfile="$COVERAGE_RCFILE" -m pytest \
  --no-cov -q tests/test_studio_ei_network_model.py tests/test_ei_network_engine_binding.py \
  -k 'test_public or test_ei_network_engine_binding'
python "$namespace/verify_run.py" "$namespace/runs/native" native

python - "$namespace/python-only" <<'PY'
import sys
from pathlib import Path

from studio.hosted.test_host_jobs_python_only import _python_without_engine

_python_without_engine(Path(sys.argv[1]))
PY
isolated="$namespace/python-only/bin/python"
export PYTHONPATH="$GITHUB_WORKSPACE/src:$GITHUB_WORKSPACE"
"$isolated" -c 'from importlib.util import find_spec; assert find_spec("sc_neurocore_engine") is None'
"$isolated" -c 'import sc_neurocore.studio.network as network; print("python-only imports", network.__file__)'
# The root conftest puts bridge/ ahead of the import path, and the native
# build of this job sits there: under it the engine-free and the legacy
# interpreter would both load the checkout's engine. Their runs collect
# without the conftest, so each imports only the engine it is given.
COVERAGE_FILE="$namespace/runs/python-only/.coverage" "$isolated" -m coverage run \
  --rcfile="$COVERAGE_RCFILE" -m pytest --no-cov --noconftest -q \
  tests/test_studio_ei_network_model.py -k test_public
python "$namespace/verify_run.py" "$namespace/runs/python-only" python-only

grep -E '^sc-neurocore-engine==' requirements/studio-assembly-runtime-linux-x86_64.txt \
  > "$namespace/legacy-requirement.txt"
python -m pip install --no-deps --require-hashes --only-binary=:all: \
  --target "$namespace/legacy-wheel" -r "$namespace/legacy-requirement.txt"
PYTHONPATH="$namespace/legacy-wheel:$PYTHONPATH" "$isolated" -c 'import importlib
extension = importlib.import_module("sc_neurocore_engine.sc_neurocore_engine")
decimal_clock = getattr(extension, "EI_NETWORK_DECIMAL_CLOCK", "without a decimal clock")
print("legacy engine", extension.__file__, decimal_clock)'
PYTHONPATH="$namespace/legacy-wheel:$PYTHONPATH" \
  COVERAGE_FILE="$namespace/runs/legacy/.coverage" "$isolated" -m coverage run \
  --rcfile="$COVERAGE_RCFILE" -m pytest --no-cov --noconftest -q \
  tests/test_studio_ei_network_model.py \
  -k test_public_network_and_http_agree_on_complete_decimal_steps
python "$namespace/verify_run.py" "$namespace/runs/legacy" legacy

export COVERAGE_FILE="$namespace/.coverage"
# Every data file of every run, named or parallel; a directory argument to
# combine would take only the parallel ones.
shopt -s nullglob
runs=("$namespace"/runs/*/.coverage "$namespace"/runs/*/.coverage.*)
shopt -u nullglob
(( ${#runs[@]} > 0 ))
python -m coverage combine --keep "${runs[@]}"
python -m coverage report --fail-under=100 --show-missing \
  --include=src/sc_neurocore/studio/network.py
python - "$namespace/.coverage" "$namespace/.coverage-network-statements" <<'PY'
import sys

from coverage import Coverage, CoverageData

source = "src/sc_neurocore/studio/network.py"
trace = Coverage(data_file=sys.argv[1])
trace.load()
_, statements, excluded, missing, _ = trace.analysis2(source)
if not trace.get_data().has_arcs() or not statements or excluded or missing:
    raise SystemExit("Incomplete Studio network coverage")
projection = CoverageData(basename=sys.argv[2])
projection.add_lines({source: statements})
projection.write()
PY
test -s "$GITHUB_WORKSPACE/.coverage"
python tools/coverage_inputs.py --each "$namespace/.coverage-network-statements"
COVERAGE_RCFILE=pyproject.toml COVERAGE_FILE="$GITHUB_WORKSPACE/.coverage" \
  python -m coverage combine --append --keep "$namespace/.coverage-network-statements"
