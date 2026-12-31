#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hosted step: Studio Python-only wheel model clocks

set -eo pipefail

namespace=$(mktemp -d "$RUNNER_TEMP/studio-wheel-clock.XXXXXXXX")
STUDIO_CLOCK_COVERAGE_DIR="$namespace" python -m pytest --no-cov -q studio/hosted/test_wheel_clock.py
test -s "$GITHUB_WORKSPACE/.coverage"
python tools/coverage_inputs.py --parallel "$namespace/.coverage"
COVERAGE_FILE="$GITHUB_WORKSPACE/.coverage" python -m coverage combine \
  --rcfile=tests/studio_distribution.coveragerc --append --keep "$namespace"
# Measure the module entry point in a real replay process as well as its library API.
export PYTHONPATH="$GITHUB_WORKSPACE/src${PYTHONPATH:+:$PYTHONPATH}"
python - <<'PY' > "$namespace/run.json"
import json
from sc_neurocore.studio.replay_pack import build_replay_pack
print(json.dumps(build_replay_pack({
    "name": "SCLapicqueLIFNeuron", "dt": 0.25, "duration": 60.0,
    "current": 1.5, "protocol": "ramp",
}), allow_nan=False))
PY
COVERAGE_FILE="$GITHUB_WORKSPACE/.coverage" python -m coverage run \
  --rcfile=tests/studio_distribution.coveragerc --append \
  --include='src/sc_neurocore/studio/replay_pack.py' \
  -m sc_neurocore.studio.replay_pack "$namespace/run.json" --json > "$namespace/result.json"
python -c 'import json, sys; assert json.load(sys.stdin)["verdict"] == "match"' < "$namespace/result.json"
# Keep the branch run separate from the statement union above.
export COVERAGE_RCFILE="$GITHUB_WORKSPACE/tests/studio_model_contract.coveragerc"
export COVERAGE_FILE="$namespace/branches/.coverage"
python -m coverage run --parallel-mode -m pytest --no-cov -q \
  tests/test_studio_clock_contract.py \
  tests/test_studio_model_run_contract_routes.py \
  tests/test_studio_model_simulate_contract.py::TestParameterContracts \
  tests/test_studio_model_simulate_contract.py::TestSuccessfulRuns::test_valid_nondefault_adaptive_threshold_run_matches_reference_loop\
  tests/test_studio_model_simulate_contract.py::TestRejectedRequests \
  tests/test_studio_clock_experiments.py::test_entropy_backed_model_needs_a_seed_for_replay \
  tests/test_studio_clock_experiments.py::test_direct_runs_reject_invalid_step_budgets_before_sampling \
  tests/test_studio_experiment_spec.py::TestRandomnessContract::test_seeded_model_replay_uses_the_request_or_default_seed\
  tests/test_studio_macro_step_clock.py \
  tests/test_studio_constructor_buffer_budget.py \
  tests/test_studio_fallback_paths.py \
  tests/test_studio_clock_model_runtime.py::test_native_seconds_survive_batch_fallback \
  'tests/test_studio_native_clocks.py::test_selected_clock_matches_the_unbound_model_run[ThresholdLinearRateNeuron]'
python tools/coverage_inputs.py --parallel "$COVERAGE_FILE"
python -m coverage combine "$namespace/branches"
python -m coverage report
python -m coverage json -o "$namespace/contract.json"
python - "$namespace/contract.json" <<'PY'
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import sys

from sc_neurocore.neurons.model_registry import MODEL_MODULES

source = "src/sc_neurocore/studio/model_run_contract.py"
report = json.loads(Path(sys.argv[1]).read_text())
row = report["files"][source]
# Catalogue classes expose self. The adaptive threshold reference loop
# also inspects a live instance, where Python already bound the receiver.
reviewed = "a6385a4f82af292119abe919cdbc84a8f978747475e3c996b1288e85fd3dd4e6"
if hashlib.sha256(Path(source).read_bytes()).hexdigest() != reviewed:
    raise SystemExit("Review model drive receiver coverage against the changed source")
if row["excluded_lines"] or row["missing_lines"] or row["summary"]["covered_lines"] != 377:
    raise SystemExit("Model input coverage requires every statement without exclusions")
if (
    not report["meta"]["branch_coverage"]
    or row["missing_branches"]
    or row["summary"]["covered_branches"] != 134
    or row["summary"]["num_branches"] != 134
):
    raise SystemExit(f"Model input coverage requires all 134 branches: {row['missing_branches']}")

# Inspect outside coverage so catalogue traversal cannot credit test hits.
if not MODEL_MODULES:
    raise SystemExit("The model catalogue is empty")
for name, module in MODEL_MODULES.items():
    cls = getattr(importlib.import_module(f"sc_neurocore.neurons.models.{module}"), name)
    if next(iter(inspect.signature(cls.step).parameters), None) != "self":
        raise SystemExit(f"Review the catalogue drive signature and exercise {name} directly")
PY
