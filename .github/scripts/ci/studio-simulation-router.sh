#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hosted step: Studio simulation router exact coverage

set -eo pipefail

namespace="$RUNNER_TEMP/studio-simulation-routes"
mkdir -p "$namespace"
export COVERAGE_FILE="$namespace/.coverage"
export COVERAGE_RCFILE=tests/studio_simulation_routes.coveragerc
command -v gcc
python -m coverage run -m pytest --no-cov -q \
  --basetemp="$namespace/pytest" --junitxml="$namespace/cases.xml" \
  tests/test_studio_experiment_http.py \
  tests/test_studio_analysis_jobs.py \
  tests/test_studio_analysis_job_refusals.py \
  tests/test_studio_analysis_analysis_endpoints.py \
  tests/test_studio_endpoints_analysis_budget.py \
  tests/test_studio_model_simulate_http_contract.py \
  tests/test_studio_simulate_custody_http.py::TestCacheGuard \
  tests/test_studio_endpoints_cache.py \
  tests/test_studio_endpoints_bifurcation.py \
  tests/test_studio_endpoints_characterize.py \
  tests/test_studio_endpoints_freq.py \
  tests/test_studio_endpoints_sensitivity.py \
  tests/test_studio_endpoints_multi_simulate.py \
  tests/test_studio_endpoints_network.py \
  tests/test_studio_endpoints_codegen.py \
  tests/test_studio_trace_import.py \
  tests/test_studio_advanced_analysis.py \
  tests/test_studio_nullcline_budget.py \
  tests/test_studio_replay_notebook.py::test_the_notebook_cites_the_model_and_says_what_it_does_not_establish\
  tests/test_studio_replay_notebook.py::test_the_notebook_replays_in_a_fresh_process_without_the_authors_files\
  tests/test_studio_progress_heatmap_progress.py \
  tests/test_studio_precision_compare.py::test_precision_route_reports_missing_compiler_as_503 \
  tests/test_studio_precision_compare.py::test_precision_route_returns_contract_metadata_and_refuses_clamps
python tools/coverage_inputs.py --parallel "$COVERAGE_FILE"
python -m coverage combine
python -m coverage json -o "$namespace/coverage.json"
python -m coverage report
# Retain the router's observed statements for the cross-shard union.
python - "$namespace/.coverage" "$namespace/.coverage-router-statements" <<'PY'
import sys
from coverage import Coverage, CoverageData

source = "src/sc_neurocore/studio/api/simulation.py"
router = Coverage(data_file=sys.argv[1])
router.load()
_, statements, excluded, missing, _ = router.analysis2(source)
if not router.get_data().has_arcs() or not statements or excluded or missing:
    raise SystemExit("Incomplete Studio simulation router trace")
observed = CoverageData(basename=sys.argv[2])
observed.add_lines({source: statements})
observed.write()
PY
test -s "$GITHUB_WORKSPACE/.coverage"
python tools/coverage_inputs.py --each "$namespace/.coverage-router-statements"
COVERAGE_RCFILE=pyproject.toml COVERAGE_FILE="$GITHUB_WORKSPACE/.coverage" \
  python -m coverage combine --append --keep "$namespace/.coverage-router-statements"
