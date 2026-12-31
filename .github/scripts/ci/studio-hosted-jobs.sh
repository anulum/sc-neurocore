#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hosted step: Studio hosted job API and worker exact coverage

set -eo pipefail

namespace="$RUNNER_TEMP/studio-hosted-jobs"
mkdir -p "$namespace/native"
export TMPDIR="$RUNNER_TEMP"
python -m coverage --version > "$namespace/toolchain.txt"
native_status=0
COVERAGE_FILE="$namespace/native/.coverage" \
  timeout --kill-after=15 420 python -m coverage run -m pytest --no-cov -q \
  --basetemp="$namespace/native-pytest" --junitxml="$namespace/native.xml" \
  tests/test_studio_host_jobs.py \
  tests/test_studio_host_jobs_admission.py \
  tests/test_studio_host_job_tasks.py \
  tests/test_studio_host_jobs_schema.py \
  studio/hosted/test_operator_jobs.py \
  tests/test_studio_analysis_parameter_admission.py::test_unusable_analysis_trial_is_refused_before_it_allocates_a_job\
  || native_status=$?
python_status=0
timeout --kill-after=15 120 python -m pytest --no-cov -q \
  --basetemp="$namespace/python-only" --junitxml="$namespace/python-only.xml" \
  studio/hosted/test_host_jobs_python_only.py || python_status=$?
printf 'native=%s\npython-only=%s\n' "$native_status" "$python_status" > "$namespace/test-exits.txt"
if (( native_status != 0 )); then exit "$native_status"; fi
if (( python_status != 0 )); then exit "$python_status"; fi
mapfile -d '' -t python_traces < <(
  find "$namespace/python-only" -maxdepth 2 -type f -name '.coverage.*' -print0
)
(( ${#python_traces[@]} > 0 ))
export COVERAGE_FILE="$namespace/.coverage"
python tools/coverage_inputs.py --parallel "$namespace/native/.coverage" --group "${python_traces[@]}"
python -m coverage combine --keep "$namespace/native" "${python_traces[@]}"
python -m coverage json -o "$namespace/coverage.json"
python -m coverage report --show-missing
# The aggregate collects statements. Carry over observed lines from
# the verified branch profile, including Python-only route discovery.
python - "$namespace/.coverage" "$namespace/.coverage-host-jobs-statements" <<'PY'
import sys
from coverage import CoverageData

branch_trace = CoverageData(basename=sys.argv[1])
branch_trace.read()
if not branch_trace.has_arcs():
    raise SystemExit("Missing Studio hosted job branch trace")
observed = {}
for module in ("host_jobs.py", "host_jobs_schema.py", "host_job_tasks.py"):
    source = "src/sc_neurocore/studio/api/" + module
    lines = branch_trace.lines(source)
    if not lines:
        raise SystemExit(f"Missing verified Studio branch trace for {source}")
    observed[source] = lines
statement_trace = CoverageData(basename=sys.argv[2])
statement_trace.add_lines(observed)
statement_trace.write()
PY
test -s "$GITHUB_WORKSPACE/.coverage"
python tools/coverage_inputs.py --each "$namespace/.coverage-host-jobs-statements"
COVERAGE_RCFILE=pyproject.toml COVERAGE_FILE="$GITHUB_WORKSPACE/.coverage" \
  python -m coverage combine --append --keep "$namespace/.coverage-host-jobs-statements"
