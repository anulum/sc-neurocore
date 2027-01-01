#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hosted step: Studio evidence and recording raw branch coverage

set -eo pipefail

namespace="$RUNNER_TEMP/studio-raw-branches"
export TMPDIR="$RUNNER_TEMP"
export COVERAGE_RCFILE="$GITHUB_WORKSPACE/tests/studio_raw_branches.coveragerc"
platform=src/sc_neurocore/studio/platform
measure_studio_tests() {
  local producer="$namespace/$1"
  shift
  mkdir -p "$producer"
  COVERAGE_FILE="$producer/.coverage" python -m coverage run -m pytest --no-cov -q \
    --basetemp="$producer/pytest" --junitxml="$producer/cases.xml" "$@"
  python tools/coverage_inputs.py --parallel "$producer/.coverage"
}

export STUDIO_BRANCH_SOURCES="$platform/evidence_bundle_payloads.py"
measure_studio_tests evidence \
  tests/test_studio_evidence_bundle_{artifact_custody,chain,model_scan,rejections}.py \
  tests/test_studio_evidence_bundle_{routes,weight_restore,write}.py \
  tests/test_studio_evidence_record_refusals.py
export COVERAGE_FILE="$namespace/.coverage"
python -m coverage combine "$namespace/evidence"
python -m coverage json -o "$namespace/evidence.json"
python tools/coverage_exception_gate.py --coverage-json "$namespace/evidence.json" \
  --branch-source "$platform/evidence_bundle_payloads.py"

export STUDIO_BRANCH_SOURCES="$platform/storage_recording_endpoint.py,$platform/storage_recording_seed.py"
measure_studio_tests staging tests/test_studio_storage_recording_staging.py
measure_studio_tests isolated tests/test_studio_recordings_isolated.py
python -m coverage combine "$namespace/staging" "$namespace/isolated"
python -m coverage json -o "$namespace/recording.json"
python tools/coverage_exception_gate.py --coverage-json "$namespace/recording.json" \
  --branch-source "$platform/storage_recording_endpoint.py" \
  --branch-source "$platform/storage_recording_seed.py"

export STUDIO_BRANCH_SOURCES="$platform/training_checkpoint.py"
measure_studio_tests checkpoint tests/test_studio_training_checkpoint.py
python -m coverage combine "$namespace/checkpoint"
python -m coverage json -o "$namespace/checkpoint.json"
python tools/coverage_exception_gate.py --coverage-json "$namespace/checkpoint.json" \
  --branch-source "$platform/training_checkpoint.py"
