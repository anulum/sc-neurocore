#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hosted step: Candidate jobs and storage custody exact coverage

set -eo pipefail

namespace="$RUNNER_TEMP/studio-candidate-jobs"
mkdir -p "$namespace"/{config,data,state,cache}
# The real isolated launcher adds Unix socket names below TMPDIR.
# Keep this prefix short; every fixture owns and removes its subdirectory.
export TMPDIR="$RUNNER_TEMP"
export XDG_CONFIG_HOME="$namespace/config" XDG_DATA_HOME="$namespace/data"
export XDG_STATE_HOME="$namespace/state" XDG_CACHE_HOME="$namespace/cache"
python -m coverage run -m pytest --no-cov -q \
  tests/test_studio_candidate_job_contract.py \
  tests/test_studio_candidate_catalogue.py \
  tests/test_studio_candidate_job_tasks.py \
  tests/test_studio_candidate_jobs.py \
  tests/test_studio_candidate_jobs_recovery.py \
  tests/test_studio_candidate_jobs_isolated.py \
  tests/test_studio_candidate_package.py \
  tests/test_studio_candidate_package_refusals.py \
  tests/test_studio_candidate_run.py \
  tests/test_studio_candidate_run_refusals.py \
  tests/test_studio_candidate_units.py::test_stochastic_threshold_expressions_are_checked \
  tests/test_studio_candidate_api_refusals.py \
  tests/test_studio_candidate_diff_refusals.py \
  tests/test_studio_full_job_queue.py \
  tests/test_studio_storage_named_tasks.py \
  tests/test_studio_storage_named_admission.py \
  tests/test_studio_storage_artifact_read.py \
  tests/test_studio_storage_artifact_client.py \
  tests/test_studio_storage_cancel.py \
  tests/test_studio_storage_isolated_jobs.py \
  tests/test_studio_storage_query.py \
  tests/test_studio_storage_query_client.py \
  tests/test_studio_storage_query_pages.py \
  tests/test_studio_storage_query_protocol.py \
  tests/test_studio_storage_record.py \
  tests/test_studio_storage_record_client.py \
  tests/test_studio_job_status_authz.py \
  tests/test_studio_requested_jobs_isolated.py \
  tests/test_studio_recordings.py \
  tests/test_studio_recordings_isolated.py \
  tests/test_studio_project_dataset_export.py \
  tests/test_studio_event_recording_bridge.py
python tools/coverage_inputs.py --parallel "$COVERAGE_FILE"
python -m coverage combine --keep "$namespace"
python -m coverage report --show-missing
