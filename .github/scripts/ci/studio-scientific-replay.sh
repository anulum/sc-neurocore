#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hosted step: Studio scientific replay coverage

set -eo pipefail

namespace="$RUNNER_TEMP/studio-scientific-replay"
mkdir -p "$namespace"
export COVERAGE_RCFILE="$GITHUB_WORKSPACE/tests/studio_scientific_replay.coveragerc"
export COVERAGE_FILE="$namespace/.coverage"
python -m coverage run -m pytest --no-cov -q --basetemp="$namespace/pytest" \
  --junitxml="$namespace/cases.xml" \
  tests/test_studio_analysis_jobs.py \
  tests/test_studio_analysis_job_refusals.py \
  tests/test_studio_analysis_parameter_admission.py \
  tests/test_studio_analysis_simulation_protocols.py \
  tests/test_studio_analysis_firing_classifier.py::test_sinusoidal_catalogue_bursts_report_relative_variability_and_physical_gaps\
  tests/test_studio_analysis_firing_classifier.py::test_classify_observed_catalogue_runs \
  tests/test_studio_analysis_firing_classifier.py::test_a_live_graph_raster_with_coincident_events_has_no_zero_length_burst\
  tests/test_studio_endpoints_bifurcation.py \
  tests/test_studio_endpoints_characterize.py \
  tests/test_studio_endpoints_freq.py \
  tests/test_studio_endpoints_sensitivity.py \
  tests/test_studio_sweep_span_refusals.py \
  tests/test_studio_workspace_project_identity.py \
  tests/test_studio_endpoints_analysis_budget.py \
  tests/test_studio_analysis_timestep.py \
  tests/test_studio_analysis_costs.py \
  tests/test_studio_analysis_scan_costs.py \
  tests/test_studio_analysis_budget_types.py \
  tests/test_studio_analysis_budget_enforcement.py \
  tests/test_studio_nullcline_budget.py \
  tests/test_studio_experiment_http.py \
  tests/test_equation_text.py \
  tests/test_studio_endpoints_codegen.py \
  tests/test_equation_names.py \
  tests/test_studio_constructor_buffer_budget.py \
  tests/test_studio_experiment_spec.py::TestEffectiveConfiguration::test_json_model_schema_is_bound_in_a_descriptor_free_installation\
  tests/test_studio_model_run_contract_routes.py \
  tests/test_studio_catalogue_drive_defaults.py \
  tests/test_studio_app_templates_endpoints.py::TestTemplatesEndpoints::test_list_templates \
  tests/test_studio_app_templates_endpoints.py::TestTemplatesEndpoints::test_get_template \
  tests/test_studio_app_templates_endpoints.py::TestTemplatesEndpoints::test_get_nonexistent_template \
  tests/test_studio_benchmark_contribution.py::test_api_schema_endpoint_advertises_consent_and_privacy \
  tests/test_studio_benchmark_contribution.py::test_api_contribute_and_databank \
  tests/test_studio_catalogue_query.py::TestRoute \
  tests/test_studio_dcls.py::test_api_dcls_benchmark_endpoint \
  tests/test_studio_dcls.py::test_api_dcls_info_endpoint \
  tests/test_studio_dcls.py::test_api_dcls_evaluate_endpoint \
  tests/test_studio_dcls.py::test_api_dcls_evaluate_rejects_mismatched_vectors \
  tests/test_studio_dcls_requests.py \
  tests/test_studio_endpoints_models.py::TestModelEndpoints::test_model_detail \
  tests/test_studio_endpoints_models.py::TestModelEndpoints::test_model_detail_not_found \
  tests/test_studio_jobs_refusals.py::test_catalogue_job_http_preserves_real_queue_refusal \
  tests/test_studio_model_capabilities.py::TestRoute \
  tests/test_studio_model_catalogue_documentation.py::test_api_model_doc_endpoint \
  tests/test_studio_model_catalogue_http_api.py::test_api_models_facets_endpoint \
  tests/test_studio_model_documentation_availability.py::test_no_pages_installed_is_a_distribution_state_and_the_route_says_503\
  tests/test_studio_model_documentation_availability.py::test_a_model_without_a_page_is_still_just_that_and_the_route_says_404\
  tests/test_studio_model_documentation_availability.py::test_a_damaged_descriptor_is_a_fault_and_not_a_missing_page\
  tests/test_studio_experiment_request_fields.py \
  tests/test_studio_event_detection.py \
  tests/test_studio_macro_step_clock.py \
  tests/test_studio_model_simulate_contract.py::TestParameterContracts \
  tests/test_studio_model_simulate_contract.py::TestRejectedRequests \
  tests/test_studio_experiment_spec.py::TestEffectiveConfiguration::test_protocol_typo_and_malformed_equations_are_rejected\
  tests/test_studio_experiment_spec.py::TestEffectiveConfiguration::test_held_state_event_reset_is_retained_in_the_experiment_and_raw_result\
  tests/test_studio_experiment_spec.py::TestEffectiveConfiguration::test_catalogue_parameter_shape_is_validated_before_execution\
  tests/test_studio_experiment_spec.py::TestEffectiveConfiguration::test_decimal_grid_respects_the_exact_execution_limit\
  tests/test_studio_experiment_spec.py::TestEffectiveConfiguration::test_python_experiments_keep_accepted_boolean_current_values\
  tests/test_studio_replay_pack_cli.py::test_cli_preserves_v2_step_count_and_replays_new_decimal_grid \
  tests/test_studio_progress_heatmap_progress.py \
  tests/test_studio_progress_kernel_refusals.py \
  tests/test_studio_progress_security.py \
  tests/test_studio_progress_scan_progress.py \
  tests/test_studio_model_scan_budget.py \
  tests/test_studio_progress_web_socket_endpoint.py \
  tests/test_studio_rust_integration_batch_simulate.py::TestRustBatchSimulate::test_model_simulation_refuses_nonfinite_native_voltage\
  tests/test_studio_rust_integration_batch_simulate.py::TestRustBatchSimulate::test_native_allocation_refusal_does_not_fall_back_to_python\
  tests/test_studio_model_simulate_contract.py::TestNumericalFailure::test_final_snapshot_rejects_nonfinite_cable_state_above_trace_budget\
  tests/test_studio_rust_integration_batch_simulate.py::TestRustBatchSimulate::test_catalogue_graded_models_retain_state_without_synthetic_spikes\
  tests/test_studio_rust_integration_batch_simulate.py::TestRustBatchSimulate::test_catalogue_discrete_run_uses_python_when_engine_is_absent\
  tests/test_studio_model_simulate_contract.py::TestSuccessfulRuns::test_bounded_catalogue_run_preserves_its_complete_step_contract\
  tests/test_studio_rust_integration_batch_simulate.py::TestRustBatchSimulate::test_catalogue_step_cap_survives_an_overflowing_ratio_with_native_execution\
  tests/test_studio_rust_integration_batch_simulate.py::TestRustBatchSimulate::test_constructor_contract_reads_integral_and_fractional_native_defaults\
  tests/test_studio_rust_integration_batch_simulate.py::TestRustBatchSimulate::test_constructor_contract_keeps_the_native_graph_handle_private\
  tests/test_studio_rust_integration_batch_simulate.py::TestRustBatchSimulate::test_constructor_contract_preserves_native_retinal_polarity\
  tests/test_studio_simulation_simulate_basic.py \
  tests/test_studio_simulation_simulate_edge_cases.py \
  tests/test_studio_precision_compare.py::test_precision_comparison_refuses_an_unknown_drive \
  tests/test_studio_endpoints_fi_curve.py \
  tests/test_studio_endpoints_analysis_metadata.py \
  tests/test_studio_endpoints_multi_simulate.py \
  tests/test_studio_workspace_revisions.py \
  tests/test_studio_model_simulate_contract.py::TestSuccessfulRuns::test_valid_nondefault_adaptive_threshold_run_matches_reference_loop\
  tests/test_studio_model_compile_formats.py \
  tests/test_studio_evidence_bundle_routes.py::test_project_bundle_preserves_the_selected_save \
  tests/test_studio_clock_experiments.py::test_invalid_step_budget_is_never_a_job_recommendation \
  tests/test_studio_fallback_paths.py
python tools/coverage_inputs.py --parallel "$COVERAGE_FILE"
python -m coverage combine
python -m coverage json -o "$namespace/coverage.json"
python - "$namespace/coverage.json" "$namespace/.coverage" "$namespace/.coverage-scientific-statements" <<'PY'
import json
import sys
from pathlib import Path

from coverage import Coverage, CoverageData

report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
root = "src/sc_neurocore/studio/"
floors = {
    root + "api/analysis_guards.py": ((190, 190), (42, 42)),
    root + "api/analysis_jobs.py": ((133, 133), (38, 38)),
    root + "api/catalogue.py": ((135, 135), (14, 14)),
    root + "api/host_jobs.py": ((40, 63), (2, 8)),
    root + "api/schemas.py": ((401, 401), (20, 20)),
    root + "api/simulation.py": ((227, 235), (14, 14)),
    root + "characterize.py": ((135, 135), (24, 24)),
    root + "constructor_buffer_budget.py": ((6, 6), (0, 0)),
    root + "experiment_spec.py": ((386, 386), (80, 80)),
    root + "platform/analysis_limits.py": ((128, 128), (34, 34)),
    root + "progress.py": ((352, 352), (86, 86)),
    root + "model_run_contract.py": ((377, 377), (134, 134)),
    root + "model_simulate.py": ((144, 144), (36, 36)),
    root + "firing_pattern.py": ((43, 43), (18, 18)),
    root + "simulation.py": ((143, 143), (48, 48)),
}
if not report["meta"]["branch_coverage"] or report["files"].keys() != floors.keys():
    raise SystemExit("Scientific replay coverage must include every declared file and its branches.")
failures = []
for path, (statements, branches) in floors.items():
    summary = report["files"][path]["summary"]
    if summary["excluded_lines"]:
        failures.append(f"{path}: scientific replay coverage excludes source lines")
    for label, count, total, floor in (
        ("statements", "covered_lines", "num_statements", statements),
        ("branches", "covered_branches", "num_branches", branches),
    ):
        covered, available = summary[count], summary[total]
        denominator_present = (available > 0) == (floor[1] > 0)
        if not denominator_present or covered * floor[1] < floor[0] * available:
            failures.append(f"{path}: {label} {covered}/{available} fell below {floor[0]}/{floor[1]}")
        print(f"{path}: {covered}/{available} {label}")
if failures:
    raise SystemExit("\n".join(failures))

branch_trace = Coverage(data_file=sys.argv[2])
branch_trace.load()
if not branch_trace.get_data().has_arcs():
    raise SystemExit("Missing scientific replay branch trace")
admitted = (
    "api/analysis_guards.py",
    "api/analysis_jobs.py",
    "api/catalogue.py",
    "api/schemas.py",
    "characterize.py",
    "constructor_buffer_budget.py",
    "experiment_spec.py",
    "firing_pattern.py",
    "model_run_contract.py",
    "model_simulate.py",
    "platform/analysis_limits.py",
    "progress.py",
    "simulation.py",
)
executed = {}
for module in admitted:
    path = root + module
    record = report["files"][path]
    # Normalise multi-line statements in the recorded branch trace.
    _, statements, excluded, missing, _ = branch_trace.analysis2(path)
    if excluded or missing or record["summary"]["missing_branches"]:
        raise SystemExit(f"Scientific replay is incomplete for {path}")
    if not statements or set(statements) != set(record["executed_lines"]):
        raise SystemExit(f"Scientific replay statement trace does not match the report for {path}")
    executed[path] = statements
statement_trace = CoverageData(basename=sys.argv[3])
statement_trace.add_lines(executed)
statement_trace.write()
PY
test -s "$GITHUB_WORKSPACE/.coverage"
python tools/coverage_inputs.py --each "$namespace/.coverage-scientific-statements"
COVERAGE_RCFILE=pyproject.toml COVERAGE_FILE="$GITHUB_WORKSPACE/.coverage" \
  python -m coverage combine --append --keep "$namespace/.coverage-scientific-statements"
