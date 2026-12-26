<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — Coverage debt register -->

# Coverage Debt

This page registers the Python source of `src/sc_neurocore` that no real test
reaches, with the reason. Three records belong together:

- [`VALIDATION.md`](https://github.com/anulum/sc-neurocore/blob/main/VALIDATION.md)
  states how many files the coverage threshold applies to and lists every
  omitted file pattern. It is generated.
- `tests/fixtures/coverage_exclusions.json` pins every inline pragma, excluded
  line pattern and omitted path. Continuous integration refuses an addition the
  owner did not license first.
- This page gives the reason for each licensed guard and for unreached code
  that is kept in an omitted file.

Production code is never removed to raise coverage. A defensive guard that no
real input reaches stays in the code with a coverage pragma, a comment naming
its invariant, a test that holds the invariant and a row on this page. Only code
that is provably useless may be removed, with the proof recorded first.

## Licensed guards

One row stands for one licensed pragma, in the order of the inventory.
`tests/test_coverage_exclusion_contract.py` compares the rows with the inventory
and checks that every named test exists. "None yet" marks a guard whose reason
is recorded but whose invariant still needs a test; those rows are open debt.

| File | Function | Why no input reaches the guard | Invariant test |
|---|---|---|---|
| `src/sc_neurocore/safety_cert/_stochastic_sweep_trial.py` | `_measure_windows` | The trace has already matched the independent reference cycle by cycle, and the reference commits each window's accumulated bits as its count. The refusal guards the module's own window indexing. | None yet |
| `src/sc_neurocore/safety_cert/_fixed_point_sweep_baseline.py` | `_require_exact_scores` | Workload words are validated to 0 to 256, so the score words hold the exact sum, and the RTL has matched the independent reference. Only a defect in the module's graph builder reaches the refusal. | None yet |
| `src/sc_neurocore/safety_cert/_dot_measurement_harness.py` | `_verify` | Every protocol fault or score mismatch ends the generated bench with `$fatal`, and the bench prints its completion marker after the last transaction. | None yet |
| `src/sc_neurocore/studio/api/common.py` | `request_validation_error_handler` | The application registers the handler for `RequestValidationError` only, and Starlette calls it for that class and its subclasses. | `tests/test_studio_model_simulate_http_contract.py::test_the_validation_handler_serves_only_request_validation_errors` |
| `src/sc_neurocore/studio/api/adaptive_precision.py` | `_execute_resolved_preset_action` | Every action of the static preset catalogue names one of the two endpoints the function runs. | `tests/test_studio_preset_routes.py::test_every_curated_preset_action_is_well_formed` |
| `src/sc_neurocore/studio/api/presets.py` | `api_preset_action_resolve` | Every action of the static preset catalogue defines a payload template. | `tests/test_studio_preset_routes.py::test_every_curated_preset_action_is_well_formed` |
| `src/sc_neurocore/studio/api/presets.py` | `api_preset_action_execute` | Every action of the static preset catalogue defines a payload template. | `tests/test_studio_preset_routes.py::test_every_curated_preset_action_is_well_formed` |
| `src/sc_neurocore/studio/api/presets.py` | `fn` | Every action of the static preset catalogue has a text identifier. | `tests/test_studio_preset_routes.py::test_every_curated_preset_action_is_well_formed` |
| `src/sc_neurocore/studio/api/presets.py` | `fn` | Every action of the static preset catalogue defines a payload template. | `tests/test_studio_preset_routes.py::test_every_curated_preset_action_is_well_formed` |
| `src/sc_neurocore/studio/api/preset_flows.py` | `_build_default_flow_plan_payload` | Every action of the static preset catalogue has a text id. | `tests/test_studio_preset_routes.py::test_every_curated_preset_action_is_well_formed` |
| `src/sc_neurocore/studio/api/preset_flows.py` | `_build_default_flow_plan_payload` | `_default_flow_actions` keeps only actions whose endpoint is one of the execute route's text keys. The catalogue test also holds every action to such an endpoint. The `continue` line below the guard carries a second pragma under the same reason. | `tests/test_studio_preset_routes.py::test_every_curated_preset_action_is_well_formed` |
| `src/sc_neurocore/studio/api/preset_flows.py` | `_build_default_flow_plan_payload` | Every action of the static preset catalogue defines a payload template. | `tests/test_studio_preset_routes.py::test_every_curated_preset_action_is_well_formed` |
| `src/sc_neurocore/studio/api/preset_flows.py` | `_execute_default_flow_with_overrides` | Every action of the static preset catalogue has a text id. | `tests/test_studio_preset_routes.py::test_every_curated_preset_action_is_well_formed` |
| `src/sc_neurocore/studio/api/preset_flows.py` | `_execute_default_flow_with_overrides` | Every action of the static preset catalogue defines a payload template. | `tests/test_studio_preset_routes.py::test_every_curated_preset_action_is_well_formed` |
| `src/sc_neurocore/studio/platform/evidence_bundle_payloads.py` | `_weight_restore_payload` | The restore evidence validator, called first, refuses every classification but training. | `tests/test_studio_evidence_bundle_weight_restore.py::test_write_studio_evidence_bundle_rejects_invalid_weight_restore` |
| `src/sc_neurocore/studio/platform/evidence_bundle_payloads.py` | `_weight_restore_payload` | The restore evidence validator, called first, refuses every status but completed. | `tests/test_studio_evidence_bundle_weight_restore.py::test_write_studio_evidence_bundle_rejects_invalid_weight_restore` |
| `src/sc_neurocore/studio/platform/evidence_bundle_payloads.py` | `_weight_restore_attach_payload` | The attach evidence validator, called first, refuses every classification but training. | `tests/test_studio_evidence_bundle_weight_restore.py::test_write_studio_evidence_bundle_rejects_invalid_weight_restore_attach` |
| `src/sc_neurocore/studio/platform/evidence_bundle_payloads.py` | `_weight_restore_attach_payload` | The attach evidence validator, called first, refuses every status but completed. | `tests/test_studio_evidence_bundle_weight_restore.py::test_write_studio_evidence_bundle_rejects_invalid_weight_restore_attach` |
| `src/sc_neurocore/studio/api/compiler.py` | `cosim_integrators_of` | The compile route calls the function only after the same lookup found the same model name in the static catalogue. | `tests/test_studio_model_cosim_refusals.py::test_a_name_outside_the_catalogue_never_reaches_the_cosim_lookup` |
| `src/sc_neurocore/studio/platform/pipeline_process.py` | `_result_mapping` | Every return statement of `run_pipeline` builds a mapping; the test runs four of its ends. The check keeps any other value out of the written evidence. | `tests/test_studio_pipeline_process.py::test_a_run_ends_in_a_mapping_written_as_the_result` |
| `src/sc_neurocore/studio/platform/preflight.py` | `_resource_limits_check` | `run_studio_preflight` builds the settings from an environment, and the builder replaces an absent or blank ceiling by its default, so neither is missing. | `tests/test_studio_preflight.py::test_a_missing_eda_ceiling_is_replaced_by_the_default` |
| `src/sc_neurocore/studio/platform/preflight.py` | `_environment_variable_for_check` | The function is asked only for the two path checks, the audit log and the job root. The identity file has a check with a text of its own. | `tests/test_studio_preflight.py::test_studio_preflight_public_remediation_is_path_and_secret_free` |
| `src/sc_neurocore/studio/platform/storage_peer.py` | `require_storage_supervisor_identity` | The kernel answers the option with an open descriptor or with an error, which `getsockopt` raises, never with a negative number. | `tests/test_studio_storage_peer.py::test_a_peer_no_descriptor_can_be_opened_for_is_refused` |
| `src/sc_neurocore/studio/platform/storage_recording_endpoint.py` | `_perform` | `StagingRequest` refuses an open without its source, and every other operation without its upload. | `tests/test_studio_storage_recording_staging.py::test_an_operation_on_an_upload_always_names_it`, `tests/test_studio_storage_recording_staging.py::test_an_open_always_declares_its_source` |
| `src/sc_neurocore/studio/platform/storage_recording_endpoint.py` | `serve_recording_stage` | The staging routes ask for an identified caller and for no role, and `StagingRequest` always names its requester. | `tests/test_studio_storage_recording_staging.py::test_recording_routes_ask_only_for_an_identified_caller` |
| `src/sc_neurocore/studio/platform/storage_recording_seed.py` | `serve_recording_seed` | The submission route asks for an identified caller and for no role, and `SeedTransferRequest` always names its requester. | `tests/test_studio_storage_recording_staging.py::test_recording_routes_ask_only_for_an_identified_caller` |
| `src/sc_neurocore/studio/platform/training_weights.py` | `materialize_training_weight_payload` | The plan's own metadata entry replaces the downloaded one before the validation, and the validator returns a copy of what it was given, so the two are equal. | `tests/test_studio_training_weight_validation_refusals.py::test_metadata_cannot_replace_the_authenticated_plan_artifact` |
| `src/sc_neurocore/studio/platform/training_weights.py` | `training_architecture_fingerprint` | `resolve_training_config` refuses an event declaration for a static dataset and returns a contract for every event dataset, so a resolved request that had one always has its contract. | `tests/test_studio_training_weight_evidence.py::test_an_event_declaration_for_a_static_dataset_has_no_fingerprint` |
| `src/sc_neurocore/studio/platform/training_weights.py` | `_verify_artifact_payload` | The only caller passes entries of a validated restore plan, and `_validate_artifact_metadata` has refused any size that is not a positive integer. | `tests/test_studio_training_weight_validation_refusals.py::test_downloaded_artifact_contracts_refuse_before_loading` |
| `src/sc_neurocore/studio/platform/training_weights.py` | `_verify_artifact_payload` | The only caller passes entries of a validated restore plan, and `_validate_artifact_metadata` has refused any text that is not a SHA-256 digest. | `tests/test_studio_training_weight_validation_refusals.py::test_downloaded_artifact_contracts_refuse_before_loading` |
| `src/sc_neurocore/studio/platform/training_weights.py` | `_required_artifact_dict` | Every caller passes a validated plan or validated metadata, and `_validate_artifact_metadata` has refused an entry that is not an object. | `tests/test_studio_training_weight_validation_refusals.py::test_invalid_artifact_shape_is_a_public_plan_refusal`, `tests/test_studio_training_weight_checkpoint.py::test_a_restore_plan_is_refused_at_the_validator_for_an_entry_that_is_no_object` |
| `src/sc_neurocore/studio/platform/recording_uploads.py` | `append` | The blocking local staging file stores at least one byte of a non-empty write or raises. | `tests/test_studio_recording_uploads_custody.py::test_the_staging_file_is_a_blocking_regular_file_that_stores_each_write` |
| `src/sc_neurocore/studio/_training_job.py` | `_accumulate_spike_counts` | Every pass through the network runs every layer, and the counts are read after a pass, so each layer has a raster. | `tests/test_studio_training_job.py::test_every_epoch_reports_a_rate_for_every_spiking_layer` |
| `src/sc_neurocore/studio/_training_events.py` | `_event_from_platform_record` | The only caller passes a terminal status, and every terminal status maps to a terminal event before the fallback. | `tests/test_studio_training_events.py::test_every_terminal_record_streams_its_terminal_event` |
| `src/sc_neurocore/studio/_training_stream.py` | `_stream_metrics` | An unknown job returns and a job without a local proxy continues before the check, and a present job always subscribes to a queue. | `tests/test_studio_training_events.py::test_a_live_record_without_its_proxy_job_streams_heartbeats`, `tests/test_studio_training_events.py::test_an_in_process_job_streams_to_completion_and_an_unknown_job_is_not_found` |
| `src/sc_neurocore/studio/model_scan.py` | `_build_model_scan_manifest` | The only caller passes the public form of scan entries, which is always a mapping. | `tests/test_studio_model_scan.py::test_every_scan_entry_is_a_mapping_counted_under_its_text_pattern` |
| `src/sc_neurocore/studio/model_scan.py` | `_build_model_scan_manifest` | The scan builds every entry's pattern as text. | `tests/test_studio_model_scan.py::test_every_scan_entry_is_a_mapping_counted_under_its_text_pattern` |
| `src/sc_neurocore/studio/platform/evidence_bundle.py` | `_bundle_summary` | The module builds every bundle entry with a literal text type. | `tests/test_studio_evidence_bundle_write.py::test_write_studio_evidence_bundle_copies_project_job_audit_and_replay` |
| `src/sc_neurocore/studio/platform/storage_spool_staging.py` | `_write_recording_seed` | A write to a regular file stores at least one byte or raises. | `tests/test_studio_storage_seed_write_refusals.py::test_staging_copies_a_received_recording_byte_for_byte` |
| `src/sc_neurocore/studio/trace_projection.py` | `display_sample_indices` | The bucket count stays below half the step count, so every bucket is wider than two steps. | `tests/test_studio_trace_projection.py::TestDisplaySampleIndices::test_no_budget_leaves_a_bucket_empty` |
| `src/sc_neurocore/studio/platform/storage_seed_files.py` | `receive_storage_seed_files` | The staging file is a buffered binary stream on a regular file, whose write stores every byte or raises. The refusal line below the guard carries a second pragma under the same reason. | `tests/test_studio_storage_seed_write_refusals.py::test_receipt_stages_every_frame_whole_through_a_buffered_binary_stream` |
| `src/sc_neurocore/studio/_training_control.py` | `_stop_training` | The ledger refuses a cancellation only for a job of unknown state, and such a job can change to nothing but an end. A job never changes its kind. | `tests/test_studio_training_stop_isolated.py::test_only_a_job_of_unknown_state_refuses_a_cancellation` |
| `src/sc_neurocore/studio/api/training_weights.py` | `api_studio_training_weight_restore` | The status comes from the job's record, whose state is one of a closed list, and each state has a name in the training status. | `tests/test_studio_training_control.py::test_every_recorded_state_has_a_training_status` |
| `src/sc_neurocore/studio/api/training_weights.py` | `api_studio_training_weight_restore_attach` | Each refusal that the attach function returns is answered above the check. | `tests/test_studio_training_weight_route_failures.py::test_every_refusal_of_an_attach_has_an_answer_of_its_own` |
| `src/sc_neurocore/studio/api/training_weights.py` | `api_studio_training_weight_restore_attach_live` | Each refusal that the live attach function returns is answered above the check. | `tests/test_studio_training_weight_route_failures.py::test_every_refusal_of_an_attach_has_an_answer_of_its_own` |
| `src/sc_neurocore/studio/model_introspection.py` | `_model_field_specs` | Every registered model is a Python class, whose constructor signature can be read. | `tests/test_studio_model_introspection_fallback.py::test_every_registered_plain_class_takes_only_numbers` |
| `src/sc_neurocore/studio/model_introspection.py` | `_model_field_specs` | No registered plain class collects free arguments, and the signature of a class leaves `self` out. | `tests/test_studio_model_introspection_fallback.py::test_every_registered_plain_class_takes_only_numbers` |
| `src/sc_neurocore/studio/model_introspection.py` | `_model_field_specs` | Every constructor argument of a registered plain class has a number for its default. | `tests/test_studio_model_introspection_fallback.py::test_every_registered_plain_class_takes_only_numbers` |
| `src/sc_neurocore/studio/model_introspection.py` | `_fixed_step_attribute` | Every step that a registered model fixes on its class is finite and positive. | `tests/test_studio_model_introspection_fallback.py::test_every_step_fixed_on_a_registered_class_is_positive` |
| `src/sc_neurocore/hub/bundle.py` | `build_model_zoo_index` | The index makes its own plugin registry, and a registry lists exactly the names under which it holds a plugin. | `tests/test_hub_bundle.py::test_index_lists_every_builtin_plugin` |
| `src/sc_neurocore/studio/api/export.py` | `ws_progress` | The progress handler catches the disconnect itself where it reads the request, sends a frame and closes the socket. | `tests/test_studio_progress_peer_disconnects.py::test_a_peer_that_leaves_before_its_request_ends_the_handler_quietly`, `tests/test_studio_progress_peer_disconnects.py::test_a_peer_that_leaves_during_an_answer_ends_the_handler_quietly` |
| `src/sc_neurocore/nir_bridge/parser.py` | `_topological_sort` | Every loop of the graph is opened before the sort, and what is left without a loop gives each node a place. Both steps read one copy of the graph, in which each name was replaced by a number once, so neither another thread nor the way in which names compare changes anything between them. | `tests/test_nir_bridge/test_graph_execution.py::test_every_graph_gets_an_order_that_follows_its_edges`, `tests/test_nir_bridge/test_graph_execution.py::test_a_loop_is_opened_at_its_own_edge_and_not_at_an_equal_one`, `tests/test_nir_bridge/test_graph_execution.py::test_an_edge_added_during_the_first_use_does_not_spoil_the_order` |

The inventory also pins older pragmas that predate these licences. They keep
their recorded place there and are not listed here.

## Guards the Studio page does not reach

The coverage check of `studio/frontend` refuses a coverage pragma in changed
source, so a guard there carries none. A row names a guard that no state of the
page reaches. Direct tests run both of its sides, and the invariant tests show
why the page never needs it.

| File | Function | Why no input reaches the guard | Invariant test |
|---|---|---|---|
| `studio/frontend/src/modelShortName.ts` | `modelLabel` | The model browser makes its labels and its rows from the same list of models, and `shortModelLabels` gives every name of its list a label. | `studio/frontend/src/modelShortName.test.ts`: "gives every name of its list a label"; `studio/frontend/src/components/ModelBrowser.integration.test.tsx`: "lists every model of the service with its contract, its source and a button that says its name" |

## Unreached code kept in omitted files

A file that is still outside the coverage threshold may hold code that no real
input reaches. Such code is kept and listed here, and needs a licensed pragma
before its file is measured. None is listed at present; the omitted files have not
all been examined.

## Code removed as provably useless

Rows under `studio/frontend` name the TypeScript source of the Studio.

| File | Function | Removed code | Proof |
|---|---|---|---|
| `src/sc_neurocore/studio/model_introspection.py` | `_classify_fields` | The second branch for known state variables, `elif name in _KNOWN_STATE_VARS` | The first condition of the same chain is `name in _KNOWN_STATE_VARS or ...`, so it takes every name the branch could take. The name is a local string and the set never changes. On all 185 registered models and 2,652 constructed field names, the classifier with the branch and the one without it gave the same result, and the branch ran 0 times. |
| `studio/frontend/src/analysisJobRecordValidation.ts` | `validateAnalysisJobReceipt` | The arm for `job_id_mismatch` | The arm gave the text `analysis_job_receipt_job_id_mismatch`. The general form, `analysis_job_receipt_` followed by the job error, gives the same text for the same error. |
| `studio/frontend/src/viewDescriptions.ts` | `describeSensitivity` | `?? 0` on an elasticity | The list is filtered to rows whose elasticity is not null in the statement before. |
| `studio/frontend/src/viewDescriptions.ts` | `describeFrequency` | `?? null` on a frequency and `?? 0` on a measured gain | The index runs below the length of the frequency list it reads, and a measured point carries its own gain. |
| `studio/frontend/src/viewDescriptions.ts` | `describeIsi` | `?? -Infinity` and `?? 0` on the busiest bin | The bin's index is 0 or one the same loop has already visited in the same list, and the count is read only when the list holds an interval. |
| `studio/frontend/src/analysisJobSession.ts` | `createAnalysisJobSession` | The closed check inside `apply` | Each call of `apply` directly follows a check of the generation or of the disposal, with no wait between them, and a disposal advances the generation. |
