// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — what the service means by the code it refuses a request with

/**
 * Many refusals of the service are a code alone, such as `invalid_browser_login`.
 * Programs read it, and `StudioRequestError.detail` keeps it for them; the page
 * once showed it to people as it was.
 */

const SESSION_ENDED = "Your session has ended. Sign in again.";
const NO_SUCH_JOB = "The service has no such job of yours. It may have been removed since the list was read.";
const FILE_GONE = "The file of this job is gone from the service, or is not the one that the job recorded.";

const REFUSALS: ReadonlyMap<string, string> = new Map(Object.entries({
  // Who asks, and what they may do.
  missing_principal: "Sign in to do this.",
  invalid_browser_login: "The user name or the password is wrong, or the account is not active.",
  browser_login_throttled: "Too many sign-ins have failed.",
  browser_session_capacity: "All browser sessions are in use.",
  // A session that ended is named by the store of accounts or, without one, by the store of sessions.
  invalid_identity_token: SESSION_ENDED,
  invalid_browser_session: SESSION_ENDED,
  missing_admin_role: "Only an administrator of this service may do this.",
  missing_required_role: "Your account lacks a role that this needs. Ask an administrator of the service.",
  request_origin_refused: "The service takes requests only from the pages it was set up for, and the address of this page is not among them. Whoever runs the service can add it.",

  // The accounts.
  identity_store_unavailable: "This service keeps no accounts.",
  identity_store_unhealthy: "The service cannot read its accounts.",
  identity_store_busy: "Another change of the accounts is still being written. Try again.",
  identity_browser_user_not_found: "The service has no such browser user.",
  identity_service_account_not_found: "The service has no such service account.",

  // The audit log. An action may be done before its record fails, so this does not say that nothing was done.
  audit_append_failed: "The service could not write to its audit log, so it does not confirm this request.",
  audit_export_unavailable: "This service keeps no audit log that can be exported.",
  audit_export_failed: "The service cannot read its audit log.",
  audit_quarantine_export_failed: "The service cannot read the quarantined records of its audit log.",

  // An archive of quarantined records, and its manifest.
  archive_not_json: "The archive holds a value that JSON does not have.",
  archive_schema_unsupported: "The archive has a format that this service does not read.",
  archive_id_invalid: "The archive does not say which one it is.",
  archive_timestamp_invalid: "The archive does not say when it was made.",
  archive_export_missing: "The archive holds no export of the audit log.",
  archive_summary_missing: "The archive has no summary.",
  archive_summary_mismatch: "The summary of the archive does not fit its records.",
  export_not_json: "The export in the archive holds a value that JSON does not have.",
  export_schema_unsupported: "The export in the archive has a format that this service does not read.",
  export_events_invalid: "The export in the archive has no list of records.",
  export_event_count_mismatch: "The export in the archive holds another number of records than it says.",
  export_retained_count_invalid: "The export in the archive does not say how many records the audit log held, or says fewer than the archive holds.",
  export_truncated_invalid: "The export in the archive does not say whether records were left out.",
  export_quarantine_reason_invalid: "The export in the archive gives a reason for the quarantine that cannot be read.",
  export_event_invalid: "The export in the archive holds a record that does not say why it was quarantined.",
  manifest_not_json: "The manifest holds a value that JSON does not have.",
  manifest_schema_unsupported: "The manifest has a format that this service does not read.",
  manifest_archive_id_mismatch: "The manifest belongs to another archive.",
  manifest_summary_mismatch: "The summary in the manifest does not fit the records of the archive.",
  manifest_artifact_count_invalid: "The manifest does not count one file, which is the archive.",
  manifest_archive_entry_missing: "The manifest does not list the archive.",

  // Work that runs beside the request.
  studio_job_failed: "The work failed on the service.",
  studio_job_timed_out: "The work took longer than the service allows, so it was stopped.",
  studio_job_wait_exceeded: "The work has not ended yet, and the service no longer waits for it.",
  studio_evidence_input_limit_exceeded: "This is more evidence than the service takes into one bundle. Leave out some results or jobs.",
  studio_compiler_result_invalid: "The compiler of the service gave an answer that the service cannot read.",
  project_receipt_mismatch: "The project has changed since the save that this bundle is to repeat.",
  job_not_found: "The service has no such job.",
  job_artifact_not_found: "The job has no such file.",
  job_artifact_unavailable: FILE_GONE,
  analysis_job_rejected: "The service did not take on this analysis.",
  invalid_analysis_payload: "The service cannot run this analysis with these settings.",
  candidate_job_not_found: NO_SUCH_JOB,
  candidate_job_artifact_not_found: "The job has no such file.",
  candidate_job_artifact_unavailable: FILE_GONE,

  // Runs of a network in the background.
  graph_job_not_found: NO_SUCH_JOB,
  graph_job_observation_unavailable: "The service cannot read the record of this job at the moment. Try again.",
  graph_job_preparation_changed: "The service reads this network otherwise than when it was prepared. Start the run again.",
  graph_job_idempotency_conflict: "This submission was already used for another network. Start the run again.",
  graph_job_admission_refused: "The service does not allow this run.",
  graph_job_admission_failed: "The service did not take on this run.",
  graph_job_admission_unconfirmed: "It is not certain that the service took on this run. Refresh the jobs before you start it again.",
  graph_job_cancellation_refused: "The service refused to cancel this job.",
  graph_job_cancellation_unconfirmed: "It is not certain that this job was cancelled. Refresh the jobs.",
  graph_job_result_not_found: "This job has no stored result.",
  graph_job_result_unavailable: "This job has no result that the service can vouch for.",
  graph_job_result_unconfirmed: "The service cannot read the result at the moment. Try again.",

  // The weights of a training run.
  training_job_not_found: "The service has no such training run.",
  source_job_not_found: "The service has no training run to take the weights from.",
  training_job_not_running: "The training run that is to take the weights is not running.",
  training_status_unavailable: "The service cannot tell the state of this training run.",
  training_weight_checkpoint_unavailable: "This training run has kept no weights.",
  training_weight_artifact_not_found: "The weights of this training run are not on the service.",
  training_weight_artifact_unavailable: "The weights of this training run are gone from the service, or are not the ones that it recorded.",
  training_weight_attach_failed: "The service could not attach the weights.",
  architecture_incompatible: "The weights belong to a network of another shape.",
}));

/**
 * Say in words what a code of the service means.
 *
 * @param said - What the service said: a code, or a sentence already.
 * @returns The sentence; anything this page does not know as a code stands as it is.
 */
export function refusalText(said: string): string {
  return REFUSALS.get(said) ?? said;
}

/**
 * Write an amount of time with its unit.
 *
 * @param count - Whole units to wait.
 * @param unit - Name of a single unit.
 * @returns The count and the appropriate singular or plural unit.
 */
function duration(count: number, unit: string): string {
  return `${String(count)} ${unit}${count === 1 ? "" : "s"}`;
}

/**
 * Say when a refused request may be sent again.
 *
 * @param seconds - How long the service asks to wait.
 * @returns The sentence; the time is rounded up, so that nobody comes back too early.
 */
export function tryAgainText(seconds: number): string {
  if (seconds < 120) return `Try again in ${duration(Math.ceil(seconds), "second")}.`;
  const minutes = Math.ceil(seconds / 60);
  if (minutes < 60) return `Try again in ${duration(minutes, "minute")}.`;
  const hours = duration(Math.floor(minutes / 60), "hour");
  const rest = minutes % 60;
  return rest === 0
    ? `Try again in ${hours}.`
    : `Try again in ${hours} and ${duration(rest, "minute")}.`;
}
