// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Reading the values of the admin forms

/**
 * Pure form-value parsers for Studio admin operator panels.
 *
 * Separated from AdminPanelView so identity/evidence form contracts can be
 * tested without mounting the full multi-section React host.
 */

import type { StudioEvidenceBundleRequest } from "./api/client";

/**
 * Read a form entry as text.
 *
 * A `FormData` entry is a string *or* a `File`, and `String(file)` is
 * `"[object File]"` — a value that passes every length check and means
 * nothing. A file submitted where text was expected is a defect in the form,
 * and reading it as empty lets the caller's own validation refuse it instead
 * of storing that string.
 *
 * @param value - The entry, or `null` when the field was absent.
 * @returns The text, or an empty string when there is none.
 */
export function formText(value: FormDataEntryValue | null): string {
  return typeof value === "string" ? value : "";
}

/**
 * Read a comma-separated field as a list.
 *
 * Empty tokens are dropped, so a trailing comma or a doubled one is a typo
 * rather than an empty entry the server has to refuse.
 *
 * @param value - The entry, or `null` when the field was absent.
 * @returns The tokens, trimmed, in the order they were written.
 */
export function textList(value: FormDataEntryValue | null): string[] {
  return formText(value)
    .split(",")
    .map((item) => item.trim())
    .filter(Boolean);
}

/**
 * Read an optional field.
 *
 * @param value - The entry, or `null` when the field was absent.
 * @returns The trimmed text, or `null` when the field was blank. Blank and
 *   absent are the same thing here: an untouched input submits as an empty
 *   string, not as nothing.
 */
export function optionalText(value: FormDataEntryValue | null): string | null {
  const text = formText(value).trim();
  return text.length > 0 ? text : null;
}

/**
 * Read a whole number, held inside its bounds.
 *
 * The fallback is used for anything that is not a finite number -- a blank
 * field, text, an infinity -- and is then clamped like any other value, so a
 * fallback outside the bounds cannot smuggle one out.
 *
 * @param value - The entry, or `null` when the field was absent.
 * @param fallback - What to use when the entry is not a number.
 * @param minimum - The lowest value the server accepts.
 * @param maximum - The highest value the server accepts.
 * @returns The bounded whole number.
 */
export function boundedInteger(
  value: FormDataEntryValue | null,
  fallback: number,
  minimum: number,
  maximum: number,
): number {
  const text = formText(value).trim();
  const parsed = Number(text);
  const number = text !== "" && Number.isFinite(parsed) ? parsed : fallback;
  return Math.min(Math.max(Math.trunc(number), minimum), maximum);
}

/**
 * Whether a value is a plain object rather than an array or a primitive.
 *
 * @param value - The value.
 * @returns Whether it is one.
 */
function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/**
 * Read a JSON field as a list of plain objects.
 *
 * A field left alone means no records. One that was filled in and cannot be
 * read is refused, never dropped: a bundle claims what was included, and the
 * operator would take one without their record for one that has it.
 *
 * @param value - The entry, or `null` when the field was absent.
 * @returns The objects, in the order they were written, or what the text must be instead.
 */
export function jsonObjects(value: FormDataEntryValue | null): Record<string, unknown>[] | string {
  const text = formText(value).trim();
  if (text.length === 0) {
    return [];
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    return "must be valid JSON";
  }
  const records: unknown[] = Array.isArray(parsed) ? parsed : [parsed];
  return records.every(isPlainObject) ? records : "must be a JSON object or a list of them";
}

/**
 * Read the identity form as a patch for the accounts route.
 *
 * This form offers no expiry, but the route replaces it with whatever it is sent, and `null` means that the
 * account never ends. So the account's own expiry goes back with every change.
 *
 * @param form - The submitted form.
 * @param expiresAt - When the account ends, or `null` when it never does.
 * @returns The patch body.
 */
export function identityUpdateFromForm(form: FormData, expiresAt: string | null): {
  active: boolean;
  expires_at_utc: string | null;
  roles: string[];
} {
  return {
    active: form.get("active") === "on",
    expires_at_utc: expiresAt,
    roles: textList(form.get("roles")),
  };
}

/**
 * Read the evidence-bundle form as a create request.
 *
 * The replay block is assembled from four optional fields and sent as `null`
 * when none of them was filled in, rather than as an object of nulls. An empty
 * replay block would claim the bundle records how to reproduce itself when it
 * records nothing of the sort.
 *
 * @param form - The submitted form.
 * @returns The request body, or why there is none: every job that is named more than once, and every field that cannot
 *   be read, by its name on the page.
 */
export function evidenceBundleRequestFromForm(form: FormData): { request: StudioEvidenceBundleRequest } | { refused: string } {
  const method = optionalText(form.get("replayMethod"));
  const route = optionalText(form.get("replayRoute"));
  const requestSha256 = optionalText(form.get("requestSha256"));
  const note = optionalText(form.get("operatorNote"));
  const commandReplay: Record<string, unknown> = {};
  if (method !== null) {
    commandReplay.method = method;
  }
  if (route !== null) {
    commandReplay.route = route;
  }
  if (requestSha256 !== null) {
    commandReplay.request_sha256 = requestSha256;
  }
  if (note !== null) {
    commandReplay.note = note;
  }

  const jobIds = textList(form.get("jobIds"));
  const repeated = new Set(jobIds.filter((id, place) => jobIds.indexOf(id) < place));
  const refused: string[] = repeated.size === 0 ? [] : [`Job IDs must name each job once: ${[...repeated].join(", ")}`];
  const records = (field: string, label: string) => {
    const read = jsonObjects(form.get(field));
    if (typeof read !== "string") return read;
    refused.push(`${label} ${read}`);
    return [];
  };
  const request = {
    audit_limit: boundedInteger(form.get("auditLimit"), 100, 1, 1000),
    analysis_results: records("analysisResults", "Analysis JSON"),
    command_replay: Object.keys(commandReplay).length > 0 ? commandReplay : null,
    default_flow_attestations: records("defaultFlowAttestations", "Flow Attestation JSON"),
    default_flow_runs: records("defaultFlowRuns", "Flow Run JSON"),
    include_audit: form.get("includeAudit") === "on",
    job_ids: jobIds,
    model_scan_results: records("modelScanResults", "Model Scan JSON"),
    project_name: optionalText(form.get("projectName")),
    simulation_results: records("simulationResults", "Simulation JSON"),
    weight_restore_results: records("weightRestoreResults", "Weight Restore JSON"),
    weight_restore_attach_results: records("weightRestoreAttachResults", "Weight Restore Attach JSON"),
  };
  return refused.length === 0 ? { request } : { refused: refused.join("; ") };
}
