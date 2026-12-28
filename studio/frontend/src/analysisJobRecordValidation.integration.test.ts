// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Analysis job receipts and records from the running Studio service
// @vitest-environment node

import { afterAll, beforeAll, describe, expect, it } from "vitest";
import {
  parseStudioJobArtifact,
  parseStudioJobRecord,
  validateAnalysisJobReceipt,
  validateAnalysisPollRecord,
} from "./analysisJobRecordValidation";
import { startCandidateTestServer, type CandidateTestServer } from "./candidateTestServer";
import { hostTime } from "./hostTime";

let studio: CandidateTestServer | undefined;
let receipt: Record<string, unknown> = {};
const records: Record<string, unknown>[] = [];

/**
 * Read a JSON object from the running service.
 *
 * @param path - Service path.
 * @param init - Request options.
 * @returns The object the service answered with.
 */
async function serviceJson(path: string, init: RequestInit = {}): Promise<Record<string, unknown>> {
  if (studio === undefined) throw new Error("Studio did not start.");
  const response = await fetch(`${studio.origin}${path}`, {
    ...init,
    headers: { "content-type": "application/json", "sec-fetch-site": "none" },
  });
  const body: unknown = await response.json();
  expect(response.ok, JSON.stringify(body)).toBe(true);
  return objectOf(body, "The service's answer");
}

/**
 * Read a value as a plain object, keeping every field as the service sent it.
 *
 * @param value - The value to read.
 * @param what - What the value is, for the error.
 * @returns The same fields as a record.
 */
function objectOf(value: unknown, what: string): Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) throw new Error(`${what} is not an object.`);
  return Object.fromEntries(Object.entries(value));
}

beforeAll(async () => {
  studio = await startCandidateTestServer();
  receipt = await serviceJson("/api/analysis/jobs", {
    method: "POST",
    body: JSON.stringify({
      analysis: "fi_curve",
      payload: { model_name: "AdExNeuron", dt: 0.1, duration: 20, i_min: 0, i_max: 50, i_steps: 3 },
    }),
  });
  const route = receipt.status_route;
  if (typeof route !== "string") throw new Error("The receipt names no status route.");
  const deadline = Date.now() + hostTime(120_000);
  for (;;) {
    const record = await serviceJson(route);
    records.push(record);
    if (record.status !== "pending" && record.status !== "running") break;
    if (Date.now() > deadline) throw new Error("The f-I job has not ended; it still waits or runs.");
    await new Promise((resolve) => setTimeout(resolve, 50));
  }
});
afterAll(async () => { await studio?.stop(); });

/**
 * A copy of a real value with one field replaced or removed.
 *
 * @param value - The value the service sent.
 * @param key - The field to change.
 * @param replacement - The new value; `undefined` removes the field.
 * @returns The changed copy.
 */
function withField(value: Record<string, unknown>, key: string, replacement: unknown): Record<string, unknown> {
  const copy: Record<string, unknown> = structuredClone(value);
  if (replacement === undefined) Reflect.deleteProperty(copy, key);
  else copy[key] = replacement;
  return copy;
}

/** The last record the service sent, which ends the job. */
function finished(): Record<string, unknown> {
  const last = records.at(-1);
  if (last === undefined) throw new Error("The service sent no record.");
  return last;
}

describe("a real f-I job", () => {
  it("is accepted from its receipt through every record the service sent", () => {
    const parsed = validateAnalysisJobReceipt(receipt, "fi_curve");
    expect(parsed.ok).toBe(true);
    expect(finished().status).toBe("completed");
    for (const record of records) {
      const read = validateAnalysisPollRecord(record, String(receipt.job_id));
      expect(read).toMatchObject({ ok: true, value: { job_id: receipt.job_id, kind: "analysis", status: record.status } });
    }
  });

  it("refuses a receipt changed in any field the service always fills", () => {
    const refusal = (value: unknown) => {
      const read = validateAnalysisJobReceipt(value, "fi_curve");
      return read.ok ? "accepted" : read.error;
    };
    expect(refusal([receipt])).toBe("analysis_job_receipt_invalid");
    expect(refusal(withField(receipt, "schema_version", "studio.analysis.job.v0"))).toBe("analysis_job_receipt_schema_invalid");
    expect(refusal(withField(receipt, "execution_mode", "inline"))).toBe("analysis_job_receipt_mode_invalid");
    expect(refusal(withField(receipt, "analysis", "bifurcation"))).toBe("analysis_job_receipt_analysis_mismatch");
    expect(refusal(withField(receipt, "job_id", ""))).toBe("analysis_job_receipt_job_id_invalid");
    expect(refusal(withField(receipt, "status_route", undefined))).toBe("analysis_job_receipt_status_route_invalid");
    expect(refusal(withField(receipt, "job_id", "another-job"))).toBe("analysis_job_receipt_job_id_mismatch");
    const job = objectOf(receipt.job, "The receipt's job");
    expect(refusal(withField(receipt, "job", withField(job, "kind", "training")))).toBe("analysis_job_receipt_kind_mismatch");
    expect(refusal(withField(receipt, "job", withField(job, "owner", "")))).toBe("analysis_job_receipt_job_owner_invalid");
    expect(refusal(withField(receipt, "projected_simulations", "3"))).toBe("analysis_job_receipt_projected_simulations_invalid");
    expect(refusal(withField(receipt, "duration_ms", Number.NaN))).toBe("analysis_job_receipt_duration_ms_invalid");
    expect(refusal(withField(receipt, "dt_ms", null))).toBe("analysis_job_receipt_dt_ms_invalid");
  });

  it("accepts a receipt without the optional run figures and does not invent them", () => {
    let bare = withField(receipt, "projected_simulations", undefined);
    bare = withField(bare, "duration_ms", undefined);
    bare = withField(bare, "dt_ms", undefined);
    const read = validateAnalysisJobReceipt(bare, "fi_curve");
    if (!read.ok) throw new Error(read.error);
    expect(Object.keys(read.value).sort()).toEqual(["analysis", "execution_mode", "job", "job_id", "schema_version", "status_route"]);
  });

  it("refuses a status record changed in any field the service always fills", () => {
    const record = finished();
    const refusal = (value: unknown) => {
      const read = validateAnalysisPollRecord(value, String(receipt.job_id));
      return read.ok ? "accepted" : read.error;
    };
    const direct = (value: unknown) => {
      const read = parseStudioJobRecord(value);
      return read.ok ? "accepted" : read.error;
    };
    expect(direct("completed")).toBe("job_record_not_object");
    expect(direct(withField(record, "artifacts", {}))).toBe("job_artifacts_invalid");
    expect(direct(withField(record, "artifacts", [7]))).toBe("job_artifact_not_object");
    expect(direct(withField(record, "created_at_utc", ""))).toBe("job_created_at_utc_invalid");
    expect(direct(withField(record, "error", 0))).toBe("job_error_invalid");
    expect(direct(withField(record, "execution_model", "cluster"))).toBe("job_execution_model_invalid");
    expect(direct(withField(record, "finished_at_utc", 1))).toBe("job_finished_at_utc_invalid");
    expect(direct(withField(record, "job_id", 12))).toBe("job_id_invalid");
    expect(direct(withField(record, "kind", ""))).toBe("job_kind_invalid");
    expect(direct(withField(record, "owner", undefined))).toBe("job_owner_invalid");
    expect(direct(withField(record, "request_id", 3))).toBe("job_request_id_invalid");
    expect(direct(withField(record, "result", [1, 2]))).toBe("job_result_invalid");
    expect(direct(withField(record, "started_at_utc", false))).toBe("job_started_at_utc_invalid");
    expect(direct(withField(record, "status", "done"))).toBe("job_status_invalid");
    expect(refusal(withField(record, "kind", "training"))).toBe("analysis_poll_kind_mismatch");
    expect(refusal(withField(record, "job_id", "another-job"))).toBe("analysis_poll_job_id_mismatch");
    expect(refusal(withField(record, "status", "done"))).toBe("analysis_poll_job_status_invalid");
    expect(refusal(record)).toBe("accepted");
  });
});

describe("a job artefact entry", () => {
  // An f-I job stores no artefact, so the entry is built with the fields an
  // artefact of any Studio job carries, as the record schema defines them.
  const artefact = { relative_path: "results/fi_curve.json", sha256: "a".repeat(64), size_bytes: 128 };

  it("is accepted with a relative path, a SHA-256 digest and a size, alone or inside a record", () => {
    expect(parseStudioJobArtifact(artefact)).toEqual({ ok: true, value: artefact });
    const read = parseStudioJobRecord(withField(finished(), "artifacts", [artefact]));
    expect(read.ok && read.value.artifacts).toEqual([artefact]);
    const broken = parseStudioJobRecord(withField(finished(), "artifacts", [artefact, { ...artefact, size_bytes: "128" }]));
    expect(broken).toEqual({ ok: false, error: "job_artifact_size_bytes_invalid" });
  });

  it("is refused when any of its fields is missing or of the wrong kind", () => {
    const refusal = (value: unknown) => {
      const read = parseStudioJobArtifact(value);
      return read.ok ? "accepted" : read.error;
    };
    expect(refusal(null)).toBe("job_artifact_not_object");
    expect(refusal({ ...artefact, relative_path: "" })).toBe("job_artifact_relative_path_invalid");
    expect(refusal({ ...artefact, sha256: "a".repeat(63) })).toBe("job_artifact_sha256_invalid");
    expect(refusal({ ...artefact, size_bytes: -1 })).toBe("job_artifact_size_bytes_invalid");
    expect(refusal({ ...artefact, size_bytes: 1.5 })).toBe("job_artifact_size_bytes_invalid");
  });
});
