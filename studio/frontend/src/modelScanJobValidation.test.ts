// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Model-scan nested validation regressions
import { describe, expect, it } from "vitest";

import {
  parseModelBehavior,
  validateModelScanJobReceipt,
  validateModelScanJobResult,
  validateModelScanPollRecord,
} from "./modelScanJobValidation";

const validMetadata = {
  current: 10,
  duration: 100,
  error_count: 0,
  evidence_classification: "analysis" as const,
  failed_models: [] as const,
  input_sha256: "a".repeat(64),
  model_count: 1,
  pattern_counts: { tonic: 1 },
  result_sha256: "b".repeat(64),
  schema_version: "studio.model-scan.v1" as const,
  status: "completed" as const,
};

const validModel = {
  name: "LIFNeuron",
  category: "IF",
  pattern: "tonic",
  description: "tonic",
  rate_hz: 5,
  spike_count: 1,
};

const validResult = {
  models: [validModel],
  scan_metadata: validMetadata,
  schema_version: "studio.model-scan.v1" as const,
};

describe("parseModelBehavior / validateModelScanJobResult", () => {
  it("rejects empty object model entries fail-closed", () => {
    expect(parseModelBehavior({}).ok).toBe(false);
    const rejected = validateModelScanJobResult({
      ...validResult,
      models: [{}],
    });
    expect(rejected.ok).toBe(false);
    if (rejected.ok) {
      return;
    }
    expect(rejected.error).toBe("model_scan_model_name_invalid");
  });

  it("rejects missing metadata digests and counts", () => {
    expect(
      validateModelScanJobResult({
        ...validResult,
        scan_metadata: {
          ...validMetadata,
          input_sha256: "not-hex",
        },
      }).ok,
    ).toBe(false);
    expect(
      validateModelScanJobResult({
        ...validResult,
        scan_metadata: {
          ...validMetadata,
          model_count: "1",
        },
      }).ok,
    ).toBe(false);
    expect(
      validateModelScanJobResult({
        ...validResult,
        scan_metadata: {
          evidence_classification: "analysis",
          schema_version: "studio.model-scan.v1",
          status: "completed",
        },
      }).ok,
    ).toBe(false);
  });

  it("rejects invalid failed_models and pattern_counts entries", () => {
    expect(
      validateModelScanJobResult({
        ...validResult,
        scan_metadata: {
          ...validMetadata,
          failed_models: [{ name: "X" }],
        },
      }).ok,
    ).toBe(false);
    expect(
      validateModelScanJobResult({
        ...validResult,
        scan_metadata: {
          ...validMetadata,
          pattern_counts: { tonic: "many" },
        },
      }).ok,
    ).toBe(false);
    expect(
      validateModelScanJobResult({
        ...validResult,
        scan_metadata: {
          ...validMetadata,
          pattern_counts: null,
        },
      }).ok,
    ).toBe(false);
  });

  it("accepts a fully-typed valid result", () => {
    const ok = validateModelScanJobResult(validResult);
    expect(ok.ok).toBe(true);
    if (!ok.ok) {
      return;
    }
    expect(ok.value.models[0]?.name).toBe("LIFNeuron");
    expect(ok.value.scan_metadata.input_sha256).toHaveLength(64);
  });
});

describe("receipt and poll job binding", () => {
  it("rejects receipt job id/kind mismatches", () => {
    const base = {
      execution_mode: "async_job",
      job_id: "sj_scan_1",
      schema_version: "studio.model-scan.job.v1",
      status_route: "/api/models/scan/jobs/sj_scan_1",
      job: {
        job_id: "sj_scan_1",
        kind: "model_scan",
        status: "pending",
      },
    };
    expect(validateModelScanJobReceipt(base).ok).toBe(true);
    expect(
      validateModelScanJobReceipt({
        ...base,
        job: { ...base.job, kind: "analysis" },
      }).ok,
    ).toBe(false);
    expect(
      validateModelScanJobReceipt({
        ...base,
        job: { ...base.job, job_id: "sj_other" },
      }).ok,
    ).toBe(false);
  });

  it("rejects poll job id/kind mismatches against retained session id", () => {
    expect(
      validateModelScanPollRecord(
        { job_id: "sj_scan_1", kind: "model_scan", status: "running" },
        "sj_scan_1",
      ).ok,
    ).toBe(true);
    expect(
      validateModelScanPollRecord(
        { job_id: "sj_other", kind: "model_scan", status: "running" },
        "sj_scan_1",
      ).ok,
    ).toBe(false);
    expect(
      validateModelScanPollRecord(
        { job_id: "sj_scan_1", kind: "analysis", status: "running" },
        "sj_scan_1",
      ).ok,
    ).toBe(false);
    expect(
      validateModelScanPollRecord(
        { job_id: "sj_scan_1", kind: "model_scan", status: "running" },
        null,
      ).ok,
    ).toBe(false);
  });

  it("accepts recovery statuses but refuses an unrecognised status", () => {
    for (const status of ["interrupted", "unknown"]) {
      const parsed = validateModelScanPollRecord(
        { job_id: "sj_scan_1", kind: "model_scan", status },
        "sj_scan_1",
      );
      expect(parsed.ok).toBe(true);
      if (parsed.ok) expect(parsed.value.status).toBe(status);
    }
    expect(validateModelScanPollRecord(
      { job_id: "sj_scan_1", kind: "model_scan", status: "recovered" },
      "sj_scan_1",
    )).toEqual({ ok: false, error: "model_scan_poll_status_invalid" });
  });
});

describe("catalogue evidence reconciliation", () => {
  const failed = {
    name: "Adaptive", category: "IF", pattern: "error", description: "Missing input",
    rate_hz: 0, spike_count: 0, error_type: "TypeError",
  };
  const failure = {
    name: failed.name, category: failed.category,
    error_type: failed.error_type, error_message: failed.description,
  };
  const metadata = {
    ...validMetadata, error_count: 1, model_count: 2,
    failed_models: [failure], pattern_counts: { tonic: 1, error: 1 },
  };
  const partial = { ...validResult, models: [validModel, failed], scan_metadata: metadata };

  it("refuses a summary without the underlying model list", () => {
    expect(validateModelScanJobResult({ schema_version: partial.schema_version, scan_metadata: metadata }))
      .toEqual({ ok: false, error: "model_scan_models_missing" });
  });

  it("matches failure reports by identity even when they arrive out of order", () => {
    const other = { ...failure, name: "Second" };
    const rows = [failed, { ...failed, name: other.name }];
    const scan = { ...metadata, error_count: 2, pattern_counts: { error: 2 }, failed_models: [other, failure] };
    const result = { ...partial, models: rows, scan_metadata: scan };
    expect(validateModelScanJobResult(result)).toEqual({ ok: true, value: result });
    expect(validateModelScanJobResult({ ...result, scan_metadata: { ...scan, failed_models: [other, other] } }))
      .toEqual({ ok: false, error: "model_scan_failure_mismatch" });
  });

  it("retains the failed model alongside the classified neuron", () => {
    expect(validateModelScanJobResult(partial)).toEqual({ ok: true, value: partial });
  });

  it.each([
    ["missing model", [failed], "model_count_mismatch"],
    ["repeated model", [validModel, validModel], "duplicate_model"],
    ["unreported failure", [validModel, { ...failed, error_type: undefined }], "model_error_type_invalid"],
    ["error on a successful model", [{ ...validModel, error_type: "TypeError" }, failed], "model_error_type_invalid"],
    ["null row", [validModel, null], "model_not_object"],
  ] as const)("refuses a catalogue with %s", (_, models, reason) => {
    expect(validateModelScanJobResult({ ...partial, models })).toEqual({ ok: false, error: "model_scan_" + reason });
  });

  it.each([
    [{ category: "" }, "category"], [{ pattern: "" }, "pattern"],
    [{ description: null }, "description"], [{ rate_hz: -1 }, "rate_hz"],
    [{ rate_hz: Infinity }, "rate_hz"], [{ spike_count: 0.25 }, "spike_count"],
    [{ spike_count: -1 }, "spike_count"], [{ error_type: 3 }, "error_type"],
  ] as const)("refuses an invalid measurement %j", (patch, field) => {
    expect(validateModelScanJobResult({ ...partial, models: [{ ...validModel, ...patch }, failed] }))
      .toEqual({ ok: false, error: "model_scan_model_" + field + "_invalid" });
  });

  it.each([
    [null, "not_object"], [{ ...failure, name: "" }, "name_invalid"],
    [{ ...failure, error_type: "" }, "error_type_invalid"],
    [{ ...failure, error_message: null }, "error_message_invalid"],
  ] as const)("does not discard unreadable failure evidence %j", (entry, reason) => {
    expect(validateModelScanJobResult({ ...partial, scan_metadata: { ...metadata, failed_models: [entry] } }))
      .toEqual({ ok: false, error: "model_scan_failure_" + reason });
  });

  it.each([
    [{ schema_version: "v2" }, "metadata_schema_mismatch"],
    [{ current: null }, "metadata_current_invalid"], [{ duration: 0 }, "metadata_duration_invalid"],
    [{ duration: null }, "metadata_duration_invalid"], [{ error_count: -1 }, "metadata_error_count_invalid"],
    [{ result_sha256: "short" }, "metadata_result_sha256_invalid"],
    [{ failed_models: null }, "failed_models_invalid"],
    [{ error_count: 0 }, "error_count_mismatch"], [{ failed_models: [] }, "error_count_mismatch"],
    [{ failed_models: [{ ...failure, name: validModel.name }] }, "failure_mismatch"],
    [{ failed_models: [{ ...failure, category: "Other" }] }, "failure_mismatch"],
    [{ failed_models: [{ ...failure, error_type: "ValueError" }] }, "failure_mismatch"],
    [{ failed_models: [{ ...failure, error_message: "" }] }, "failure_mismatch"],
    [{ pattern_counts: { tonic: 1, error: 1, silent: 0 } }, "pattern_counts_mismatch"],
    [{ pattern_counts: { tonic: 2, error: 0 } }, "pattern_counts_mismatch"],
  ] as const)("checks reported scan figures %j against the actual rows", (patch, reason) => {
    expect(validateModelScanJobResult({ ...partial, scan_metadata: { ...metadata, ...patch } }))
      .toEqual({ ok: false, error: "model_scan_" + reason });
  });
});

describe("asynchronous catalogue job contract", () => {
  const artifact = { relative_path: "scan.json", size_bytes: 128, sha256: "4".repeat(64) };
  const job = {
    job_id: "sj_scan", kind: "model_scan", execution_model: "process", status: "failed",
    owner: "studio", request_id: "request-1", error: "worker stopped", result: null,
    created_at_utc: "2026-01-01T00:00:00Z", started_at_utc: "2026-01-01T00:00:01Z",
    finished_at_utc: "2026-01-01T00:00:02Z", training_config: null, artifacts: [artifact],
  };
  const receipt = {
    execution_mode: "async_job", schema_version: "studio.model-scan.job.v1",
    job_id: job.job_id, status_route: "/api/models/scan/jobs/sj_scan", job,
  };

  it("retains process provenance and failure details across submission and polling", () => {
    expect(validateModelScanJobReceipt(receipt)).toEqual({ ok: true, value: receipt });
    expect(validateModelScanPollRecord(job, job.job_id)).toEqual({ ok: true, value: job });
  });

  it.each([
    [null, "invalid"], [{ ...receipt, schema_version: "" }, "schema_invalid"],
    [{ ...receipt, execution_mode: "sync" }, "mode_invalid"],
    [{ ...receipt, job_id: "" }, "job_id_invalid"],
    [{ ...receipt, status_route: "/api/models/scan/jobs/sj_other" }, "status_route_invalid"],
    [{ ...receipt, job: null }, "job_missing"],
    [{ ...receipt, job: { ...job, status: "unconfirmed" } }, "status_invalid"],
  ] as const)("rejects an unusable receipt (%s)", (input, reason) => {
    expect(validateModelScanJobReceipt(input)).toEqual({ ok: false, error: "model_scan_job_receipt_" + reason });
  });

  it("distinguishes a missing poll body from a job with no identifier", () => {
    expect(validateModelScanPollRecord(null, job.job_id)).toEqual({ ok: false, error: "model_scan_poll_record_invalid" });
    expect(validateModelScanPollRecord({}, job.job_id)).toEqual({ ok: false, error: "model_scan_poll_job_id_invalid" });
  });

  it.each([
    [artifact, "job_artifacts_invalid"],
    [[artifact, { ...artifact, sha256: "" }], "job_artifact_sha256_invalid"],
  ] as const)("rejects unreadable artefacts on either response (%j)", (artifacts, reason) => {
    const invalid = { ...job, artifacts };
    const refusal = { ok: false, error: "model_scan_" + reason };
    expect(validateModelScanJobReceipt({ ...receipt, job: invalid })).toEqual(refusal);
    expect(validateModelScanPollRecord(invalid, job.job_id)).toEqual(refusal);
  });
});
