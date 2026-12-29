// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Model-scan job policy tests
import { describe, expect, it } from "vitest";

import type { ModelScanJobReceipt, StudioJobRecord } from "./api/client";
import {
  canSubmitModelScanJob,
  createModelScanJobSession,
  initialModelScanJobState,
  isModelScanJobBusy,
  modelScanJobPhaseLabel,
  reduceModelScanJob,
  startScanWhenPermitted,
  validateModelScanJobResult,
} from "./modelScanJob";
import { jobWithoutResultText } from "./jobWithoutResult";

/**
 * Build a scan job record in the given status.
 *
 * @param overrides - The fields to change.
 * @returns The record.
 */
function jobRecord(
  overrides: Partial<StudioJobRecord> & Pick<StudioJobRecord, "status">,
): StudioJobRecord {
  return {
    artifacts: [],
    created_at_utc: "2026-07-19T00:00:00Z",
    error: null,
    execution_model: "thread",
    finished_at_utc: null,
    job_id: "sj_scan_1",
    kind: "model_scan",
    owner: "studio",
    request_id: null,
    result: null,
    started_at_utc: null,
    training_config: null,
    ...overrides,
  };
}

/**
 * Build a scan submit receipt.
 *
 * @param overrides - The fields to change.
 * @returns The receipt.
 */
function receipt(
  overrides: Partial<ModelScanJobReceipt> = {},
): ModelScanJobReceipt {
  return {
    execution_mode: "async_job",
    job: jobRecord({ status: "pending" }),
    job_id: "sj_scan_1",
    schema_version: "studio.model-scan.job.v1",
    status_route: "/api/models/scan/jobs/sj_scan_1",
    ...overrides,
  };
}

const validResult = {
  models: [
    {
      name: "LIFNeuron",
      category: "IF",
      pattern: "tonic",
      description: "tonic",
      rate_hz: 5,
      spike_count: 1,
    },
  ],
  scan_metadata: {
    current: 10,
    duration: 100,
    error_count: 0,
    evidence_classification: "analysis" as const,
    failed_models: [],
    input_sha256: "a".repeat(64),
    model_count: 1,
    pattern_counts: { tonic: 1 },
    result_sha256: "b".repeat(64),
    schema_version: "studio.model-scan.v1" as const,
    status: "completed" as const,
  },
  schema_version: "studio.model-scan.v1" as const,
};

describe("validateModelScanJobResult", () => {
  it("accepts studio.model-scan.v1 with analysis completed metadata", () => {
    const validated = validateModelScanJobResult(validResult);
    expect(validated.ok).toBe(true);
    if (!validated.ok) {
      return;
    }
    expect(validated.value.scan_metadata.evidence_classification).toBe("analysis");
    expect(validated.value.scan_metadata.status).toBe("completed");
  });

  it("rejects missing schema, wrong evidence class, and non-completed status", () => {
    expect(validateModelScanJobResult(null).ok).toBe(false);
    expect(validateModelScanJobResult({ schema_version: "other" }).ok).toBe(false);
    expect(
      validateModelScanJobResult({
        ...validResult,
        scan_metadata: {
          ...validResult.scan_metadata,
          evidence_classification: "simulation",
        },
      }).ok,
    ).toBe(false);
    expect(
      validateModelScanJobResult({
        ...validResult,
        scan_metadata: {
          ...validResult.scan_metadata,
          status: "running",
        },
      }).ok,
    ).toBe(false);
  });
});

describe("startScanWhenPermitted", () => {
  it.each([
    { canSubmit: true, starts: 1 },
    { canSubmit: false, starts: 0 },
  ])("asks for $starts scan(s) when a start is permitted: $canSubmit", ({ canSubmit, starts }) => {
    let asked = 0;
    startScanWhenPermitted({ canSubmit, startScan: () => { asked += 1; } });
    expect(asked).toBe(starts);
  });
});

describe("reduceModelScanJob", () => {
  it("clears stale success on new submit and blocks duplicates while busy", () => {
    let state = reduceModelScanJob(initialModelScanJobState(), { type: "submit_started" });
    state = reduceModelScanJob(state, {
      type: "submit_succeeded",
      receipt: receipt(),
    });
    state = reduceModelScanJob(state, {
      type: "poll",
      record: jobRecord({
        status: "completed",
        result: validResult,
        finished_at_utc: "2026-07-19T00:01:00Z",
      }),
    });
    expect(state.phase).toBe("completed");
    expect(state.scanMetadata).not.toBeNull();
    expect(Object.keys(state.behaviors)).toEqual(["LIFNeuron"]);

    const restarted = reduceModelScanJob(state, { type: "submit_started" });
    expect(restarted.phase).toBe("submitting");
    expect(restarted.scanMetadata).toBeNull();
    expect(restarted.behaviors).toEqual({});
    expect(isModelScanJobBusy(restarted.phase)).toBe(true);
    expect(canSubmitModelScanJob(restarted)).toBe(false);

    const blocked = reduceModelScanJob(restarted, { type: "submit_started" });
    expect(blocked.phase).toBe("submitting");
  });

  it("fails visibly on terminal non-success and malformed completion without success metadata", () => {
    let state = reduceModelScanJob(initialModelScanJobState(), {
      type: "submit_started",
    });
    state = reduceModelScanJob(state, {
      type: "submit_succeeded",
      receipt: receipt(),
    });
    const failed = reduceModelScanJob(state, {
      type: "poll",
      record: jobRecord({ status: "failed", error: "budget_exceeded" }),
    });
    expect(failed.phase).toBe("failed");
    expect(failed.error).toBe("budget_exceeded");
    expect(failed.scanMetadata).toBeNull();

    const malformed = reduceModelScanJob(state, {
      type: "poll",
      record: jobRecord({
        status: "completed",
        result: { schema_version: "nope" },
        finished_at_utc: "2026-07-19T00:01:00Z",
      }),
    });
    expect(malformed.phase).toBe("malformed");
    expect(malformed.scanMetadata).toBeNull();
    expect(malformed.behaviors).toEqual({});
  });

  it.each([
    ["cancelled", null, "The scan was cancelled."],
    ["timed_out", null, "The scan took longer than the service allows and was stopped."],
    ["failed", null, "The scan failed, and the service gave no reason."],
    ["failed", "  ", "The scan failed, and the service gave no reason."],
    ["failed", " The catalogue could not be read. ", "The catalogue could not be read."],
  ] as const)("says why a scan that is %s with the message %j has no result", (status, error, said) => {
    let state = reduceModelScanJob(initialModelScanJobState(), { type: "submit_started" });
    state = reduceModelScanJob(state, { type: "submit_succeeded", receipt: receipt() });
    state = reduceModelScanJob(state, { type: "poll", record: jobRecord({ status, error }) });
    expect(state).toMatchObject({ phase: status, error: said, scanMetadata: null, behaviors: {} });
    expect(canSubmitModelScanJob(state)).toBe(true);
  });

  it.each(["interrupted", "unknown"] as const)(
    "keeps a recovered %s scan distinct from successful completion",
    (status) => {
      let state = reduceModelScanJob(initialModelScanJobState(), { type: "submit_started" });
      state = reduceModelScanJob(state, { type: "submit_succeeded", receipt: receipt() });
      state = reduceModelScanJob(state, {
        type: "poll",
        record: jobRecord({ status, result: validResult }),
      });
      expect(state.phase).toBe(status);
      expect(state.error).toBe(jobWithoutResultText("The scan", status));
      expect(state.scanMetadata).toBeNull();
      expect(state.behaviors).toEqual({});
      expect(isModelScanJobBusy(state.phase)).toBe(status === "unknown");
      expect(canSubmitModelScanJob(state)).toBe(status === "interrupted");
    },
  );

  it.each(["pending", "running"] as const)("takes the state of a scan from its receipt: %s", (status) => {
    const submitting = reduceModelScanJob(initialModelScanJobState(), { type: "submit_started" });
    const state = reduceModelScanJob(submitting, {
      type: "submit_succeeded", receipt: receipt({ job: jobRecord({ status }) }),
    });
    expect(state).toMatchObject({ phase: status, error: null, jobId: "sj_scan_1", statusRoute: "/api/models/scan/jobs/sj_scan_1" });
    expect(canSubmitModelScanJob(state)).toBe(false);
  });

  it("follows a scan that waits, runs, and waits again", () => {
    let state = reduceModelScanJob(initialModelScanJobState(), { type: "submit_started" });
    state = reduceModelScanJob(state, { type: "submit_succeeded", receipt: receipt() });
    for (const status of ["pending", "running", "pending"] as const) {
      state = reduceModelScanJob(state, { type: "poll", record: jobRecord({ status }) });
      expect(state).toMatchObject({ phase: status, error: null, jobId: "sj_scan_1", scanMetadata: null });
      expect(isModelScanJobBusy(state.phase)).toBe(true);
    }
  });

  it("refuses the receipt of another job, and a result without its record", () => {
    const submitting = reduceModelScanJob(initialModelScanJobState(), { type: "submit_started" });
    const other = reduceModelScanJob(submitting, {
      type: "submit_succeeded", receipt: receipt({ status_route: "/api/models/scan/jobs/other" }),
    });
    // Without a route there is nothing to ask about.
    expect(other).toMatchObject({
      phase: "malformed", error: "model_scan_job_receipt_status_route_invalid", jobId: null, statusRoute: null,
    });
    expect(modelScanJobPhaseLabel(other.phase)).toBe("invalid");
    const bare = reduceModelScanJob(reduceModelScanJob(submitting, { type: "submit_succeeded", receipt: receipt() }), {
      type: "poll", record: jobRecord({ status: "completed", result: { schema_version: "studio.model-scan.v1", models: [] } }),
    });
    expect(bare).toMatchObject({ phase: "malformed", error: "model_scan_metadata_missing", scanMetadata: null });
  });

  it.each([
    ["submit_failed", "failed", "failed"], ["poll_lost", "unknown", "unknown"], ["poll_refused", "unread", "state not read"],
  ] as const)("leaves the folders of the service out of what %s says", (type, phase, label) => {
    const at = reduceModelScanJob(
      reduceModelScanJob(initialModelScanJobState(), { type: "submit_started" }), { type: "submit_succeeded", receipt: receipt() });
    const said = reduceModelScanJob(at, { type, message: "No room at /var/lib/studio/secret" });
    expect(said.error).toBe("No room at [path]");
    expect([said.phase, modelScanJobPhaseLabel(said.phase)]).toEqual([phase, label]);
  });

  it("rejects poll records for a different job id or kind as malformed", () => {
    let state = reduceModelScanJob(initialModelScanJobState(), { type: "submit_started" });
    state = reduceModelScanJob(state, {
      type: "submit_succeeded",
      receipt: receipt(),
    });
    const wrongId = reduceModelScanJob(state, {
      type: "poll",
      record: jobRecord({ status: "running", job_id: "sj_other" }),
    });
    expect(wrongId.phase).toBe("malformed");
    expect(wrongId.error).toBe("model_scan_poll_job_id_mismatch");
    expect(wrongId.scanMetadata).toBeNull();

    const wrongKind = reduceModelScanJob(state, {
      type: "poll",
      record: jobRecord({ status: "running", kind: "analysis" }),
    });
    expect(wrongKind.phase).toBe("malformed");
    expect(wrongKind.error).toBe("model_scan_poll_kind_mismatch");
  });

  it("maps job statuses to real phase labels without inventing progress", () => {
    expect(modelScanJobPhaseLabel("pending")).toBe("pending");
    expect(modelScanJobPhaseLabel("running")).toBe("running");
    expect(modelScanJobPhaseLabel("completed")).toBe("Scanned");
    expect(modelScanJobPhaseLabel("timed_out")).toBe("timed_out");
    expect(modelScanJobPhaseLabel("interrupted")).toBe("interrupted");
    expect(modelScanJobPhaseLabel("unknown")).toBe("unknown");
  });
});

/*
 * What a session does with a running service is in jobSessions.integration.test.ts. Three of its guards cannot be
 * reached there: the page's requests carry no signal that throws something other than an error, the service does not
 * send the receipt of another job, and a browser's timer that was retracted does not fire. The guards stay, and are
 * held here with a transport and a scheduler that do these things.
 */
describe("catalogue scan guards", () => {
  it("distinguishes aborted transport stages from a worker failure without details", async () => {
    const controller = new AbortController();
    controller.abort("private reason");
    let attempt = 0;
    const session = createModelScanJobSession({
      api: {
        submit: async () => {
          if (++attempt === 1) controller.signal.throwIfAborted();
          return receipt();
        },
        fetchJob: async () => {
          if (attempt === 2) controller.signal.throwIfAborted();
          return jobRecord({ status: "failed" });
        },
      },
    });
    await session.startScan();
    expect(session.getState().error).toBe("The scan could not be started.");
    await session.startScan();
    expect(session.getState()).toMatchObject({ phase: "unread",
      error: "The state of the job could not be read (no reason was given). The scan may still be running at the service, as job sj_scan_1." });
    await session.startScan();
    expect(session.getState().error).toBe(jobWithoutResultText("The scan", "failed"));
  });

  it("asks nothing about a job whose receipt is that of another one", async () => {
    const asked: string[] = [];
    const session = createModelScanJobSession({
      api: {
        submit: () => Promise.resolve(receipt({ status_route: "/api/models/scan/jobs/other" })),
        fetchJob: (route) => { asked.push(route); return Promise.resolve(jobRecord({ status: "running" })); },
      },
    });
    await session.startScan();
    expect([session.getState().phase, asked]).toEqual(["malformed", []]);
  });

  it("ignores a queued callback even if the scheduler cannot retract it", async () => {
    const requests: string[] = [];
    let cancellations = 0;
    const session = createModelScanJobSession({
      api: {
        submit: async () => receipt(),
        fetchJob: async (route) => { requests.push(route); return jobRecord({ status: "running" }); },
      },
      clearTimeoutFn: () => { cancellations++; },
      pollIntervalMs: 0,
    });
    await session.startScan();
    session.dispose();
    await new Promise(resolve => setTimeout(resolve, 0));
    expect(cancellations).toBe(1);
    expect(requests).toEqual([receipt().status_route]);
  });
});
