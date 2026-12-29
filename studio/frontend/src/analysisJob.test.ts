// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Analysis job session/policy tests
import { describe, expect, it } from "vitest";

import type { AnalysisJobReceipt, StudioJobRecord } from "./api/client";
import {
  analysisJobPhaseLabel,
  canSubmitAnalysisJob,
  initialAnalysisJobState,
  isAnalysisJobBusy,
  reduceAnalysisJob,
  type AnalysisJobEvent,
  type AnalysisJobPhase,
} from "./analysisJob";
import { jobWithoutResultText } from "./jobWithoutResult";

/**
 * Build a job record in the given status.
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
    job_id: "sj_a1",
    kind: "analysis",
    owner: "studio",
    request_id: null,
    result: null,
    started_at_utc: null,
    training_config: null,
    ...overrides,
  };
}

/**
 * Build a submit receipt for an f-I curve job.
 *
 * @param overrides - The fields to change.
 * @returns The receipt.
 */
function receipt(overrides: Partial<AnalysisJobReceipt> = {}): AnalysisJobReceipt {
  return {
    analysis: "fi_curve",
    execution_mode: "async_job",
    job: jobRecord({ status: "pending" }),
    job_id: "sj_a1",
    schema_version: "studio.analysis.job.v1",
    status_route: "/api/analysis/jobs/sj_a1",
    ...overrides,
  };
}

const fiResult = {
  analysis_metadata: {
    analysis_type: "fi_curve",
    evidence_classification: "analysis",
    input_sha256: "a".repeat(64),
    output_keys: ["currents", "rates"],
    result_sha256: "b".repeat(64),
    schema_version: "studio.analysis-result.v1",
    source: "model",
    status: "completed",
  },
  currents: [0, 1],
  rates: [0, 5],
};

describe("reduceAnalysisJob", () => {
  it("keeps the state when an event arrives that this page does not know", () => {
    const state = reduceAnalysisJob(initialAnalysisJobState(), { type: "submit_started", analysis: "fi_curve" });
    const later = JSON.parse('{"type":"paused_by_operator","phase":"completed"}') as AnalysisJobEvent;
    expect(reduceAnalysisJob(state, later)).toBe(state);
  });

  it("blocks duplicate submit while busy and clears prior result on restart", () => {
    let state = reduceAnalysisJob(initialAnalysisJobState(), {
      type: "submit_started",
      analysis: "fi_curve",
    });
    state = reduceAnalysisJob(state, {
      type: "submit_succeeded",
      receipt: receipt(),
    });
    state = reduceAnalysisJob(state, {
      type: "poll",
      record: jobRecord({
        status: "completed",
        result: fiResult,
        finished_at_utc: "2026-07-19T00:01:00Z",
      }),
    });
    expect(state.phase).toBe("completed");
    expect(state.result).not.toBeNull();

    const restart = reduceAnalysisJob(state, {
      type: "submit_started",
      analysis: "heatmap",
    });
    expect(restart.phase).toBe("submitting");
    expect(restart.result).toBeNull();
    expect(isAnalysisJobBusy(restart.phase)).toBe(true);
    expect(canSubmitAnalysisJob(restart)).toBe(false);
    expect(
      reduceAnalysisJob(restart, {
        type: "submit_started",
        analysis: "heatmap",
      }).phase,
    ).toBe("submitting");
  });

  it("fails on terminal failure, and calls a job whose state was refused neither failed nor running", () => {
    let state = reduceAnalysisJob(initialAnalysisJobState(), {
      type: "submit_started",
      analysis: "fi_curve",
    });
    state = reduceAnalysisJob(state, {
      type: "submit_succeeded",
      receipt: receipt(),
    });
    const failed = reduceAnalysisJob(state, {
      type: "poll",
      record: jobRecord({ status: "failed", error: "budget_exceeded" }),
    });
    expect(failed.phase).toBe("failed");
    expect(failed.error).toBe("budget_exceeded");
    expect(failed.result).toBeNull();

    const redacted = reduceAnalysisJob(state, {
      type: "poll_refused",
      message: "boom /home/anulum/secret",
    });
    expect(redacted).toMatchObject({ phase: "unread", jobId: state.jobId, result: null });
    expect([analysisJobPhaseLabel(redacted.phase), canSubmitAnalysisJob(redacted)]).toEqual(["state not read", true]);
    expect(redacted.error).toContain("[path]");
    expect(redacted.error).not.toContain("/home/anulum");
  });

  it.each([
    ["cancelled", null, "The analysis was cancelled."],
    ["timed_out", null, "The analysis took longer than the service allows and was stopped."],
    ["failed", null, "The analysis failed, and the service gave no reason."],
    ["failed", "  ", "The analysis failed, and the service gave no reason."],
    ["failed", " The model has no such parameter. ", "The model has no such parameter."],
  ] as const)("says why a job that is %s with the message %j has no result", (status, error, said) => {
    let state = reduceAnalysisJob(initialAnalysisJobState(), { type: "submit_started", analysis: "fi_curve" });
    state = reduceAnalysisJob(state, { type: "submit_succeeded", receipt: receipt() });
    state = reduceAnalysisJob(state, { type: "poll", record: jobRecord({ status, error }) });
    expect(state).toMatchObject({ phase: status, error: said, result: null });
    expect(canSubmitAnalysisJob(state)).toBe(true);
  });

  it.each<[AnalysisJobPhase, string]>([
    ["idle", "idle"], ["submitting", "submitting"], ["pending", "pending"], ["running", "running"], ["completed", "completed"],
    ["failed", "failed"], ["cancelled", "cancelled"], ["timed_out", "timed_out"], ["interrupted", "interrupted"], ["unknown", "unknown"],
    // A state that was not read, and an answer that makes no sense, are told in the reader's words.
    ["unread", "state not read"], ["malformed", "invalid"],
  ])("calls the phase %s %s", (phase, said) => {
    expect(analysisJobPhaseLabel(phase)).toBe(said);
  });

  it("calls a phase it does not know by the name it came with", () => {
    expect(analysisJobPhaseLabel("resting" as AnalysisJobPhase)).toBe("resting");
  });

  it.each(["interrupted", "unknown"] as const)(
    "keeps a recovered %s job distinct from successful completion",
    (status) => {
      let state = reduceAnalysisJob(initialAnalysisJobState(), {
        type: "submit_started",
        analysis: "fi_curve",
      });
      state = reduceAnalysisJob(state, { type: "submit_succeeded", receipt: receipt() });
      state = reduceAnalysisJob(state, {
        type: "poll",
        record: jobRecord({ status, result: fiResult }),
      });
      expect(state.phase).toBe(status);
      expect(state.error).toBe(jobWithoutResultText("The analysis", status));
      expect(state.result).toBeNull();
      expect(isAnalysisJobBusy(state.phase)).toBe(status === "unknown");
      expect(canSubmitAnalysisJob(state)).toBe(status === "interrupted");
    },
  );

  it.each([
    ["no result", null, "analysis_result_not_object"],
    ["a result that does not say what it is", { schema_version: "nope" }, "analysis_metadata_missing"],
    ["fewer rates than currents", { ...fiResult, rates: [0] }, "fi_curve_length_mismatch"],
  ] as const)("shows nothing of a completed job that brings %s", (_name, result, error) => {
    let state = reduceAnalysisJob(initialAnalysisJobState(), { type: "submit_started", analysis: "fi_curve" });
    state = reduceAnalysisJob(state, { type: "submit_succeeded", receipt: receipt() });
    state = reduceAnalysisJob(state, { type: "poll", record: jobRecord({ status: "completed", result }) });
    expect(state).toMatchObject({ phase: "malformed", error, result: null });
    expect(canSubmitAnalysisJob(state)).toBe(true);
  });

  it("follows a job that runs already when its receipt comes, and refuses the receipt of another analysis", () => {
    const asked = reduceAnalysisJob(initialAnalysisJobState(), { type: "submit_started", analysis: "fi_curve" });
    expect(reduceAnalysisJob(asked, { type: "submit_succeeded", receipt: receipt({ job: jobRecord({ status: "running" }) }) }))
      .toMatchObject({ phase: "running", jobId: "sj_a1", error: null });

    const other = reduceAnalysisJob(asked, { type: "submit_succeeded", receipt: receipt({ analysis: "heatmap" }) });
    expect(other).toMatchObject({ phase: "malformed", analysis: "fi_curve", jobId: null, statusRoute: null });
    expect(other.error).toBeTruthy();
    expect(canSubmitAnalysisJob(other)).toBe(true);
  });

  it("takes neither a receipt nor a result for an analysis that was never asked for", () => {
    const missing = { phase: "malformed", error: "analysis_job_session_kind_missing", result: null };
    expect(reduceAnalysisJob(initialAnalysisJobState(), { type: "submit_succeeded", receipt: receipt() }))
      .toEqual({ ...initialAnalysisJobState(), ...missing });
    const adopted = { ...initialAnalysisJobState(), jobId: "sj_a1" };
    expect(reduceAnalysisJob(adopted, { type: "poll", record: jobRecord({ status: "completed", result: fiResult }) }))
      .toEqual({ ...adopted, ...missing });
  });

  it("rejects poll id/kind mismatch as malformed without success result", () => {
    let state = reduceAnalysisJob(initialAnalysisJobState(), {
      type: "submit_started",
      analysis: "fi_curve",
    });
    state = reduceAnalysisJob(state, {
      type: "submit_succeeded",
      receipt: receipt(),
    });
    const wrong = reduceAnalysisJob(state, {
      type: "poll",
      record: jobRecord({ status: "running", job_id: "sj_other" }),
    });
    expect(wrong.phase).toBe("malformed");
    expect(wrong.error).toBe("analysis_poll_job_id_mismatch");
    expect(wrong.result).toBeNull();
  });
});
