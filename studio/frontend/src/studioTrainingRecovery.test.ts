// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — retained Training Monitor recovery tests

import { createHash } from "node:crypto";
import { describe, expect, it } from "vitest";

import eventData from "./studioEventTrainingData.fixture.json";
import {
  decodeTrainingAttachment,
  decodeTrainingJobSummaries,
  decodeTrainingRecoveryStatus,
  decodeTrainingStopResult,
  observedTrainingConfig,
} from "./studioTrainingRecovery";

const retainedConfig = {
  schema_version: "studio.training-config.v1",
  dataset: "mnist",
  epochs: 4,
  batch_size: 32,
  lr: 0.001,
  hidden: [64],
  timesteps: 12,
  surrogate: "atan_surrogate",
  learn_beta: false,
  learn_threshold: false,
  max_grad_norm: 1,
  seed: 7,
};

describe("retained Training Monitor recovery", () => {
  it("retains empty, unfinished and historical inventories as distinct records", () => {
    const job = { job_id: "sj_new", status: "stopped", config: null };
    const [stopping, withoutFiles, historical] = decodeTrainingJobSummaries([
      { ...job, artifacts: null },
      { ...job, job_id: "sj_empty", status: "failed", artifacts: [] },
      { ...job, job_id: "sj_old" },
    ]);
    expect(stopping).toMatchObject({ status: "stopping", artifacts: null });
    expect(decodeTrainingRecoveryStatus({ ...job, artifacts: null }, job.job_id)).toBe("stopping");
    expect(decodeTrainingRecoveryStatus({ ...job, artifacts: [] }, job.job_id)).toBe("stopped");
    expect(decodeTrainingRecoveryStatus(job, job.job_id)).toBe("stopped");
    expect(withoutFiles?.artifacts).toEqual([]);
    expect(historical).not.toHaveProperty("artifacts");
  });

  it("keeps a run readable without publishing a partial or ambiguous file inventory", () => {
    const log = { relative_path: "training/events.jsonl", size_bytes: 0, sha256: createHash("sha256").digest("hex") };
    const run = { job_id: "sj_log", status: "completed", config: null };
    const [unreadable, duplicate, outside, nonfile, invalidPath] = decodeTrainingJobSummaries([
      { ...run, artifacts: [log, null] },
      { ...run, job_id: "sj_dupe", artifacts: [log, { ...log, size_bytes: 1 }] },
      { ...run, job_id: "sj_path", artifacts: [log, { ...log, relative_path: "../events.jsonl" }] },
      { ...run, job_id: "sj_type", artifacts: { log } },
      { ...run, job_id: "sj_name", artifacts: [{ ...log, relative_path: ["training/events.jsonl"] }] },
    ]);
    expect(unreadable).toEqual(run);
    expect(duplicate).not.toHaveProperty("artifacts");
    expect(outside).not.toHaveProperty("artifacts");
    expect(nonfile).not.toHaveProperty("artifacts");
    expect(invalidPath).not.toHaveProperty("artifacts");
  });

  it("refuses file sizes that lose bytes and digests that could not identify the content", () => {
    const log = { relative_path: "training/events.jsonl", size_bytes: 0, sha256: createHash("sha256").digest("hex") };
    const run = { status: "completed", config: null };
    const [valid, negative, rounded, short, array] = decodeTrainingJobSummaries([
      { ...run, job_id: "sj_log", artifacts: [{ ...log, private_note: "work in progress" }] },
      { ...run, job_id: "sj_negative", artifacts: [{ ...log, size_bytes: -1 }] },
      { ...run, job_id: "sj_lossy", artifacts: [{ ...log, size_bytes: Number.MAX_SAFE_INTEGER + 1 }] },
      { ...run, job_id: "sj_short", artifacts: [{ ...log, sha256: log.sha256.slice(1) }] },
      { ...run, job_id: "sj_array", artifacts: [{ ...log, sha256: [log.sha256] }] },
    ]);
    expect(valid?.artifacts).toEqual([log]);
    expect(negative).not.toHaveProperty("artifacts");
    expect(rounded).not.toHaveProperty("artifacts");
    expect(short).not.toHaveProperty("artifacts");
    expect(array).not.toHaveProperty("artifacts");
  });

  it("rejects malformed provenance and a status from another job", () => {
    expect(decodeTrainingJobSummaries([
      { job_id: "sj_old", status: "interrupted", config: null },
    ])[0]?.config).toBeNull();
    expect(observedTrainingConfig(null)).toBeNull();
    expect(decodeTrainingJobSummaries([
      { job_id: "sj_direct", status: "completed", config: { ...retainedConfig, hidden: [], max_grad_norm: 0 } },
    ])[0]?.config?.hidden).toEqual([]);
    expect(() => decodeTrainingJobSummaries([
      { job_id: "sj_bad", status: "completed", config: { ...retainedConfig, epochs: -1 } },
    ])).toThrow("invalid configuration");
    expect(() => decodeTrainingRecoveryStatus(
      { job_id: "sj_other", status: "completed" }, "sj_selected",
    )).toThrow("invalid");
    expect(() => decodeTrainingStopResult(
      { job_id: "sj_selected", status: "cancelled" }, "sj_selected",
    )).toThrow("invalid");
    expect(decodeTrainingStopResult(
      { job_id: "sj_selected", status: "unknown" }, "sj_selected",
    )).toBe("unknown");
  });

  it("refuses a null job id even beside a finished run, so an empty selection cannot match a row", () => {
    const finished = { job_id: "sj_finished", status: "completed", config: null, artifacts: [] };
    expect(decodeTrainingJobSummaries([finished])).toEqual([finished]);
    expect(() => decodeTrainingJobSummaries([finished, { ...finished, job_id: null }]))
      .toThrow("Training job list contains an invalid record");
  });

  it("refuses a list of runs that is no list", () => {
    expect(() => decodeTrainingJobSummaries({ jobs: [] })).toThrow("Training job list is invalid");
  });

  it.each([
    ["no document", null], ["no name", { status: "completed", config: null }],
    ["a name that leads elsewhere", { job_id: "sj_1/../sj_2", status: "completed", config: null }],
    ["a status nobody knows", { job_id: "sj_1", status: "queued", config: null }],
  ])("refuses a list with a run that has %s", (_, row) => {
    expect(() => decodeTrainingJobSummaries([row])).toThrow("Training job list contains an invalid record");
  });

  // A list of one word reads like that word once it is made into text.
  it.each([["a list", ["completed"]], ["nothing", undefined], ["a number", 1]])("refuses %s in the place of a run's status, wherever it is read", (_, status) => {
    const answer = { job_id: "sj_1", status, config: null };

    expect(() => decodeTrainingJobSummaries([answer])).toThrow("Training job list contains an invalid record");
    expect(() => decodeTrainingRecoveryStatus(answer, "sj_1")).toThrow("Selected training job status is invalid");
    expect(() => decodeTrainingStopResult(answer, "sj_1")).toThrow("Training stop outcome is invalid");
  });

  const [source, begun] = ["sj_00000000000000a1", "sj_00000000000000a2"];
  const attached = { source_job_id: source, job_id: begun, status: "running", architecture_fingerprint: "0f" };

  it.each([
    ["a legacy warm start without a mode", "warm_start", attached],
    ["an explicit warm start", "warm_start", { ...attached, mode: "warm_start" }],
    ["an exact resume", "exact_resume", { ...attached, mode: "exact_resume" }],
  ] as const)("reads a weight attachment for %s", (_, mode, answer) => {
    expect(decodeTrainingAttachment(answer, source, mode)).toEqual(answer);
  });

  // The service of this repository gives none of these answers, so they are written here as what they are: wrong data.
  it.each([
    ["weights of another run", "warm_start", { ...attached, source_job_id: "sj_00000000000000a3" }],
    ["no name of the new run", "warm_start", { ...attached, job_id: 7 }],
    ["a list in the place of that name", "warm_start", { ...attached, job_id: [begun] }],
    ["an empty name of the new run", "warm_start", { ...attached, job_id: "" }],
    ["a blank name of the new run", "warm_start", { ...attached, job_id: "   " }],
    ["a name the service does not give", "warm_start", { ...attached, job_id: `${begun}/..` }],
    ["the name of the run the weights come from", "exact_resume", { ...attached, job_id: source, mode: "exact_resume" }],
    ["a run that has not begun", "warm_start", { ...attached, status: "queued" }],
    ["another mode", "warm_start", { ...attached, mode: "exact_resume" }],
    ["an unsaid mode of an exact resume", "exact_resume", attached],
    ["no document", "warm_start", null],
  ] as const)("refuses a weight attachment with %s", (_, mode, answer) => {
    expect(() => decodeTrainingAttachment(answer, source, mode))
      .toThrow("Training attachment response does not identify the requested operation");
  });

  it("reads a conversion run's recorded kind and refuses cell settings it never used", () => {
    const conversion: Record<string, unknown> = { ...retainedConfig, model_kind: "qcfs_conversion" };
    delete conversion.surrogate;
    delete conversion.learn_beta;
    delete conversion.learn_threshold;
    const [row] = decodeTrainingJobSummaries([{ job_id: "sj_conv", status: "completed", config: conversion }]);
    expect(row?.config?.model_kind).toBe("qcfs_conversion");
    const observed = observedTrainingConfig(row?.config ?? null);
    expect(observed?.model_kind).toBe("qcfs_conversion");
    expect(observed?.surrogate).toBe("atan_surrogate");
    const [targeted] = decodeTrainingJobSummaries([
      { job_id: "sj_target", status: "completed", config: { ...conversion, target_profile: "loihi2" } },
    ]);
    expect(observedTrainingConfig(targeted?.config ?? null)?.target_profile).toBe("loihi2");
    expect(observedTrainingConfig(retainedConfig as never)).not.toHaveProperty("model_kind");
    for (const bad of [
      { ...conversion, surrogate: "atan_surrogate" },
      { ...conversion, dataset: "shd" },
      { ...conversion, model_kind: "ann" },
      { ...retainedConfig, model_kind: "spiking" },
      { ...retainedConfig, target_profile: "loihi2" },
      { ...conversion, target_profile: "" },
    ]) {
      expect(() => decodeTrainingJobSummaries([{ job_id: "sj_bad", status: "completed", config: bad }]))
        .toThrow("invalid configuration");
    }
  });
});

describe("retained event training input", () => {
  it("carries the portable input and replay settings into recovered provenance", () => {
    const training = { ...retainedConfig, dataset: "nmnist", timesteps: 4,
      max_grad_norm: 0, event_data: eventData };
    const jobs = decodeTrainingJobSummaries([
      { job_id: "sj_event", status: "completed", config: training },
    ]);
    expect(observedTrainingConfig(jobs[0]?.config ?? null)).toMatchObject({
      event_data: eventData, seed: 7, max_grad_norm: 0,
    });
  });

  it("carries the stored criterion, without the server's digest, into recovered provenance", () => {
    const stored = { metric: "val_accuracy", threshold: 0.5, rationale: "above chance",
      schema_version: "studio.training-preregistration.v1", sha256: "b".repeat(64) };
    const jobs = decodeTrainingJobSummaries([
      { job_id: "sj_criterion", status: "completed", config: { ...retainedConfig, preregistration: stored } },
    ]);
    expect(observedTrainingConfig(jobs[0]?.config ?? null)?.preregistration)
      .toEqual({ metric: "val_accuracy", threshold: 0.5, rationale: "above chance" });
    const plain = decodeTrainingJobSummaries([{ job_id: "sj_plain", status: "completed", config: retainedConfig }]);
    expect(observedTrainingConfig(plain[0]?.config ?? null)).not.toHaveProperty("preregistration");
  });

  it("refuses retained event runs with absent or mismatched portable input", () => {
    expect(() => decodeTrainingJobSummaries([
      { job_id: "sj_event", status: "completed", config: { ...retainedConfig, dataset: "nmnist" } },
    ])).toThrow("invalid configuration");
    expect(() => decodeTrainingJobSummaries([
      { job_id: "sj_event", status: "completed", config: {
        ...retainedConfig, dataset: "shd", timesteps: 4, event_data: eventData,
      } },
    ])).toThrow("invalid configuration");
  });
});
