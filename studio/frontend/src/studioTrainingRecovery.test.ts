// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — retained Training Monitor recovery tests

import { afterEach, describe, expect, it, vi } from "vitest";

import eventData from "./studioEventTrainingData.fixture.json";
import { setStudioAuthToken } from "./api/client";
import { useStudioStore } from "./stores/studio";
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
const originalState = useStudioStore.getState();

afterEach(() => {
  setStudioAuthToken(null);
  useStudioStore.setState(originalState, true);
  vi.unstubAllGlobals();
});

describe("retained Training Monitor recovery", () => {
  it("rejects malformed provenance and a status from another job", () => {
    expect(decodeTrainingJobSummaries([
      { job_id: "sj_old", status: "interrupted", config: null },
    ])[0]?.config).toBeNull();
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
    ["warm_start", attached], ["warm_start", { ...attached, mode: "warm_start" }], ["exact_resume", { ...attached, mode: "exact_resume" }],
  ] as const)("reads a weight attachment that answers a %s", (mode, answer) => {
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

  it("loads the retained list, selects the newest job and replays authenticated SSE", async () => {
    useStudioStore.setState({
      trainingJobId: null,
      trainingStatus: "idle",
      trainingEpochs: [],
      trainingJobs: [],
      trainingObservedConfig: null,
    });
    const editableConfig = useStudioStore.getState().trainingConfig;
    setStudioAuthToken("viewer-token");
    const fetcher = vi.fn(async (input: string | URL | Request, _init?: RequestInit) => {
      if (typeof input !== "string") throw new Error("Expected a relative Studio route");
      const path = input;
      if (path === "/api/training/jobs") {
        return new Response(JSON.stringify([
          { job_id: "sj_old", status: "interrupted", config: null },
          { job_id: "sj_recent", status: "completed", config: retainedConfig },
        ]), { status: 200 });
      }
      if (path === "/api/training/status/sj_recent") {
        return new Response(JSON.stringify({ job_id: "sj_recent", status: "completed" }), { status: 200 });
      }
      if (path === "/api/training/status/sj_old") {
        return new Response(JSON.stringify({ job_id: "sj_old", status: "interrupted" }), { status: 200 });
      }
      if (path === "/api/training/stream/sj_recent") {
        return new Response('data: {"event":"epoch","data":{"epoch":1,"train_loss":0.2,"train_accuracy":0.8,"val_loss":0.3,"val_accuracy":0.7}}\n\ndata: {"event":"completed"}\n\n', {
          headers: { "content-type": "text/event-stream" },
        });
      }
      if (path === "/api/training/stream/sj_old") {
        return new Response('data: {"event":"interrupted"}\n\n', {
          headers: { "content-type": "text/event-stream" },
        });
      }
      throw new Error(`Unexpected route ${path}`);
    });
    vi.stubGlobal("fetch", fetcher);

    await useStudioStore.getState().loadTrainingJobs();
    await vi.waitFor(() => {
      expect(useStudioStore.getState().trainingEpochs.map((epoch) => epoch.epoch)).toEqual([1]);
    });

    const state = useStudioStore.getState();
    expect(state.trainingJobs.map((job) => job.job_id)).toEqual(["sj_old", "sj_recent"]);
    expect(state.trainingJobId).toBe("sj_recent");
    expect(state.trainingStatus).toBe("completed");
    expect(state.trainingObservedConfig?.dataset).toBe("mnist");
    expect(state.trainingConfig).toEqual(editableConfig);
    expect(state.trainingExperimentKey).toBeNull();
    await useStudioStore.getState().selectTrainingJob("sj_old");
    await vi.waitFor(() => { expect(useStudioStore.getState().trainingStatus).toBe("interrupted"); });
    expect(useStudioStore.getState().trainingObservedConfig).toBeNull();
    expect(useStudioStore.getState().trainingConfig).toEqual(editableConfig);
    for (const [path, init] of fetcher.mock.calls) {
      expect(init?.headers).toMatchObject({ Authorization: "Bearer viewer-token" });
      expect(path).toMatch(/^\/api\/training\//);
    }
  });

  it("reconnects the selected job after a transport failure when runs are refreshed", async () => {
    useStudioStore.setState({
      trainingJobId: null, trainingStatus: "idle", trainingEpochs: [],
      trainingJobs: [], trainingObservedConfig: null,
    });
    let streamRequests = 0;
    const fetcher = vi.fn(async (input: string | URL | Request) => {
      if (typeof input !== "string") throw new Error("Expected a relative Studio route");
      if (input === "/api/training/jobs") {
        return new Response(JSON.stringify([
          { job_id: "sj_running", status: "running", config: retainedConfig },
        ]), { status: 200 });
      }
      if (input === "/api/training/status/sj_running") {
        return new Response(JSON.stringify({ job_id: "sj_running", status: "running" }), { status: 200 });
      }
      if (input === "/api/training/stream/sj_running") {
        streamRequests += 1;
        return streamRequests === 1
          ? new Response(null, { status: 503 })
          : new Response('data: {"event":"completed"}\n\n', {
            headers: { "content-type": "text/event-stream" },
          });
      }
      throw new Error(`Unexpected route ${input}`);
    });
    vi.stubGlobal("fetch", fetcher);

    await useStudioStore.getState().loadTrainingJobs();
    await vi.waitFor(() => { expect(useStudioStore.getState().trainingStatus).toBe("disconnected"); });
    await useStudioStore.getState().loadTrainingJobs();
    await vi.waitFor(() => { expect(useStudioStore.getState().trainingStatus).toBe("completed"); });

    expect(useStudioStore.getState().trainingJobId).toBe("sj_running");
    expect(streamRequests).toBe(2);
  });

  it("keeps a terminal Stop response instead of falsely reporting stopping", async () => {
    useStudioStore.setState({ trainingJobId: "sj_finished", trainingStatus: "unknown" });
    const fetcher = vi.fn(async (_input: string | URL | Request, _init?: RequestInit) => new Response(JSON.stringify({
      job_id: "sj_finished", status: "completed",
    }), { status: 200 }));
    vi.stubGlobal("fetch", fetcher);

    await useStudioStore.getState().stopTraining();

    expect(useStudioStore.getState().trainingStatus).toBe("completed");
    expect(fetcher.mock.calls[0]?.[0]).toBe("/api/training/stop");
  });

  it("does not let a delayed Stop reply overwrite a newer terminal event", async () => {
    useStudioStore.setState({ trainingJobId: "sj_finished", trainingStatus: "running" });
    let answer: (response: Response) => void = () => { throw new Error("Stop request missing"); };
    const fetcher = vi.fn(() => new Promise<Response>((resolve) => { answer = resolve; }));
    vi.stubGlobal("fetch", fetcher);

    const pending = useStudioStore.getState().stopTraining();
    useStudioStore.setState({ trainingStatus: "completed" });
    answer(new Response(JSON.stringify({ job_id: "sj_finished", status: "stopping" })));
    await pending;

    expect(useStudioStore.getState().trainingStatus).toBe("completed");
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
