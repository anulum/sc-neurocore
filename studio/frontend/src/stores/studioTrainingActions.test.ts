// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio training actions against a mocked server, event stream and clock

import { createStore } from "zustand/vanilla";
import { afterEach, describe, expect, it, vi } from "vitest";

import {
  attachTrainingWeights,
  attachTrainingWeightsLive,
  downloadTrainingCheckpoint,
  fetchStudioJobArtifact,
  fetchTrainingJobs,
  importTrainingCheckpoint,
  restoreTrainingWeights,
} from "../api/client";
import { connectStudioTrainingEventSource } from "../studioTrainingStream";
import { parseTrainingCheckpointPayload } from "../trainingCheckpoint";
import { trainingCheckpointExportPlan, trainingWeightRestoreVerificationExportPlan } from "../trainingExports";
import { verifyTrainingWeightArtifactBlob } from "../trainingRestore";
import {
  trainingCheckpointImportedState,
  trainingWeightLiveAttachLoadedState,
  trainingWeightMaterializationLoadedState,
  trainingWeightRestoreVerificationLoadedState,
} from "../trainingStoreState";
import { studioInitialData } from "./studioInitialState";
import { createStudioStoreActions } from "./studioStoreActions";
import { createStudioEquationIrActions } from "./studioEquationIrActions";
import { createStudioTrainingActions, type StudioTrainingActionBinding } from "./studioTrainingActions";
import type { StudioState } from "./studioTypes";

vi.mock("../api/client", async () => {
  const actual = await vi.importActual<typeof import("../api/client")>("../api/client");
  return {
    ...actual,
    attachTrainingWeights: vi.fn(),
    attachTrainingWeightsLive: vi.fn(),
    downloadTrainingCheckpoint: vi.fn(),
    fetchStudioJobArtifact: vi.fn(),
    fetchTrainingJobs: vi.fn(),
    fetchTrainingStatus: vi.fn(),
    importTrainingCheckpoint: vi.fn(),
    restoreTrainingWeights: vi.fn(),
  };
});
vi.mock("../studioTrainingStream", async () => {
  const actual = await vi.importActual<typeof import("../studioTrainingStream")>("../studioTrainingStream");
  return { ...actual, connectStudioTrainingEventSource: vi.fn() };
});
vi.mock("../trainingCheckpoint", async () => {
  const actual = await vi.importActual<typeof import("../trainingCheckpoint")>("../trainingCheckpoint");
  return { ...actual, parseTrainingCheckpointPayload: vi.fn() };
});
vi.mock("../trainingExports", async () => {
  const actual = await vi.importActual<typeof import("../trainingExports")>("../trainingExports");
  return { ...actual, trainingCheckpointExportPlan: vi.fn(), trainingWeightRestoreVerificationExportPlan: vi.fn() };
});
vi.mock("../trainingRestore", async () => {
  const actual = await vi.importActual<typeof import("../trainingRestore")>("../trainingRestore");
  return { ...actual, verifyTrainingWeightArtifactBlob: vi.fn() };
});

afterEach(() => {
  vi.useRealTimers();
  vi.resetAllMocks();
});

type StreamHandlers = Parameters<typeof connectStudioTrainingEventSource>[1];

/** The event streams the actions opened, newest last, each with its handlers and its close. */
const streams: { jobId: string; handlers: StreamHandlers; close: ReturnType<typeof vi.fn> }[] = [];

/** Record every stream the actions open instead of connecting. */
function recordStreams(): void {
  streams.length = 0;
  vi.mocked(connectStudioTrainingEventSource).mockImplementation((jobId: string, handlers: StreamHandlers) => {
    const close = vi.fn();
    streams.push({ jobId, handlers, close });
    return { close } as unknown as ReturnType<typeof connectStudioTrainingEventSource>;
  });
}

/** The newest stream's handlers. */
function latestStream() {
  const stream = streams.at(-1);
  if (stream === undefined) throw new Error("no stream was opened");
  return stream;
}

/** A store with the real actions over the initial data; the training binding is kept for its release hook. */
function studioStore() {
  const held: { binding?: StudioTrainingActionBinding } = {};
  const store = createStore<StudioState>((set, get) => {
    const binding = createStudioTrainingActions(set, get);
    held.binding = binding;
    return {
      ...studioInitialData, ...createStudioStoreActions(set, get), ...createStudioEquationIrActions(set, get),
      ...binding.actions,
    };
  });
  if (held.binding === undefined) throw new Error("the store was not built");
  return { store, release: held.binding.releaseTrainingSession };
}

/** A promise the test settles. */
function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (error: Error) => void;
  const promise = new Promise<T>((ok, fail) => { resolve = ok; reject = fail; });
  return { promise, resolve, reject };
}

/** A server answer of the type the mocked function resolves to. */
function answer<F extends (...args: never[]) => Promise<unknown>>(_: F, value: object): Awaited<ReturnType<F>> {
  return value as Awaited<ReturnType<F>>;
}


describe("checkpoints", () => {
  it("exports nothing without a job, writes the checkpoint of one, and reports a refusal", async () => {
    const { store } = studioStore();
    await store.getState().exportTrainingCheckpoint();
    expect(downloadTrainingCheckpoint).not.toHaveBeenCalled();
    store.setState({ trainingJobId: "sj_1" });
    const writeExport = vi.fn();
    vi.mocked(downloadTrainingCheckpoint).mockResolvedValueOnce(new Blob(["{}"]));
    vi.mocked(trainingCheckpointExportPlan).mockReturnValueOnce({ writeExport } as unknown as ReturnType<typeof trainingCheckpointExportPlan>);
    await store.getState().exportTrainingCheckpoint();
    expect(writeExport).toHaveBeenCalledOnce();
    vi.mocked(downloadTrainingCheckpoint).mockRejectedValueOnce(new Error(""));
    await store.getState().exportTrainingCheckpoint();
    expect(store.getState().error).toBe("Training checkpoint export failed");
  });

  it("imports a checkpoint into the training configuration, and reports one it cannot read", async () => {
    const { store } = studioStore();
    const imported = answer(importTrainingCheckpoint, { config: { epochs: 3 } });
    vi.mocked(parseTrainingCheckpointPayload).mockReturnValueOnce({} as ReturnType<typeof parseTrainingCheckpointPayload>);
    vi.mocked(importTrainingCheckpoint).mockResolvedValueOnce(imported);
    const before = store.getState().trainingConfig;
    await store.getState().importTrainingCheckpointText("{}");
    expect(store.getState()).toMatchObject(trainingCheckpointImportedState(before, imported));
    vi.mocked(parseTrainingCheckpointPayload).mockImplementationOnce(() => { throw new Error(""); });
    await store.getState().importTrainingCheckpointText("not json");
    expect(store.getState().error).toBe("Training checkpoint import failed");
  });
});

describe("restored weights", () => {
  const PLAN = { source_job_id: "sj_1", weights_artifact: { relative_path: "weights.npz" } };

  it("verifies nothing without a restore plan", async () => {
    const { store } = studioStore();
    await store.getState().verifyTrainingWeightRestoreArtifact();
    expect(store.getState().error).toBe("No training weight restore plan is available.");
  });

  it("verifies the planned artifact, and reports a failed verification", async () => {
    const { store } = studioStore();
    store.setState({ trainingWeightRestorePlan: PLAN as unknown as StudioState["trainingWeightRestorePlan"] });
    const verification = { verified: true } as unknown as Awaited<ReturnType<typeof verifyTrainingWeightArtifactBlob>>;
    vi.mocked(fetchStudioJobArtifact).mockResolvedValue(answer(fetchStudioJobArtifact, {}));
    vi.mocked(verifyTrainingWeightArtifactBlob).mockResolvedValueOnce(verification);
    await store.getState().verifyTrainingWeightRestoreArtifact();
    expect(fetchStudioJobArtifact).toHaveBeenCalledWith("sj_1", "weights.npz");
    expect(store.getState()).toMatchObject(trainingWeightRestoreVerificationLoadedState(verification));
    vi.mocked(verifyTrainingWeightArtifactBlob).mockRejectedValueOnce(new Error(""));
    await store.getState().verifyTrainingWeightRestoreArtifact();
    expect(store.getState().error).toBe("Training weight artefact verification failed");
  });

  it("exports a verification only when there is one, and reports a write that fails", () => {
    const { store } = studioStore();
    vi.mocked(trainingWeightRestoreVerificationExportPlan).mockReturnValueOnce({ available: false, message: "Verify first." } as unknown as ReturnType<typeof trainingWeightRestoreVerificationExportPlan>);
    store.getState().exportTrainingWeightRestoreVerification();
    expect(store.getState().error).toBe("Verify first.");
    const writeExport = vi.fn();
    vi.mocked(trainingWeightRestoreVerificationExportPlan).mockReturnValueOnce({ available: true, writeExport } as unknown as ReturnType<typeof trainingWeightRestoreVerificationExportPlan>);
    store.getState().exportTrainingWeightRestoreVerification();
    expect(writeExport).toHaveBeenCalledOnce();
    expect(store.getState().error).toBeNull();
    vi.mocked(trainingWeightRestoreVerificationExportPlan).mockReturnValueOnce({ available: true, writeExport: () => { throw new Error(""); } } as unknown as ReturnType<typeof trainingWeightRestoreVerificationExportPlan>);
    store.getState().exportTrainingWeightRestoreVerification();
    expect(store.getState().error).toBe("Training weight restore verification export failed");
  });

  it("materializes a job's weights, and asks for a job first", async () => {
    const { store } = studioStore();
    await store.getState().materializeTrainingWeights();
    expect(store.getState().error).toBe("No completed training job is available.");
    store.setState({ trainingJobId: "sj_1", error: null });
    const materialization = answer(restoreTrainingWeights, { source_job_id: "sj_1" });
    vi.mocked(restoreTrainingWeights).mockResolvedValueOnce(materialization).mockRejectedValueOnce(new Error(""));
    await store.getState().materializeTrainingWeights();
    expect(store.getState()).toMatchObject(trainingWeightMaterializationLoadedState(materialization));
    await store.getState().materializeTrainingWeights();
    expect(store.getState().error).toBe("Training weight materialization failed");
  });

  it("attaches weights live to a running job from a verified source, and asks for both first", async () => {
    const { store } = studioStore();
    await store.getState().liveAttachTrainingWeights();
    expect(store.getState().error).toBe("A running target job and a verified source are required.");
    store.setState({
      trainingJobId: "sj_2",
      trainingWeightMaterialization: { source_job_id: "sj_1" } as unknown as StudioState["trainingWeightMaterialization"],
    });
    const attached = answer(attachTrainingWeightsLive, { attached: true });
    vi.mocked(attachTrainingWeightsLive).mockResolvedValueOnce(attached).mockRejectedValueOnce(new Error(""));
    await store.getState().liveAttachTrainingWeights();
    expect(attachTrainingWeightsLive).toHaveBeenCalledWith("sj_2", "sj_1");
    expect(store.getState()).toMatchObject(trainingWeightLiveAttachLoadedState(attached));
    await store.getState().liveAttachTrainingWeights();
    expect(store.getState().error).toBe("Training weight live attach failed");
  });
});

describe("attaching weights to a new run", () => {
  it("asks for a completed job, and attaches nothing while a run is busy", async () => {
    const { store } = studioStore();
    await store.getState().attachTrainingWeights();
    expect(store.getState().error).toBe("No completed training job is available.");
    store.setState({ trainingJobId: "sj_1", trainingStatus: "running" });
    await store.getState().attachTrainingWeights();
    expect(attachTrainingWeights).not.toHaveBeenCalled();
  });

  it.each([
    ["warm_start", { source_job_id: "sj_1", job_id: "sj_2", status: "running" }],
    ["warm_start", { source_job_id: "sj_1", job_id: "sj_2", status: "running", mode: "warm_start" }],
    ["exact_resume", { source_job_id: "sj_1", job_id: "sj_2", status: "running", mode: "exact_resume" }],
  ] as const)("starts the %s run the server attaches and follows it", async (mode, response) => {
    const { store } = studioStore();
    recordStreams();
    store.setState({ trainingJobId: "sj_1", trainingStatus: "completed" });
    vi.mocked(attachTrainingWeights).mockResolvedValue(answer(attachTrainingWeights, response));
    vi.mocked(fetchTrainingJobs).mockResolvedValue(answer(fetchTrainingJobs, []));
    await store.getState().attachTrainingWeights(mode);
    expect(store.getState().trainingJobId).toBe("sj_2");
    expect(store.getState().trainingStatus).toBe("running");
    expect(latestStream().jobId).toBe("sj_2");
  });

  it.each([
    ["warm_start", { source_job_id: "sj_other", job_id: "sj_2", status: "running" }],
    ["warm_start", { source_job_id: "sj_1", job_id: 7, status: "running" }],
    ["warm_start", { source_job_id: "sj_1", job_id: "", status: "running" }],
    ["warm_start", { source_job_id: "sj_1", job_id: "sj_2", status: "queued" }],
    ["warm_start", { source_job_id: "sj_1", job_id: "sj_2", status: "running", mode: "exact_resume" }],
    ["exact_resume", { source_job_id: "sj_1", job_id: "sj_2", status: "running" }],
  ] as const)("refuses an attachment (%s) the server did not make as asked, and restores the status", async (mode, response) => {
    const { store } = studioStore();
    store.setState({ trainingJobId: "sj_1", trainingStatus: "completed" });
    vi.mocked(attachTrainingWeights).mockResolvedValue(answer(attachTrainingWeights, response));
    await store.getState().attachTrainingWeights(mode);
    expect(store.getState().error).toBe("Training attachment response does not identify the requested operation");
    expect(store.getState().trainingStatus).toBe("completed");
  });

  it("only lists the jobs when the attachment was outdated, and drops an outdated refusal", async () => {
    const { store, release } = studioStore();
    store.setState({ trainingJobId: "sj_1", trainingStatus: "completed" });
    vi.mocked(fetchTrainingJobs).mockResolvedValue(answer(fetchTrainingJobs, []));
    const answered = deferred<Awaited<ReturnType<typeof attachTrainingWeights>>>();
    vi.mocked(attachTrainingWeights).mockReturnValueOnce(answered.promise);
    const attach = store.getState().attachTrainingWeights();
    release();
    answered.resolve(answer(attachTrainingWeights, { source_job_id: "sj_1", job_id: "sj_2", status: "running" }));
    await attach;
    expect(fetchTrainingJobs).toHaveBeenCalled();
    expect(store.getState().trainingJobId).toBe("sj_1");
    store.setState({ trainingStatus: "completed" });
    const refused = deferred<Awaited<ReturnType<typeof attachTrainingWeights>>>();
    vi.mocked(attachTrainingWeights).mockReturnValueOnce(refused.promise);
    const late = store.getState().attachTrainingWeights();
    release();
    refused.reject(new Error("late"));
    await late;
    expect(store.getState().error).toBeNull();
  });
});
