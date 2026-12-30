// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Saving and reopening Studio experiments
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, describe, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "./candidateTestServer";
import { seedFromInput } from "./simulationSeed";
import { useStudioStore } from "./stores/studio";

import { defaultEquationIrConfiguration } from "./equationIrConfig";
import { studioExperimentKey, studioTrainingKey } from "./studioExperimentKey";
import { readEventTrainingData } from "./studioEventTrainingData";
import eventData from "./studioEventTrainingData.fixture.json";
import { listProjectRevisions, loadProject, saveProject } from "./api/client";
import {
  studioProjectRestoreState,
  studioProjectSaveState,
  studioProjectStateFromLoadResponse,
  type StudioProjectStateSnapshot,
  type StudioProjectTrainingConfig,
} from "./studioProjectState";

const dom = window as unknown as Window;
const headers = dom.happyDOM.settings.fetch.requestHeaders;
let server: CandidateTestServer | undefined;

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  dom.happyDOM.settings.fetch.requestHeaders = [{
    url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api\//, headers: { "Sec-Fetch-Site": "same-origin" },
  }];
});

afterAll(async () => {
  dom.happyDOM.settings.fetch.requestHeaders = headers;
  await server?.stop();
});

const get = useStudioStore.getState;
const initial = get();
const fallbackTrainingConfig: StudioProjectTrainingConfig = initial.trainingConfig;
let workspace: StudioProjectStateSnapshot;
let editor: ReturnType<typeof get>;

// Save the open work through the editor once. Each case starts from exactly that
// revision and takes a separate copy, including the graph and the unfinished draft.
beforeAll(async () => {
  const work = authored();
  useStudioStore.setState({ ...work, modelQFormat: "" });
  get().setCandidateDraft('{"name": "Draft", "model": ');
  expect(await get().saveProjectToServer("open-editor")).toBeNull();
  editor = get();
  expect(editor.projectRevision).toMatchObject({ name: "open-editor", revision: 1 });
  const document = await loadProject("open-editor", 1);
  expect(document.state).toStrictEqual(work);
  workspace = studioProjectSaveState(studioProjectStateFromLoadResponse(document, fallbackTrainingConfig));
  expect(workspace).toStrictEqual(work);
});

afterEach(() => { useStudioStore.setState(editor, true); });

/** Return a detached copy of the state read from the service. */
function snapshot(): StudioProjectStateSnapshot {
  return structuredClone(workspace);
}

/**
 * Store a workspace through the public API and read the same immutable revision.
 * This route can also hold work by another client that the editor cannot use.
 *
 * @param state - Workspace submitted by the other client.
 * @param expected - Expected decoded fields when the wire preserves a large seed as bigint.
 * @returns The name and the unmodified load response.
 */
async function persisted(state: Record<string, unknown>, expected = state) {
  const name = crypto.randomUUID();
  const saved = await saveProject(name, state);
  const document = await loadProject(name, saved.revision);
  expect(document).toMatchObject({ revision: 1, project_id: saved.project_id, state_sha256: saved.state_sha256 });
  expect(document.state).toStrictEqual(expected);
  return { name, document };
}

/**
 * Read the state from a persisted workspace.
 *
 * @param state - Inputs from this or an earlier release.
 * @returns The settings the editor would restore.
 */
async function reopened(state: Record<string, unknown>): Promise<StudioProjectStateSnapshot> {
  return studioProjectStateFromLoadResponse((await persisted(state)).document, fallbackTrainingConfig);
}

it("keeps the last readable revision and the draft when a fractional seed is saved", async () => {
  const name = "fractional-seed";
  useStudioStore.setState({ ...snapshot(), seed: 7 });
  expect(await get().saveProjectToServer(name)).toBeNull();
  const saved = await loadProject(name);
  expect(saved).toMatchObject({ revision: 1, state: { seed: 7 } });
  const pointer = structuredClone(get().projectRevision);
  useStudioStore.setState({ seed: seedFromInput("0.5"), duration: 419 });
  await get().runSimulation();
  const simulationError = get().error;
  expect(simulationError).toMatch(/seed/i);
  const report = await get().saveProjectToServer(name);
  const latest = await loadProject(name);
  expect(studioProjectStateFromLoadResponse(latest, initial.trainingConfig).seed).toBe(7);
  expect({ report, revision: latest.revision, state: latest.state }).toEqual({
    report: "Enter a whole simulation seed from 0 to 9223372036854775807, or leave it empty.", revision: 1, state: saved.state,
  });
  expect(get().projectSaveNotice).toEqual({ name, message: report, captureFailed: true });
  expect(get().error).toBe(simulationError);
  expect(get().projectRevision).toEqual(pointer);
  expect(get().seed).toBe(0.5);
  expect(get().duration).toBe(419);

  useStudioStore.setState({ seed: seedFromInput("9223372036854775807") });
  expect(await get().saveProjectToServer(name)).toBeNull();
  expect(get().projectSaveNotice).toBeNull();
  expect(get().error).toBe(simulationError);
  const corrected = await loadProject(name);
  expect(corrected).toMatchObject({ revision: 2, state: { seed: 9223372036854775807n, duration: 419 } });
  expect(studioProjectStateFromLoadResponse(corrected, initial.trainingConfig).seed).toBe(9223372036854775807n);
  expect(await loadProject(name, 1)).toStrictEqual(saved);
});

it.each([
  { fault: "negative seed", seed: "-1" },
  { fault: "seed in scientific notation", seed: "1e3" },
  { fault: "seed of 2^63", seed: "9223372036854775808" },
])("needs a correction before creating a project with a $fault", async ({ seed }) => {
  const name = crypto.randomUUID();
  useStudioStore.setState({ seed: seedFromInput(seed), trial: "fresh" });
  const report = await get().saveProjectToServer(name);
  expect(report).toBe("Enter a whole simulation seed from 0 to 9223372036854775807, or leave it empty.");
  expect(get().projectSaveNotice).toEqual({ name, message: report, captureFailed: true });
  expect(get().projectRevision).toBe(editor.projectRevision);
  expect(String(get().seed)).toBe(seed);
  await expect(loadProject(name)).rejects.toMatchObject({ status: 404 });
});

it("keeps both stores intact when the sine frequency is zero", async () => {
  const name = crypto.randomUUID();
  const sessions = get().savedSessions;
  useStudioStore.setState({ frequencyHz: 0, protocol: "sine" });
  const report = await get().saveProjectToServer(name);
  expect(report).toBe("Saved simulation frequency must be finite and positive");
  expect(get().projectSaveNotice).toEqual({ name, message: report, captureFailed: true });
  expect(get().saveSession(name)).toEqual({
    status: "failed", captureFailed: true, message: `The current workspace could not be captured: ${report}`,
  });
  expect(get().savedSessions).toBe(sessions);
  expect(get().frequencyHz).toBe(0);
  await expect(loadProject(name)).rejects.toMatchObject({ status: 404 });
});

it.each([
  { setting: "legacy", saved: {}, restored: "Q8.8" },
  { setting: "explicit", saved: { modelQFormat: "Q16.16" }, restored: "Q16.16" },
])("recovers the earlier revision with $setting precision without rewriting the bad head", async ({ setting, saved, restored }) => {
  const name = "earlier-" + setting;
  const freshName = "recovered-" + setting;
  // This deterministic equation takes no seed. The older editor nevertheless saved the invalid draft.
  const first = { ...snapshot(), ...saved, seed: null, odeInit: { v: 0.75 }, duration: 5 };
  const good = await saveProject(name, first);
  const latest = await saveProject(name, { ...first, seed: seedFromInput("0.5") }, 1, good.project_id);
  const revisions = await listProjectRevisions(name);
  expect(revisions.revisions.map(row => [row.revision, row.state_sha256])).toEqual([
    [1, good.state_sha256], [2, latest.state_sha256],
  ]);
  await get().loadProjectFromServer(name);
  expect(get().error).toBe("Saved simulation seed must be a non-negative integer below 2^63");
  expect(get().projectRevision).toBe(editor.projectRevision);

  await get().loadProjectFromServer(name, 1);
  expect(get().projectRevision).toMatchObject({ name, revision: 1, stateSha256: good.state_sha256 });
  expect(get().seed).toBeNull();
  await expect.poll(() => get().isSimulating || get().simulationQueued).toBe(false);
  expect(get().error).toBeNull();
  expect(get().result).toMatchObject({ dt: 0.05, n_steps: 100, spikes: [] });
  // With zero drive and a 10 ms time constant, v(5 ms) = v(0) exp(−1/2).
  expect(get().result?.states.v?.at(-1)).toBeCloseTo(0.75 * Math.exp(-0.5), 2);

  // A saved ODE without a precision choice opens at the editor's Q8.8 default.
  expect(get().modelQFormat).toBe(restored);
  expect(await get().saveProjectToServer(freshName)).toBeNull();
  const copy = await loadProject(freshName);
  expect(copy.project_id).not.toBe(good.project_id);
  expect(copy.state).toStrictEqual({ ...first, modelQFormat: restored });
  expect(await listProjectRevisions(name)).toStrictEqual(revisions);
  expect(await loadProject(name)).toMatchObject({ revision: 2, state_sha256: latest.state_sha256, state: { seed: 0.5 } });
  expect((await loadProject(name, 1)).state).toStrictEqual(first);
});

/** The experiment entered in the editor, with a draft still in progress. */
function authored(): StudioProjectStateSnapshot {
  return {
    sourceMode: "ode",
    equations: ["dv/dt = -v / tau"],
    threshold: "v > 1",
    reset: "v = 0",
    detection: "level",
    odeParams: { tau: 10 },
    odeInit: { v: 0 },
    equationIrConfig: defaultEquationIrConfiguration(),
    selectedModelName: "lif",
    modelParams: { tau: 20 },
    dt: 0.05,
    duration: 250,
    current: 0,
    protocol: "step",
    frequencyHz: 37,
    seed: 424242,
    trial: "replay",
    graphWorkspaceId: "01234567-89ab-4def-8123-0123456789ab",
    graphJobRecovery: null,
    graphPopulations: [{
      id: "p1",
      type: "population",
      label: "Exc",
      model: "LIFNeuron",
      count: 80,
      neuron_type: "excitatory",
      position: { x: 10, y: 20 },
      params: { tau: 10 },
    }],
    graphProjections: [{
      id: "e1",
      source: "p1",
      target: "p1",
      weight: 0.1,
      delay: 1,
      probability: 0.2,
    }],
    synthTarget: "ecp5",
    trainingConfig: {
      dataset: "mnist",
      epochs: 4,
      batch_size: 32,
      lr: 0.002,
      hidden: [64, 32],
      timesteps: 50,
      surrogate: "fast_sigmoid",
      learn_beta: true,
      learn_threshold: true,
    },
    // A draft is kept as typed, even when it is not yet valid JSON.
    candidates: [{ text: '{"name": "Draft", "model": ' }],
  };
}

describe("Studio project settings", () => {
  it("stores both catalogue compiler choices and rejects damaged explicit values", async () => {
    const authored = {
      ...snapshot(), sourceMode: "model" as const, selectedModelName: "AdExNeuron",
      modelIntegrator: "rk4", modelQFormat: "Q16.16",
    };
    const saved = studioProjectSaveState(authored);
    expect(saved).toMatchObject({ modelIntegrator: "rk4", modelQFormat: "Q16.16" });
    const restored = await reopened(saved);
    expect(studioProjectRestoreState(restored)).toMatchObject({ modelIntegrator: "rk4", modelQFormat: "Q16.16" });
    await expect(reopened({ ...saved, modelQFormat: null })).rejects.toThrow("Saved RTL Q-format must be a non-empty option.");
  });

  for (const sourceMode of ["model", "ode"] as const) {
    for (const trial of ["replay", "fresh"] as const) {
      it.each([
        { label: "default", seed: null },
        { label: "zero", seed: 0 },
        { label: "explicit", seed: 424242 },
        { label: "2^63 minus 1024", seed: 2 ** 63 - 1024 },
        { label: "maximum", seed: 9223372036854775807n },
      ])(`keeps the ${sourceMode} ${trial} experiment identity with the $label seed`, async ({ seed }) => {
        const original = { ...snapshot(), sourceMode, seed, trial };
        const saved = studioProjectSaveState(original);
        expect(saved).toMatchObject({ frequencyHz: 37, seed, trial });
        const direct = studioProjectStateFromLoadResponse({ state: saved }, fallbackTrainingConfig);
        expect(studioExperimentKey(direct)).toBe(studioExperimentKey(original));
        expect(studioProjectSaveState(studioProjectRestoreState(direct))).toStrictEqual(saved);
        const expected = { ...saved, seed: seed === 2 ** 63 - 1024 ? 9223372036854774784n : seed };
        const { document } = await persisted(saved, expected);
        const restored = studioProjectStateFromLoadResponse(document, fallbackTrainingConfig);
        expect(studioExperimentKey(restored)).toBe(studioExperimentKey(original));
        expect(studioProjectSaveState(studioProjectRestoreState(restored))).toStrictEqual(expected);
      });
    }
  }

  it("keeps crossing detection and uses level detection in a legacy workspace", async () => {
    const saved = studioProjectSaveState({ ...snapshot(), reset: "", detection: "crossing" });
    expect((await reopened(saved)).detection).toBe("crossing");
    const { detection, ...earlier } = saved;
    expect(detection).toBe("crossing");
    expect((await reopened(earlier)).detection).toBe("level");
    expect((await reopened({ ...earlier, detection: null })).detection).toBe("level");
    await expect(reopened({ ...earlier, detection: "edge" })).rejects.toThrow("in a way that is not known here");
  });

  it("takes equations and rules over several lines as they are stored, without a remark among the equations", async () => {
    const written = { ...snapshot(), equations: [" dv/dt =\r\n2", "# note"], threshold: "v >\n1 ", reset: "v = 0;\r\nw = 1" };
    expect(await reopened(written))
      .toMatchObject({ equations: [" dv/dt =\r\n2"], threshold: "v >\n1 ", reset: "v = 0;\r\nw = 1" });
  });

  it("opens legacy revisions with explicit experiment defaults instead of the editor's later values", async () => {
    const legacy: Record<string, unknown> = { ...snapshot() };
    delete legacy.frequencyHz;
    delete legacy.seed;
    delete legacy.trial;
    expect(await reopened(legacy))
      .toMatchObject({ frequencyHz: 10, seed: null, trial: "replay" });
  });

  const frequency = "Saved simulation frequency must be finite and positive";
  const seed = "Saved simulation seed must be a non-negative integer below 2^63";
  const trial = "Saved simulation trial must be replay or fresh";

  // JSON cannot carry any of these three numbers. Exercise the consumer with
  // each original value so that a null cannot take the place of a refusal.
  it.each([
    { fault: "a NaN frequency", patch: { frequencyHz: Number.NaN }, reason: frequency },
    { fault: "an infinite frequency", patch: { frequencyHz: Number.POSITIVE_INFINITY }, reason: frequency },
    { fault: "an infinite seed", patch: { seed: Number.POSITIVE_INFINITY }, reason: seed },
  ])("refuses $fault in memory without changing the input", ({ patch, reason }) => {
    const state = { ...snapshot(), ...patch };
    const before = structuredClone(state);
    expect(() => studioProjectStateFromLoadResponse({ state }, fallbackTrainingConfig)).toThrow(new Error(reason));
    expect(state).toStrictEqual(before);
  });

  it.each([
    { fault: "a zero frequency", patch: { frequencyHz: 0 }, reason: frequency },
    { fault: "a negative frequency", patch: { frequencyHz: -1 }, reason: frequency },
    { fault: "a frequency in text", patch: { frequencyHz: "37" }, reason: frequency },
    { fault: "a null frequency", patch: { frequencyHz: null }, reason: frequency },
    { fault: "a negative seed", patch: { seed: -1 }, reason: seed },
    { fault: "a fractional seed", patch: { seed: 0.5 }, reason: seed },
    { fault: "a seed at the excluded upper bound", patch: { seed: 2 ** 63 }, reason: seed },
    { fault: "a seed in text", patch: { seed: "424242" }, reason: seed },
    { fault: "a Boolean seed", patch: { seed: false }, reason: seed },
    { fault: "an unknown trial", patch: { trial: "independent" }, reason: trial },
    { fault: "a null trial", patch: { trial: null }, reason: trial },
  ])("refuses $fault on disk without replacing the open experiment", async ({ patch, reason }) => {
    const state = { ...snapshot(), duration: 77, ...patch };
    const before = structuredClone(state);
    expect(() => studioProjectStateFromLoadResponse({ state }, fallbackTrainingConfig)).toThrow(new Error(reason));
    expect(state).toStrictEqual(before);
    const expected = "seed" in patch && patch.seed === 2 ** 63 ? { ...before, seed: 2n ** 63n } : before;
    const { name, document } = await persisted(state, expected);
    const copy = structuredClone(document);
    expect(() => studioProjectStateFromLoadResponse(document, fallbackTrainingConfig)).toThrow(new Error(reason));
    expect(document).toStrictEqual(copy);

    get().setCandidateDraft('{"name": "edited before opening"');
    const draft = structuredClone(studioProjectSaveState(get()));
    const { graphContextToken, projectRevision, projectOpened, projectSaveResult } = get();
    expect(get().error).toBeNull();
    await get().loadProjectFromServer(name, 1);
    expect(get().error).toBe(reason);
    expect(get().projectRevision).toBe(projectRevision);
    expect(get().projectOpened).toBe(projectOpened);
    expect(get().projectSaveResult).toBe(projectSaveResult);
    expect(get().graphContextToken).toBe(graphContextToken);
    expect(studioProjectSaveState(get())).toStrictEqual(draft);
    expect(await loadProject(name)).toStrictEqual(copy);
  });

  it("builds the complete project save snapshot", () => {
    expect(studioProjectSaveState(snapshot())).toEqual(snapshot());
  });

  it("keeps the open experiment but leaves runtime flags and errors out of the saved state", () => {
    const wider = { ...get(), error: "ignored", isSimulating: true };
    expect(studioProjectSaveState(wider)).toStrictEqual(snapshot());
    expect(studioProjectSaveState(get())).toStrictEqual(snapshot());
  });

  it("restores project state and preserves finite zero current", () => {
    const restored = studioProjectStateFromLoadResponse(
      { state: snapshot() },
      fallbackTrainingConfig,
    );

    expect(restored.sourceMode).toBe("ode");
    expect(restored.dt).toBe(0.05);
    expect(restored.current).toBe(0);
    expect(restored.trainingConfig).toEqual(snapshot().trainingConfig);
    expect(restored.graphPopulations).toHaveLength(1);
    expect(restored.graphProjections).toHaveLength(1);
  });

  it("keeps a declared criterion across save and load, and drops one this build cannot judge", async () => {
    const declared = { metric: "val_loss" as const, threshold: 0.8, rationale: "below 0.8" };
    const state = snapshot();
    const saved = { ...state, trainingConfig: { ...state.trainingConfig, preregistration: declared } };
    expect((await reopened(saved)).trainingConfig.preregistration).toEqual(declared);
    const unjudgeable = { ...state, trainingConfig: { ...state.trainingConfig, preregistration: {
      metric: "val_accuracy", threshold: 4, rationale: "",
    } } };
    expect((await reopened(unjudgeable)).trainingConfig).not.toHaveProperty("preregistration");
  });

  it("keeps a conversion run's kind across save and load and drops an unknown one", async () => {
    const state = snapshot();
    const conversion = { ...state, trainingConfig: {
      ...state.trainingConfig, model_kind: "qcfs_conversion", target_profile: "loihi2",
    } };
    const restored = (await reopened(conversion)).trainingConfig;
    expect(restored.model_kind).toBe("qcfs_conversion");
    expect(restored.target_profile).toBe("loihi2");
    const unknown = { ...state, trainingConfig: { ...state.trainingConfig, model_kind: "ann" } };
    expect((await reopened(unknown)).trainingConfig).not.toHaveProperty("model_kind");
  });

  it("defaults malformed fields from memory without accepting non-finite numbers", () => {
    const restored = studioProjectStateFromLoadResponse({
      state: {
        sourceMode: "bad",
        equations: ["dv/dt = -v", 5],
        odeParams: { tau: 10, bad: Number.NaN, text: "x" },
        odeInit: null,
        dt: 0,
        duration: -100,
        current: 0,
        trainingConfig: {
          epochs: Number.POSITIVE_INFINITY,
          hidden: [64, "bad"],
          learn_beta: true,
        },
      },
    }, fallbackTrainingConfig);

    expect(restored.sourceMode).toBe("model");
    expect(restored.equations).toEqual([]);
    expect(restored.odeParams).toEqual({ tau: 10 });
    expect(restored.odeInit).toEqual({});
    expect(restored.dt).toBe(0.1);
    expect(restored.duration).toBe(100);
    expect(restored.current).toBe(0);
    expect(restored.graphPopulations).toEqual([]);
    expect(restored.graphProjections).toEqual([]);
    expect(restored.trainingConfig).toEqual({
      ...fallbackTrainingConfig,
      learn_beta: true,
    });
  });

  it("returns a coherent default snapshot when the load response has no state object", () => {
    expect(studioProjectStateFromLoadResponse({}, fallbackTrainingConfig)).toMatchObject({
      sourceMode: "model",
      equations: [],
      threshold: "",
      reset: "",
      detection: "level",
      odeParams: {},
      odeInit: {},
      selectedModelName: "",
      modelParams: {},
      dt: 0.1,
      duration: 100,
      current: 10,
      protocol: "constant",
      graphPopulations: [],
      graphProjections: [],
      synthTarget: "ice40",
      trainingConfig: fallbackTrainingConfig,
      candidates: [],
    });
  });

  it.each([
    { fault: "a population list with a null entry", patch: { graphPopulations: [{ id: "p1" }, null] } },
    { fault: "a text projection list", patch: { graphProjections: "bad" } },
    { fault: "a null population list", patch: { graphPopulations: null } },
    { fault: "a null projection list", patch: { graphProjections: null } },
  ])("refuses $fault without dropping stored scientific fields", async ({ patch }) => {
    const state = { ...snapshot(), ...patch };
    const before = structuredClone(state);
    expect(() => studioProjectStateFromLoadResponse({ state }, fallbackTrainingConfig)).toThrow("Saved graph input is unreadable");
    await expect(reopened(state)).rejects.toThrow("Saved graph input is unreadable");
    expect(state).toStrictEqual(before);
  });

  it("restores the fallback architecture when a saved hidden-layer field is not a list", async () => {
    const restored = await reopened({
      trainingConfig: { ...fallbackTrainingConfig, hidden: "64,32" },
    });
    expect(restored.trainingConfig.hidden).toEqual(fallbackTrainingConfig.hidden);
    expect(restored.equationIrConfig).toEqual(defaultEquationIrConfiguration());
  });

  it("keeps each stored candidate draft that carries text, exactly as typed", async () => {
    const restored = await reopened({ candidates: [{ text: '{"name": ' }, { text: 7 }, "loose", null, { text: "" }] });
    expect(restored.candidates).toEqual([{ text: '{"name": ' }, { text: "" }]);
    expect((await reopened({ candidates: "x" })).candidates).toEqual([]);
  });

  it("opens a fresh graph context for each restore without carrying a simulation result", () => {
    const reopened = studioProjectRestoreState(snapshot());
    expect(studioProjectSaveState(reopened)).toStrictEqual(snapshot());
    expect(reopened.graphSimResult).toBeNull();
    expect(reopened.graphContextToken).not.toBe(studioProjectRestoreState(snapshot()).graphContextToken);
  });
});

describe("event training workspace custody", () => {
  it("retains the backend-produced portable input and replay settings through JSON save/load", async () => {
    const original = snapshot();
    const training = { ...original.trainingConfig, dataset: "nmnist", timesteps: 4,
      seed: 7, max_grad_norm: 0, event_data: readEventTrainingData(eventData, "nmnist", 4) };
    const saved = studioProjectSaveState({ ...original, trainingConfig: training });
    const restored = await reopened(saved);
    expect(restored.trainingConfig).toEqual(training);
    expect(studioTrainingKey(restored.trainingConfig)).toBe(studioTrainingKey(training));
    expect(studioTrainingKey(training)).not.toBeNull();
  });

  it.each([
    { fault: "negative seed", patch: { seed: -1 } },
    { fault: "seed above the 32-bit range", patch: { seed: 2 ** 32 } },
    { fault: "fractional seed", patch: { seed: 0.5 } },
    { fault: "negative gradient norm", patch: { max_grad_norm: -1 } },
    { fault: "gradient norm in text", patch: { max_grad_norm: "1" } },
  ])("refuses a saved training $fault", async ({ patch }) => {
    await expect(reopened({ trainingConfig: { ...fallbackTrainingConfig, ...patch } })).rejects.toThrow("invalid");
  });

  it("refuses saved event windows that cannot be honoured", async () => {
    await expect(reopened({
      trainingConfig: { ...fallbackTrainingConfig, dataset: "nmnist", event_data: eventData },
    })).rejects.toThrow("incompatible");
  });

  it("retains a complete event fallback when a workspace has no training block", async () => {
    const fallback = { ...fallbackTrainingConfig, dataset: "nmnist", timesteps: 4,
      event_data: readEventTrainingData(eventData, "nmnist", 4), seed: 0, max_grad_norm: 0 };
    expect(studioProjectStateFromLoadResponse({}, fallback).trainingConfig).toEqual(fallback);
    const { document } = await persisted({ current: 0 });
    expect(studioProjectStateFromLoadResponse(document, fallback).trainingConfig).toEqual(fallback);
  });
});
