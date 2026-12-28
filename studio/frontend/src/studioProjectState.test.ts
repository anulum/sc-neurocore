// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio project state snapshot helper tests

import { defaultEquationIrConfiguration } from "./equationIrConfig";
import { describe, expect, it } from "vitest";

import { studioExperimentKey, studioTrainingKey } from "./studioExperimentKey";
import { readEventTrainingData } from "./studioEventTrainingData";
import eventData from "./studioEventTrainingData.fixture.json";
import { StudioRequestError } from "./api/client";
import {
  studioProjectDeletedListedState,
  hasNothingToBranchFrom,
  isChangedRevision,
  isReplacedProject,
  studioProjectSavedFrom,
  studioProjectFailureState,
  studioProjectListLoadedState,
  studioProjectRestoreState,
  studioProjectRevisionFromLoadResponse,
  studioProjectSaveFailureState,
  studioProjectSaveState,
  studioProjectSavedState,
  studioProjectSignedOutState,
  studioProjectStateFromLoadResponse,
  type StudioProjectSnapshotInput,
  type StudioProjectStateSnapshot,
  type StudioProjectTrainingConfig,
} from "./studioProjectState";

const fallbackTrainingConfig: StudioProjectTrainingConfig = {
  dataset: "synthetic",
  epochs: 10,
  batch_size: 64,
  lr: 0.001,
  hidden: [128],
  timesteps: 25,
  surrogate: "atan_surrogate",
  learn_beta: false,
  learn_threshold: false,
};

/**
 * A stored workspace.
 *
 * @returns The fixture.
 */
function snapshot(): StudioProjectStateSnapshot {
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

describe("Studio project state helpers", () => {
  it("stores both catalogue compiler choices and rejects damaged explicit values", () => {
    const authored = {
      ...snapshot(), sourceMode: "model" as const, selectedModelName: "AdExNeuron",
      modelIntegrator: "rk4", modelQFormat: "Q16.16",
    };
    const saved = studioProjectSaveState(authored);
    expect(saved).toMatchObject({ modelIntegrator: "rk4", modelQFormat: "Q16.16" });
    const restored = studioProjectStateFromLoadResponse({ state: saved }, fallbackTrainingConfig);
    expect(studioProjectRestoreState(restored)).toMatchObject({ modelIntegrator: "rk4", modelQFormat: "Q16.16" });
    expect(() => studioProjectStateFromLoadResponse(
      { state: { ...saved, modelQFormat: null } }, fallbackTrainingConfig,
    )).toThrow("Saved RTL Q-format must be a non-empty option.");
  });

  it.each(["model", "ode"] as const)("preserves the %s experiment identity through save and reopen", (sourceMode) => {
    for (const seed of [null, 0, 424242, 2 ** 63 - 1024]) {
      for (const trial of ["replay", "fresh"] as const) {
        const original = { ...snapshot(), sourceMode, seed, trial };
        const saved = studioProjectSaveState(original);
        const restored = studioProjectStateFromLoadResponse({ state: saved }, fallbackTrainingConfig);
        expect(saved).toMatchObject({ frequencyHz: 37, seed, trial });
        expect(studioExperimentKey(restored)).toBe(studioExperimentKey(original));
        expect(studioProjectSaveState(studioProjectRestoreState(restored))).toEqual(saved);
      }
    }
  });

  it("keeps how spikes are counted, and reads a project from before there was a choice as it was counted", () => {
    const reopened = (state: unknown) => studioProjectStateFromLoadResponse({ state }, fallbackTrainingConfig).detection;
    const saved = studioProjectSaveState({ ...snapshot(), reset: "", detection: "crossing" });
    expect(reopened(saved)).toBe("crossing");
    const { detection, ...earlier } = saved;
    expect([detection, reopened(earlier), reopened({ ...earlier, detection: null })]).toEqual(["crossing", "level", "level"]);
    expect(() => reopened({ ...earlier, detection: "edge" })).toThrow("in a way that is not known here");
  });

  it("takes equations and rules over several lines as they are stored, without a remark among the equations", () => {
    const written = { ...snapshot(), equations: [" dv/dt =\r\n2", "# note"], threshold: "v >\n1 ", reset: "v = 0;\r\nw = 1" };
    expect(studioProjectStateFromLoadResponse({ state: written }, fallbackTrainingConfig))
      .toMatchObject({ equations: [" dv/dt =\r\n2"], threshold: "v >\n1 ", reset: "v = 0;\r\nw = 1" });
  });

  it("opens legacy revisions with explicit experiment defaults instead of the editor's later values", () => {
    const legacy: Record<string, unknown> = { ...snapshot() };
    delete legacy.frequencyHz;
    delete legacy.seed;
    delete legacy.trial;
    expect(studioProjectStateFromLoadResponse({ state: legacy }, fallbackTrainingConfig))
      .toMatchObject({ frequencyHz: 10, seed: null, trial: "replay" });
  });

  it.each([
    { frequencyHz: 0 }, { frequencyHz: -1 }, { frequencyHz: Number.NaN },
    { frequencyHz: Number.POSITIVE_INFINITY }, { frequencyHz: "37" }, { frequencyHz: null },
    { seed: -1 }, { seed: 0.5 }, { seed: Number.POSITIVE_INFINITY }, { seed: 2 ** 63 },
    { seed: "424242" }, { seed: false }, { trial: "independent" }, { trial: null },
  ])("refuses an explicitly malformed saved experiment without changing it: %j", (patch) => {
    const state = { ...snapshot(), ...patch };
    const before = { ...state };
    expect(() => studioProjectStateFromLoadResponse({ state }, fallbackTrainingConfig))
      .toThrow(/^Saved simulation /);
    expect(state).toEqual(before);
  });

  it("builds the complete project save snapshot", () => {
    expect(studioProjectSaveState(snapshot())).toEqual(snapshot());
  });

  it("builds a project save snapshot from a wider store state object", () => {
    const widerState: StudioProjectSnapshotInput & { error: string | null; isSimulating: boolean } = {
      ...snapshot(),
      error: "ignored",
      isSimulating: true,
    };

    expect(studioProjectSaveState(widerState)).toEqual(snapshot());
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

  it("keeps a declared criterion across save and load, and drops one this build cannot judge", () => {
    const declared = { metric: "val_loss" as const, threshold: 0.8, rationale: "below 0.8" };
    const state = snapshot();
    const saved = { ...state, trainingConfig: { ...state.trainingConfig, preregistration: declared } };
    expect(studioProjectStateFromLoadResponse({ state: saved }, fallbackTrainingConfig)
      .trainingConfig.preregistration).toEqual(declared);
    const unjudgeable = { ...state, trainingConfig: { ...state.trainingConfig, preregistration: {
      metric: "val_accuracy", threshold: 4, rationale: "",
    } } };
    expect(studioProjectStateFromLoadResponse({ state: unjudgeable }, fallbackTrainingConfig)
      .trainingConfig).not.toHaveProperty("preregistration");
  });

  it("keeps a conversion run's kind across save and load and drops an unknown one", () => {
    const state = snapshot();
    const conversion = { ...state, trainingConfig: {
      ...state.trainingConfig, model_kind: "qcfs_conversion", target_profile: "loihi2",
    } };
    const restored = studioProjectStateFromLoadResponse({ state: conversion }, fallbackTrainingConfig).trainingConfig;
    expect(restored.model_kind).toBe("qcfs_conversion");
    expect(restored.target_profile).toBe("loihi2");
    const unknown = { ...state, trainingConfig: { ...state.trainingConfig, model_kind: "ann" } };
    expect(studioProjectStateFromLoadResponse({ state: unknown }, fallbackTrainingConfig)
      .trainingConfig).not.toHaveProperty("model_kind");
  });

  it("defaults malformed loaded state fields without accepting invalid numeric records", () => {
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

  it.each([{ graphPopulations: [{ id: "p1" }, null] }, { graphProjections: "bad" },
    { graphPopulations: null }, { graphProjections: null }])("refuses unreadable explicit graph input instead of dropping scientific fields: %j", (patch) => {
    const state = { ...snapshot(), ...patch };
    const before = structuredClone(state);
    expect(() => studioProjectStateFromLoadResponse({ state }, fallbackTrainingConfig)).toThrow("Saved graph input is unreadable");
    expect(state).toEqual(before);
  });

  it("restores the fallback architecture when a saved hidden-layer field is not a list", () => {
    const restored = studioProjectStateFromLoadResponse({ state: {
      trainingConfig: { ...fallbackTrainingConfig, hidden: "64,32" },
    } }, fallbackTrainingConfig);
    expect(restored.trainingConfig.hidden).toEqual(fallbackTrainingConfig.hidden);
    expect(restored.equationIrConfig).toEqual(defaultEquationIrConfiguration());
  });

  it("keeps each stored candidate draft that carries text, exactly as typed", () => {
    const restored = studioProjectStateFromLoadResponse(
      { state: { candidates: [{ text: '{"name": ' }, { text: 7 }, "loose", null, { text: "" }] } },
      fallbackTrainingConfig,
    );
    expect(restored.candidates).toEqual([{ text: '{"name": ' }, { text: "" }]);
    expect(
      studioProjectStateFromLoadResponse({ state: { candidates: "x" } }, fallbackTrainingConfig)
        .candidates,
    ).toEqual([]);
  });

  it("builds project persistence store patches", () => {
    const saved = {
      evidence_classification: "project_workspace" as const,
      name: "demo",
      project_sha256: "a".repeat(64),
      parent_revision: 2,
      revision: 3,
      saved_at: 1782028800,
      schema_version: "studio.project-save.v1" as const,
      state_sha256: "b".repeat(64),
      version: "studio.project.v1",
      project_id: "c".repeat(64),
    };
    const summaries = [{
      name: "demo",
      revision: 3,
      revision_count: 3,
      saved_at: 1782028800,
      version: "studio.project.v1",
      project_id: "c".repeat(64),
    }];

    expect(studioProjectSavedState(saved)).toEqual({
      projectRevision: { name: saved.name, revision: 3, projectId: "c".repeat(64), stateSha256: "b".repeat(64) },
      projectSaveResult: saved,
    });
    expect(studioProjectListLoadedState(summaries)).toEqual({ serverProjects: summaries });
    const reopened = studioProjectRestoreState(snapshot());
    expect(studioProjectSaveState(reopened)).toEqual(snapshot());
    expect(reopened.graphSimResult).toBeNull();
    expect(reopened.graphContextToken).not.toBe(studioProjectRestoreState(snapshot()).graphContextToken);
    expect(studioProjectFailureState(new Error("storage offline"), "fallback")).toEqual({
      error: "storage offline",
    });
    expect(studioProjectFailureState("bad", "fallback")).toEqual({ error: "fallback" });
    expect(studioProjectFailureState(new Error(""), "fallback")).toEqual({ error: "fallback" });
  });
});

describe("the revision and the project an editor saves from", () => {
  const opened = { name: "demo", revision: 4, projectId: "c".repeat(64), stateSha256: "b".repeat(64) };

  it("are the ones it loaded, for the workspace it loaded", () => {
    expect(studioProjectSavedFrom(opened, "demo")).toBe(opened);
  });

  it("are absent under a different name, so a save-as claims a new workspace", () => {
    // Sending revision 4 under "copy" would refuse a legitimate first save of
    // a workspace that does not exist yet.
    expect(studioProjectSavedFrom(opened, "copy")).toBeNull();
  });

  it("are absent before anything is loaded", () => {
    expect(studioProjectSavedFrom(null, "demo")).toBeNull();
  });

  it("come back from a load response, the project and the digest of the state only when the response names them", () => {
    const project = "c".repeat(64), state = "b".repeat(64), of = (answer: unknown) => studioProjectRevisionFromLoadResponse(answer, "demo");
    expect(of({ revision: 7, project_id: project, state_sha256: state, state: {} }))
      .toEqual({ name: "demo", revision: 7, projectId: project, stateSha256: state });
    for (const missing of [undefined, null, 7]) {
      expect(of({ revision: 7, project_id: missing, state_sha256: state })).toEqual({ name: "demo", revision: 7, projectId: null, stateSha256: state });
      expect(of({ revision: 7, project_id: project, state_sha256: missing })).toEqual({ name: "demo", revision: 7, projectId: project, stateSha256: null });
    }
  });

  it("are null when the response carries no usable revision", () => {
    // A legacy payload, an error body, or a nonsense number: the editor then
    // saves as if the workspace were new, and the server decides.
    expect(studioProjectRevisionFromLoadResponse({ state: {} }, "demo")).toBeNull();
    expect(studioProjectRevisionFromLoadResponse({ revision: 0 }, "demo")).toBeNull();
    expect(studioProjectRevisionFromLoadResponse({ revision: 1.5 }, "demo")).toBeNull();
    expect(studioProjectRevisionFromLoadResponse("not a document", "demo")).toBeNull();
  });
});

describe("a refused save", () => {
  it("reports the conflict in words and says nothing was overwritten", () => {
    const conflict = new StudioRequestError(
      "the workspace moved to revision 5 while you were editing revision 3; reload and reapply your change.",
      409,
      { actual_revision: 5, error: "workspace_conflict", expected_revision: 3 },
    );

    expect(studioProjectSaveFailureState(conflict)).toEqual({
      error:
        "the workspace moved to revision 5 while you were editing revision 3; "
        + "reload and reapply your change. Choose an unused project name to save this draft.",
      // No workspace or revision was supplied, so there is nothing to keep it
      // from — the field says so rather than guessing a divergence point.
      refusedEdit: null,
    });
  });

  it("carries where the refused edit diverged from, so it can be kept", () => {
    const conflict = new StudioRequestError(
      "the workspace moved to revision 5 while you were editing revision 3; reload and reapply your change.",
      409,
      { actual_revision: 5, error: "workspace_conflict", expected_revision: 3 },
    );

    expect(studioProjectSaveFailureState(conflict, "column", 3).refusedEdit).toEqual({
      name: "column",
      baseRevision: 3,
    });
  });

  it("offers no branch from a project that is gone from its name, and says what the service advises", () => {
    const reason = "this name no longer holds the project that was opened; save the work under another name.";
    const replaced = new StudioRequestError(reason, 409, { error: "workspace_replaced", reason });
    expect(isReplacedProject(replaced)).toBe(true);
    expect(studioProjectSaveFailureState(replaced, "column", 3)).toEqual({ error: reason });
    for (const other of [
      new StudioRequestError("moved on", 409, { error: "workspace_conflict" }), new StudioRequestError("taken", 409, null),
      new Error(reason), "workspace_replaced",
    ]) expect([isReplacedProject(other), hasNothingToBranchFrom(other)]).toEqual([false, false]);
    expect(hasNothingToBranchFrom(replaced)).toBe(true);
    const missing = new StudioRequestError("Project 'column' revision 3 not found", 404, "Project 'column' revision 3 not found");
    expect([isReplacedProject(missing), hasNothingToBranchFrom(missing)]).toEqual([false, true]);
  });

  it("offers nothing to keep when the failure was not a conflict", () => {
    const unavailable = new StudioRequestError("busy", 503, {});

    expect(studioProjectSaveFailureState(unavailable, "column", 3).refusedEdit).toBeUndefined();
  });

  it("tells the editor a busy workspace can simply be saved again", () => {
    const busy = new StudioRequestError(
      "another writer held workspace 'demo' for longer than 10.0 seconds; "
      + "nothing was written, so the same save can be retried.",
      503,
      { error: "workspace_busy", name: "demo", reason: "busy", timeout_seconds: 10 },
    );

    expect(studioProjectSaveFailureState(busy)).toEqual({
      error:
        "another writer held workspace 'demo' for longer than 10.0 seconds; "
        + "nothing was written, so the same save can be retried.",
    });
  });

  it("falls back to the ordinary failure message for anything else", () => {
    expect(studioProjectSaveFailureState(new Error("network down"))).toEqual({
      error: "network down",
    });
    expect(studioProjectSaveFailureState("nonsense")).toEqual({ error: "Project save failed" });
  });
});

describe("a refused comment", () => {
  it("asks for the revision to be opened again only when it holds another state than the one read", () => {
    const reason = "revision 1 no longer holds the state that this comment is about; open it again and write a new comment. Nothing was added.";
    expect(isChangedRevision(new StudioRequestError(reason, 409, { error: "workspace_review_state_changed", reason }))).toBe(true);
    for (const other of [
      new StudioRequestError("this name holds another project", 409, { error: "workspace_replaced" }),
      new StudioRequestError("taken", 409, null), new Error(reason), "workspace_review_state_changed",
    ]) expect(isChangedRevision(other)).toBe(false);
  });
});

describe("the recoverable trash", () => {
  it("is carried into state as the server listed it", () => {
    const deleted = [{ deleted_at: 1782028800, name: "demo", token: "demo.1782028800000" }];

    expect(studioProjectDeletedListedState(deleted)).toEqual({ deletedProjects: deleted });
  });

  it("is empty rather than absent when nothing is deleted", () => {
    expect(studioProjectDeletedListedState([])).toEqual({ deletedProjects: [] });
  });
});

describe("the project names at sign-out", () => {
  it("are forgotten with the failures of their lists, and the work on screen stays", () => {
    const signedIn = {
      ...snapshot(),
      ...studioProjectListLoadedState([
        { name: "demo", revision: 3, revision_count: 3, project_id: "p", saved_at: 1782028800, version: "studio.project.v1" },
      ]),
      ...studioProjectDeletedListedState([
        { deleted_at: 1782028800, name: "old demo", token: "old-demo.1782028800000" },
      ]),
      serverProjectsError: "The projects could not be listed.",
      deletedProjectsError: "The deleted projects could not be listed.",
      projectOpenNotice: 'The project "demo" was not opened.',
      reviewDrafts: { "alice demo 3": { body: "Not sent yet" } },
    };

    expect({ ...signedIn, ...studioProjectSignedOutState() }).toEqual({
      ...snapshot(),
      serverProjects: [],
      deletedProjects: [],
      serverProjectsError: null,
      deletedProjectsError: null,
      projectOpenNotice: null,
      reviewDrafts: {},
    });
  });
});


describe("event training workspace custody", () => {
  it("retains the backend-produced portable input and replay settings through JSON save/load", () => {
    const original = snapshot();
    const training = { ...original.trainingConfig, dataset: "nmnist", timesteps: 4,
      seed: 7, max_grad_norm: 0, event_data: readEventTrainingData(eventData, "nmnist", 4) };
    const saved = studioProjectSaveState({ ...original, trainingConfig: training });
    const loaded: unknown = JSON.parse(JSON.stringify({ state: saved }));
    const restored = studioProjectStateFromLoadResponse(loaded, fallbackTrainingConfig);
    expect(restored.trainingConfig).toEqual(training);
    expect(studioTrainingKey(restored.trainingConfig)).toBe(studioTrainingKey(training));
    expect(studioTrainingKey(training)).not.toBeNull();
  });
});


it("refuses saved replay settings and event windows that cannot be honoured", () => {
  for (const patch of [{ seed: -1 }, { seed: 2 ** 32 }, { seed: 0.5 },
    { max_grad_norm: -1 }, { max_grad_norm: "1" }]) {
    expect(() => studioProjectStateFromLoadResponse({ state: {
      trainingConfig: { ...fallbackTrainingConfig, ...patch },
    } }, fallbackTrainingConfig)).toThrow("invalid");
  }
  expect(() => studioProjectStateFromLoadResponse({ state: {
    trainingConfig: { ...fallbackTrainingConfig, dataset: "nmnist", event_data: eventData },
  } }, fallbackTrainingConfig)).toThrow("incompatible");
});


it("retains a complete event fallback when a workspace has no training block", () => {
  const fallback = { ...fallbackTrainingConfig, dataset: "nmnist", timesteps: 4,
    event_data: readEventTrainingData(eventData, "nmnist", 4), seed: 0, max_grad_norm: 0 };
  expect(studioProjectStateFromLoadResponse({}, fallback).trainingConfig).toEqual(fallback);
});
