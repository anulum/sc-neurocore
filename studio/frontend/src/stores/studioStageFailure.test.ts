// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Stage failure record tests
import { createStore } from "zustand/vanilla";
import { describe, expect, it } from "vitest";

import { studioGuidedFlowFailures } from "../studioGuidedFlowInputs";
import { studioExperimentKey } from "../studioExperimentKey";
import { readModelCompilerChoices } from "../modelCompilerPersistence";
import { studioSimulationConfigInput } from "../studioSimulationConfigInput";
import { studioInitialData } from "./studioInitialState";
import {
  currentStudioStageFailure,
  studioStageAttemptFailure,
  studioStageExperimentKey,
  studioStageFailureIsStale,
  studioStageOutcomeState,
  studioStageSet,
} from "./studioStageFailure";
import { createStudioStoreActions } from "./studioStoreActions";
import { createStudioEquationIrActions } from "./studioEquationIrActions";
import type { StudioState } from "./studioTypes";

/**
 * A real Studio store with the production actions.
 *
 * @returns The store.
 */
function studioStore() {
  return createStore<StudioState>((set, get) => ({
    ...studioInitialData,
    ...createStudioStoreActions(set, get), ...createStudioEquationIrActions(set, get),
  }));
}

/**
 * The experiment key the store currently describes.
 *
 * @param state - The store's state.
 * @returns Its key.
 */
function keyOf(state: StudioState): string {
  return studioExperimentKey(studioSimulationConfigInput(state));
}

describe("stage failure records", () => {
  it("records a real compile failure against the experiment it failed under", async () => {
    const store = studioStore();
    store.setState({ sourceMode: "ode" });

    // No Studio server answers in the test runner, so the request really fails.
    await store.getState().runCompile();

    const state = store.getState();
    expect(state.isSimulating).toBe(false);
    expect(state.error).not.toBeNull();
    expect(state.stageFailure).toEqual({
      stage: "compile",
      message: state.error,
      experimentKey: keyOf(state),
    });
    expect(studioGuidedFlowFailures(state, keyOf(state))).toEqual({ compile: state.error });
  });

  it("stops showing a failure once the reader changes the experiment", async () => {
    const store = studioStore();
    store.setState({ sourceMode: "ode" });
    await store.getState().runCompile();

    store.setState({ duration: store.getState().duration + 50 });

    const state = store.getState();
    expect(state.stageFailure?.stage).toBe("compile");
    expect(studioGuidedFlowFailures(state, keyOf(state))).toEqual({});
  });

  it("withdraws a stage's failure when that stage runs again, but not another stage's", () => {
    const store = studioStore();
    const failure = { stage: "compile" as const, message: "RTL emission failed", experimentKey: "k" };
    store.setState({ stageFailure: failure });

    studioStageSet("simulate", store.getState, store.setState)({ isSimulating: true, error: null });
    expect(store.getState().stageFailure).toEqual(failure);

    studioStageSet("compile", store.getState, store.setState)({ isSimulating: true, error: null });
    expect(store.getState().stageFailure).toBeNull();
    expect(store.getState().isSimulating).toBe(true);
  });

  it("passes superseded endings and messages that end nothing through unchanged", () => {
    const store = studioStore();
    const sink = studioStageSet("synthesise", store.getState, store.setState);

    sink({ isSimulating: false });
    sink({ error: "shown without ending a run" });

    expect(store.getState().stageFailure).toBeNull();
    expect(store.getState().error).toBe("shown without ending a run");
  });

  it("records a failure whose inputs have no identity under no experiment", () => {
    const store = studioStore();
    store.setState({ current: Number.NaN });

    expect(studioStageExperimentKey(store.getState())).toBeNull();
    studioStageSet("simulate", store.getState, store.setState)({
      isSimulating: false,
      error: "invalid current",
    });
    expect(store.getState().stageFailure).toEqual({
      stage: "simulate",
      message: "invalid current",
      experimentKey: null,
    });
  });

  // A saved workspace is JSON, whose escapes can hold half of a surrogate pair.
  it.each([
    ["compile", "runCompile", '{"modelQFormat":"Q8.8\\ud800"}'],
    ["compile", "runCompile", '{"modelFunctionLowering":"lut-v1\\ud800"}'],
    ["cosim", "runCosim", '{"modelIntegrator":"map\\ud800"}'],
    ["synthesise", "runSynthesis", '{"modelQFormat":"Q8.8\\ud800"}'],
  ] as const)("ends a failed %s run through %s whose saved choice %s cannot be identified", async (stage, action, saved) => {
    const store = studioStore();
    store.setState({
      sourceMode: "model", ...readModelCompilerChoices(JSON.parse(saved) as Record<string, unknown>),
    });

    await store.getState()[action]();

    const state = store.getState();
    expect(state.isSimulating).toBe(false);
    expect(state.error).not.toBeNull();
    expect(state.stageFailure).toEqual({ stage, message: state.error, experimentKey: null });
    // The reader is told while the settings stay as they are, and no longer once they are corrected.
    expect(studioStageAttemptFailure(stage, state)).toBe(state.error);
    expect(studioStageAttemptFailure("export", state)).toBeNull();
    expect(currentStudioStageFailure(state)).toBeNull();
    state.setModelQFormat("Q8.8");
    state.setModelIntegrator("map");
    state.setModelFunctionLowering("v2");
    expect(studioStageAttemptFailure(stage, store.getState())).toBeNull();
  });

  it("stops showing a compile failure once the format changes to one that cannot be identified", () => {
    const store = studioStore();
    store.setState({ sourceMode: "model" });
    studioStageSet("compile", store.getState, store.setState)({ isSimulating: false, error: "RTL emission failed" });
    expect(currentStudioStageFailure(store.getState())?.message).toBe("RTL emission failed");

    store.setState(readModelCompilerChoices(JSON.parse('{"modelQFormat":"Q8.8\\ud800"}') as Record<string, unknown>));

    expect(currentStudioStageFailure(store.getState())).toBeNull();
  });

  it("keeps another stage's failure when a different stage succeeds", () => {
    const failure = { stage: "compile" as const, message: "RTL emission failed", experimentKey: "k" };
    const state = { ...studioInitialData, stageFailure: failure };

    expect(studioStageOutcomeState("simulate", null, state)).toEqual({ stageFailure: failure });
    expect(studioStageOutcomeState("compile", null, state)).toEqual({ stageFailure: null });
  });

  it("records a guided attempt's outcome through the store action", () => {
    const store = studioStore();

    store.getState().recordStageOutcome("export", "No evidence export target is available.");
    expect(store.getState().stageFailure).toEqual({
      stage: "export",
      message: "No evidence export target is available.",
      experimentKey: keyOf(store.getState()),
    });

    store.getState().recordStageOutcome("export", null);
    expect(store.getState().stageFailure).toBeNull();
  });
});

describe("a recorded failure's message", () => {
  /** A store whose simulation really failed under the given equation. */
  async function failedUnder(equation: string) {
    const store = studioStore();
    store.setState({ sourceMode: "ode", equations: [equation] });
    await store.getState().runSimulation();
    const failure = store.getState().stageFailure;
    if (failure === null) throw new Error("Expected a recorded failure");
    return { store, failure };
  }

  it("goes stale once the experiment it is about has changed", async () => {
    const { store, failure } = await failedUnder("dv/dt = -v");
    expect(studioStageFailureIsStale(failure, store.getState())).toBe(false);
    store.setState({ equations: ["dv/dt = -2 * v"] });
    expect(studioStageFailureIsStale(failure, store.getState())).toBe(true);
  });

  it("stays while the settings still cannot be identified and goes stale once they can", async () => {
    const { store, failure } = await failedUnder(`dv/dt = -v ${String.fromCharCode(0xd800)}`);
    expect(failure).toMatchObject({ message: "A sealable string must not contain an unpaired surrogate.", experimentKey: null });
    expect(studioStageFailureIsStale(failure, store.getState())).toBe(false);
    store.setState({ equations: ["dv/dt = -v"] });
    expect(studioStageFailureIsStale(failure, store.getState())).toBe(true);
  });
});
