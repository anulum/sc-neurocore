// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Panel analysis patch ownership tests
import { createStore } from "zustand/vanilla";
import { describe, expect, it } from "vitest";

import type { FICurveResponse } from "./api/client";
import { studioExperimentKey } from "./studioExperimentKey";
import { applyStudioPanelAnalysisPatch } from "./studioPanelAnalysisPatch";
import { studioSimulationConfigInput } from "./studioSimulationConfigInput";
import { studioInitialData } from "./stores/studioInitialState";
import { createStudioStoreActions } from "./stores/studioStoreActions";
import { createStudioEquationIrActions } from "./stores/studioEquationIrActions";
import type { StudioState } from "./stores/studioTypes";

/**
 * A real Studio store with the production actions, mid-way through a store-owned run.
 *
 * @returns The store.
 */
function busyStore() {
  const store = createStore<StudioState>((set, get) => ({
    ...studioInitialData,
    ...createStudioStoreActions(set, get), ...createStudioEquationIrActions(set, get),
  }));
  store.setState({ error: "store-owned message", isSimulating: true });
  return store;
}

describe("applyStudioPanelAnalysisPatch", () => {
  it("remembers a panel job failure as a failed analysis of the current experiment", () => {
    const store = busyStore();

    applyStudioPanelAnalysisPatch(
      { error: "The analysis took longer than the service allows and was stopped.", isSimulating: false, analysisExperimentKey: null },
      store.getState,
      store.setState,
    );

    const state = store.getState();
    expect(state.stageFailure).toEqual({
      stage: "analyse",
      message: "The analysis took longer than the service allows and was stopped.",
      experimentKey: studioExperimentKey(studioSimulationConfigInput(state)),
    });
    // The store's own request diagnostics are not the panel's to change.
    expect(state.error).toBe("store-owned message");
    expect(state.isSimulating).toBe(true);
    expect(state.resultInputs).toEqual({});
  });

  it("withdraws the analysis failure when the panel delivers a result", () => {
    const store = busyStore();
    const key = studioExperimentKey(studioSimulationConfigInput(store.getState()));
    store.setState({ stageFailure: { stage: "analyse", message: "The analysis failed, and the service gave no reason.", experimentKey: key } });

    applyStudioPanelAnalysisPatch(
      {
        activeTab: "fi-curve",
        analysisExperimentKey: key,
        error: null,
        fiResult: { currents: [], rates: [] } as unknown as FICurveResponse,
        isSimulating: false,
      },
      store.getState,
      store.setState,
    );

    expect(store.getState().stageFailure).toBeNull();
    expect(store.getState().analysisExperimentKey).toBe(key);
    // The view can tell from now on whether the result still fits the page.
    expect(store.getState().resultInputs).toEqual({ fiResult: key });
  });

  it("leaves another stage's failure alone when the panel starts an analysis, and other messages when it has ended", () => {
    const store = busyStore();
    const failure = { stage: "compile" as const, message: "RTL emission failed", experimentKey: "k" };
    store.setState({ stageFailure: failure });

    const panelAnalysis = { experiment: "k", kind: "fi_curve" as const };
    applyStudioPanelAnalysisPatch({ analysisExperimentKey: null, panelAnalysis }, store.getState, store.setState);

    expect(store.getState()).toMatchObject({ stageFailure: failure, analysisExperimentKey: null, panelAnalysis });
    applyStudioPanelAnalysisPatch({ panelAnalysis: null }, store.getState, store.setState);
    expect(store.getState()).toMatchObject({ stageFailure: failure, panelAnalysis: null, error: "store-owned message", isSimulating: true });
  });
});
