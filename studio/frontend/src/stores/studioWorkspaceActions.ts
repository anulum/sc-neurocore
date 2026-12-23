// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio experiment workspace actions

import {
  fetchTemplates, fetchModels, fetchModelDetail, fetchPresets, fetchPreset, type ModelDetail,
} from "../api/client";
import { failureText } from "../failureText";
import { restoreModelCompilerChoices, type SavedModelCompilerChoices } from "../modelCompilerPersistence";
import { studioAnalysisFailureState } from "../studioAnalysisState";
import { studioProjectFailureState } from "../studioProjectState";
import type { StudioWorkspaceVersions } from "../studioWorkspaceOrder";
import { compilerConfigurationInvalidatedState, compilerCosimInvalidatedState } from "../compilerStoreState";
import {
  modelDetailLoadedState,
  modelSelectionStartedState,
  modelsLoadedState,
  presetLoadSteps,
  presetSelection,
  presetsLoadedState,
  templateSelectedState,
  templatesLoadedState,
} from "../modelSelectionStoreState";
import {
  frequencyHzState,
  seedState,
  trialState,
  activeTabState,
  currentState,
  dtState,
  durationState,
  equationsState,
  modelDefaultsState,
  modelFilterState,
  numberRecordEntryState,
  protocolState,
  resetState,
  sourceModeState,
  sweepParamState,
  sweepParamYState,
  thresholdState,
} from "../studioInputState";
import type { StudioState, StudioStoreActions } from "./studioTypes";

/**
 * The experiment workspace's actions: the inputs being edited, the template, model and preset catalogues they are
 * chosen from, the choices themselves, and the return to a model's defaults.
 */
export type StudioWorkspaceActions = Pick<StudioStoreActions,
  "setSourceMode" | "setEquations" | "setThreshold" | "setReset" | "setOdeParam" | "setOdeInit" |
  "setModelParam" | "setModelIntegrator" | "setModelQFormat" | "setDt" | "setDuration" | "setCurrent" |
  "setProtocol" | "setFrequencyHz" | "setSeed" | "setTrial" | "setActiveTab" | "setCandidateDraft" |
  "setModelFilter" | "setSweepParam" | "setSweepParamY" | "loadTemplates" | "loadModels" | "loadPresets" |
  "selectTemplate" | "selectModel" | "loadPreset" | "resetDefaults">;

/** The workspace actions, and the step that shows a restored experiment. */
export interface StudioWorkspaceActionBinding {
  /** The actions the store exposes. */
  readonly actions: StudioWorkspaceActions;
  /**
   * Show a restored experiment: load the restored model's details without replacing the restored inputs, then run
   * the simulation. The project and saved-session actions call it after they restore a workspace.
   */
  readonly runRestoredExperiment: (saved: SavedModelCompilerChoices) => void;
}

/**
 * Bind the experiment workspace to the Studio store.
 *
 * The inputs of the experiment (the source, the equations and parameters, the stimulus and what is on screen) are
 * edited here, and the catalogues of templates, models and presets are loaded and chosen from. A choice of model, a
 * switch of source and a restored experiment each outdate the model details still on their way; the counters that do
 * so live in this closure, which is why the restore step is returned with the actions.
 *
 * A preset or a project that is still loading gives way to what the reader chose after it. A choice made here is counted
 * in `versions.chosen`, by which a project that arrives after it knows that it must not replace it. A project retires a
 * pending preset only when it has arrived: one that cannot be loaded must not leave the preset half applied. What a
 * preset or a model's details fill in while a project is on its way is noted in `versions.asked`, so that it does not
 * pass for an edit of the reader's.
 *
 * @param set - Writes a patch into the store.
 * @param get - Reads the store as it stands.
 * @param versions - Per-store counters, shared with server projects and local sessions.
 * @returns The actions and the restore step.
 */
export function createStudioWorkspaceActions(
  set: (partial: Partial<StudioState> | ((state: StudioState) => Partial<StudioState>)) => void,
  get: () => StudioState,
  versions: StudioWorkspaceVersions,
): StudioWorkspaceActionBinding {
  let modelSelectionVersion = 0;
  /**
   * Counts what the reader chose to experiment on, and each restored experiment as it arrives. The model the catalogue
   * opens with is not the reader's choice, so it does not count.
   */
  let experimentChoice = 0;
  /** Counts the currents the reader set, so that a model still loading does not put its default over a newer one. */
  let currentEdits = 0;
  /** The selection whose details are on their way, by its version, or null. */
  let detailsPending: number | null = null;
  let modelsLoadVersion = 0;
  let presetsLoadVersion = 0;
  let templatesLoadVersion = 0;

  /**
   * Fetch the details of the model a selection is for, and mark them as on their way meanwhile.
   *
   * @param name - The model.
   * @param version - The selection.
   * @returns The details.
   */
  const fetchSelectedDetail = async (name: string, version: number): Promise<ModelDetail> => {
    detailsPending = version;
    try {
      return await fetchModelDetail(name);
    } finally {
      if (detailsPending === version) detailsPending = null;
    }
  };

  /**
   * Put on the page what a choice or a restored experiment brings with it, which is no edit of the reader's.
   *
   * @param patch - What it brings.
   */
  const fill = (patch: Partial<StudioState>): void => {
    set(patch);
    versions.asked = { ...versions.asked, ...patch };
  };

  /**
   * Note that the reader chose something to experiment on, which a project that is still loading must not replace.
   *
   * @returns The number of the choice.
   */
  const chooseExperiment = (): number => {
    versions.chosen += 1;
    return ++experimentChoice;
  };

  /**
   * Fetch metadata for the restored model and bind its saved compiler options.
   *
   * @param saved - The restored workspace's explicit compiler settings.
   */
  const runRestoredExperiment = (saved: SavedModelCompilerChoices): void => {
    const version = ++modelSelectionVersion;
    experimentChoice += 1;
    const { sourceMode, selectedModelName } = get();
    if (sourceMode !== "model") {
      void get().runSimulation();
      return;
    }
    if (!selectedModelName) {
      set({ modelDetail: null });
      return;
    }
    void fetchSelectedDetail(selectedModelName, version).then((detail) => {
      if (version !== modelSelectionVersion) return;
      fill({ modelDetail: detail, ...restoreModelCompilerChoices(saved, detail, sourceMode) });
      void get().runSimulation();
    }).catch((error: unknown) => {
      if (version === modelSelectionVersion) {
        set(studioProjectFailureState(error, "Restored model details could not be loaded"));
      }
    });
  };

  /**
   * Choose a model, take over its details and run it.
   *
   * It rejects when the details cannot be loaded, so each caller reports the failure where its reader looks.
   *
   * @param name - The model.
   * @param keepCurrent - Whether the current stands over the model's own default, as a shared run's does.
   */
  const openModel = async (name: string, keepCurrent = false): Promise<void> => {
    const version = ++modelSelectionVersion;
    const edits = currentEdits;
    fill({ ...modelSelectionStartedState(name), ...compilerConfigurationInvalidatedState() });
    const detail = await fetchSelectedDetail(name, version);
    // An older request may finish after a newer model has been selected.
    if (version !== modelSelectionVersion) return;
    fill({ ...modelDetailLoadedState(detail, keepCurrent || edits !== currentEdits), modelCompilerNotice: null });
    // Resolve once the model's first run is over, so whatever is asked for next is not refused as busy.
    await get().runSimulation();
  };

  const actions: StudioWorkspaceActions = {
  setSourceMode: (m) => {
    const changed = get().sourceMode !== m;
    if (changed) chooseExperiment();
    if (m === "ode") modelSelectionVersion += 1;
    set({ ...sourceModeState(m), ...compilerConfigurationInvalidatedState() });
    if (m === "model" && get().modelDetail === null && get().selectedModelName) {
      void get().selectModel(get().selectedModelName);
    } else if (changed) {
      // The run on screen belongs to the other source. Switching to the ODE
      // editor kept showing the catalogue model's trace, spike statistics
      // and firing pattern beside the equations until something was edited.
      get().autoSimulate();
    }
  },
  setEquations: (eqs) => {
    set({ ...equationsState(eqs), ...compilerConfigurationInvalidatedState() });
    get().autoSimulate();
  },
  setThreshold: (t) => {
    set({ ...thresholdState(t), ...compilerConfigurationInvalidatedState() });
    get().autoSimulate();
  },
  setReset: (r) => {
    set({ ...resetState(r), ...compilerConfigurationInvalidatedState() });
    get().autoSimulate();
  },
  setOdeParam: (key, value) => {
    set((s) => ({
      ...numberRecordEntryState("odeParams", s.odeParams, key, value),
      ...compilerConfigurationInvalidatedState(),
    }));
    get().autoSimulate();
  },
  setOdeInit: (key, value) => {
    set((s) => ({
      ...numberRecordEntryState("odeInit", s.odeInit, key, value),
      ...compilerConfigurationInvalidatedState(),
    }));
    get().autoSimulate();
  },
  setModelParam: (key, value) => {
    set((s) => ({
      ...numberRecordEntryState("modelParams", s.modelParams, key, value),
      ...compilerConfigurationInvalidatedState(),
    }));
    get().autoSimulate();
  },
  setModelIntegrator: (modelIntegrator) => { set({
    modelIntegrator, modelCompilerNotice: null,
    ...compilerConfigurationInvalidatedState(),
  }); },
  setModelQFormat: (modelQFormat) => { set({
    modelQFormat, modelCompilerNotice: null,
    ...compilerConfigurationInvalidatedState(),
  }); },
  setDt: (dt) => {
    set({ ...dtState(dt), ...compilerConfigurationInvalidatedState() });
    get().autoSimulate();
  },
  setDuration: (d) => { set(durationState(d)); get().autoSimulate(); },
  setCurrent: (c) => {
    currentEdits += 1;
    set({ ...currentState(c), ...compilerCosimInvalidatedState(get().sourceMode === "model") });
    get().autoSimulate();
  },
  setProtocol: (p) => { set(protocolState(p)); get().autoSimulate(); },
  setFrequencyHz: (frequencyHz) => { set(frequencyHzState(frequencyHz)); get().autoSimulate(); },
  setSeed: (seed) => { set(seedState(seed, get().sourceMode === "model" ? get().modelParams : undefined)); get().autoSimulate(); },
  setTrial: (trial) => { set(trialState(trial)); get().autoSimulate(); },
  setActiveTab: (tab) => { set(activeTabState(tab)); },
  setCandidateDraft: (text) => { set({ candidates: text === "" ? [] : [{ text }] }); },
  setModelFilter: (f) => { set(modelFilterState(f)); },
  setSweepParam: (p) => {
    // Sweep Y excludes X. Clear a displaced choice in the same update so
    // changing X again cannot silently restore a hidden parameter.
    set(p === get().sweepParamY
      ? { ...sweepParamState(p), ...sweepParamYState("") }
      : sweepParamState(p));
  },
  setSweepParamY: (p) => { set(sweepParamYState(p)); },

  loadTemplates: async () => {
    const version = ++templatesLoadVersion;
    try {
      const templates = await fetchTemplates();
      if (version === templatesLoadVersion) set({ ...templatesLoadedState(templates), templatesError: null });
    } catch (error: unknown) {
      if (version === templatesLoadVersion) {
        set({ templatesError: studioAnalysisFailureState(error).error });
      }
    }
  },

  loadModels: async () => {
    const version = ++modelsLoadVersion;
    let selectionVersion: number | null = null;
    try {
      const models = await fetchModels();
      if (version !== modelsLoadVersion) return;
      const state = get();
      set({ ...modelsLoadedState(models), modelsError: null });
      const firstModel = models[0];
      // A model whose details are still on their way is not opened a second time: that would put its defaults over
      // the settings of the experiment or session it is loading for.
      const refused = state.modelsError !== null && state.modelDetail === null
        && detailsPending !== modelSelectionVersion;
      if (firstModel !== undefined && state.sourceMode === "model" && (!state.selectedModelName || refused)) {
        const selection = openModel(state.selectedModelName || firstModel.name);
        selectionVersion = modelSelectionVersion;
        await selection;
      }
    } catch (error: unknown) {
      if (selectionVersion === null
        ? version === modelsLoadVersion : selectionVersion === modelSelectionVersion) {
        set({ modelsError: studioAnalysisFailureState(error).error });
      }
    }
  },
  loadPresets: async () => {
    const version = ++presetsLoadVersion;
    try {
      const presets = await fetchPresets();
      if (version === presetsLoadVersion) set({ ...presetsLoadedState(presets), presetsError: null });
    } catch (error: unknown) {
      if (version === presetsLoadVersion) {
        set({ presetsError: studioAnalysisFailureState(error).error });
      }
    }
  },

  selectTemplate: (name) => {
    const template = get().templates.find((candidate) => candidate.name === name);
    if (template === undefined) return;
    chooseExperiment();
    modelSelectionVersion += 1;
    set({ ...templateSelectedState(template), ...compilerConfigurationInvalidatedState() });
    void get().runSimulation();
  },

  selectModel: async (name, keepCurrent) => {
    chooseExperiment();
    const opening = openModel(name, keepCurrent);
    const version = modelSelectionVersion;
    try {
      await opening;
    } catch (error: unknown) {
      // A choice the reader has already replaced has nothing left to report.
      if (version === modelSelectionVersion) {
        set({ error: `The model ${name} could not be loaded (${failureText(error)}).` });
      }
    }
  },

  loadPreset: async (id) => {
    const choice = chooseExperiment();
    try {
      const preset = await fetchPreset(id);
      for (const step of presetLoadSteps(presetSelection(preset))) {
        // The preset and its model each take time to arrive, and the reader may have chosen something else meanwhile.
        if (choice !== experimentChoice) return;
        switch (step.kind) {
          case "choose-model":
            await openModel(step.modelName);
            break;
          case "apply-run-settings":
            fill(step.runtime);
            break;
          case "set-equations":
            modelSelectionVersion += 1;
            fill({ ...step.state, ...compilerConfigurationInvalidatedState() });
            break;
          case "run-fi-curve":
            void get().runFICurve();
            break;
          case "run-precision":
            void get().runPrecision();
            break;
          case "open-and-run":
            set(activeTabState(step.activeTab));
            void get().runSimulation();
            break;
        }
      }
    } catch (error: unknown) {
      if (choice === experimentChoice) {
        set({ error: `The experiment ${id} could not be loaded (${failureText(error)}).` });
      }
    }
  },

  resetDefaults: () => {
    const s = get();
    if (s.sourceMode === "model" && s.modelDetail) {
      set({ ...modelDefaultsState(s.modelDetail), ...compilerConfigurationInvalidatedState() });
    }
    void get().runSimulation();
  },
  };

  return { actions, runRestoredExperiment };
}
