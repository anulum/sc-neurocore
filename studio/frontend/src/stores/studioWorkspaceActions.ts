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
import { studioEquationsUnsaved } from "../studioEquationWork";
import { compilerConfigurationInvalidatedState, compilerCosimInvalidatedState } from "../compilerStoreState";
import {
  formerResultsClearedState,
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
  detectionState,
  resetState,
  sourceModeState,
  sweepParamState,
  sweepParamYState,
  thresholdState,
} from "../studioInputState";
import { drawnSeedOnView } from "./studioHeavyAnalysis";
import type { StudioExampleWaiting, StudioState, StudioStoreActions } from "./studioTypes";

/** What the reader has edited since a moment, as against what a choice made at that moment brings. */
interface LaterEdits {
  /** Whether the equations or the parameters of what is run were edited. */
  source: () => boolean;
  /** Leave the run settings that were edited out of what the choice brings. */
  keep: (patch: Partial<StudioState>) => Partial<StudioState>;
}

/**
 * The experiment workspace's actions: the inputs being edited, the template, model and preset catalogues they are
 * chosen from, the choices themselves, and the return to a model's defaults.
 */
export type StudioWorkspaceActions = Pick<StudioStoreActions,
  "setSourceMode" | "setEquations" | "setThreshold" | "setReset" | "setDetection" | "setOdeParam" | "setOdeInit" |
  "setModelParam" | "setModelFunctionLowering" | "setModelIntegrator" | "setModelQFormat" | "setDt" | "setDuration" | "setCurrent" |
  "setProtocol" | "setFrequencyHz" | "setSeed" | "setTrial" | "keepTrial" | "setActiveTab" | "setCandidateDraft" |
  "setModelFilter" | "setCompareModel" | "setSweepParam" | "setSweepParamY" | "loadTemplates" | "loadModels" |
  "loadPresets" |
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
 * A run setting that the reader edits while a choice is still loading stands: the choice brings the others. Equations
 * and parameters edited meanwhile are work that an example would replace, so the example is not opened then and the
 * page says so. Equations of the reader's own that were edited before and stand nowhere else are work as well: a template
 * or an example waits in `exampleWaiting` until the reader has decided about them. It sets both sources and every
 * setting of a run, so that the same example is stored and runs alike whatever was open. Whatever takes the page over,
 * the results of the former experiment go.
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
  /** Counts the edits of each run setting, by its field, and under "source" those of the equations and parameters. */
  const edits = new Map<string, number>();
  /** The selection whose details are on their way, by its version, or null. */
  let detailsPending: number | null = null;
  /**
   * The compiler settings stored with the model of the experiment restored last, or null once a model was chosen here.
   * Until that model's details are on the page, they are loaded beside what was stored, which its defaults must not replace.
   */
  let restoredChoices: SavedModelCompilerChoices | null = null;
  let modelsLoadVersion = 0;
  let presetsLoadVersion = 0;
  let templatesLoadVersion = 0;

  /**
   * Count an edit of the reader's.
   *
   * @param field - The run setting, or "source".
   */
  const edited = (field: "current" | "dt" | "duration" | "frequencyHz" | "protocol" | "seed" | "source" | "trial"): void => {
    edits.set(field, (edits.get(field) ?? 0) + 1);
  };

  /**
   * Note the edits made until now, as a choice begins to load.
   *
   * @returns What the reader has edited after that.
   */
  const editsFromNow = (): LaterEdits => {
    const before = new Map(edits);
    const stands = (field: string): boolean => edits.get(field) === before.get(field);
    return {
      source: () => !stands("source"),
      keep: (patch) => Object.fromEntries(Object.entries(patch).filter(([field]) => stands(field))),
    };
  };

  /**
   * Fetch the details of the model a selection is for, and mark them as on their way meanwhile.
   *
   * @param name - The model.
   * @param version - The selection.
   * @returns The details.
   */
  const fetchSelectedDetail = async (name: string, version: number): Promise<ModelDetail> => {
    detailsPending = version;
    set({ modelOpening: "loading" });
    try {
      return await fetchModelDetail(name);
    } finally {
      if (detailsPending === version) {
        detailsPending = null;
        set({ modelOpening: null });
      }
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
   * Load the details of a restored model beside its stored settings and run it.
   *
   * What was stored stands, the model's defaults fill only the compiler settings that were not. It rejects when the
   * details cannot be loaded, and the settings stay for the next attempt.
   *
   * @param saved - The compiler settings stored with the model.
   */
  const openRestoredModel = async (saved: SavedModelCompilerChoices): Promise<void> => {
    const version = ++modelSelectionVersion;
    const detail = await fetchSelectedDetail(get().selectedModelName, version);
    if (version !== modelSelectionVersion) return;
    fill({ modelDetail: detail, ...restoreModelCompilerChoices(saved, detail, "model") });
    await get().runSimulation();
  };

  /**
   * Load a restored model and say on the page when its details cannot be loaded.
   *
   * @param saved - The compiler settings stored with the model.
   */
  const showRestoredModel = async (saved: SavedModelCompilerChoices): Promise<void> => {
    const opening = openRestoredModel(saved);
    const version = modelSelectionVersion;
    try {
      await opening;
    } catch (error: unknown) {
      if (version === modelSelectionVersion) {
        set(studioProjectFailureState(error, "Restored model details could not be loaded"));
      }
    }
  };

  /**
   * Show the experiment a project or a session has put on the page.
   *
   * @param saved - The restored workspace's explicit compiler settings.
   */
  const runRestoredExperiment = (saved: SavedModelCompilerChoices): void => {
    modelSelectionVersion += 1;
    experimentChoice += 1;
    const { sourceMode, selectedModelName } = get();
    restoredChoices = selectedModelName ? saved : null;
    set(formerResultsClearedState());
    if (sourceMode !== "model") {
      void get().runSimulation();
      return;
    }
    if (!selectedModelName) {
      set({ modelDetail: null });
      return;
    }
    void showRestoredModel(saved);
  };

  /**
   * Choose a model and take over its details.
   *
   * It rejects when the details cannot be loaded, so each caller reports the failure where its reader looks.
   *
   * @param name - The model.
   * @param later - What the reader has edited since the choice.
   * @param runtime - The run settings that the choice brings beside the model's own, null if it is the model alone.
   * @param params - The model parameters that the choice sets. One that the model does not have is not left out: the
   *   service refuses the run and names it.
   * @param keepCurrent - Whether the current stands over the model's own default, as a shared run's does.
   * @returns Whether the model is still the one that is wanted.
   */
  const takeModel = async (
    name: string, later: LaterEdits, runtime: Partial<StudioState> | null, params: Record<string, number> = {}, keepCurrent = false,
  ): Promise<boolean> => {
    const version = ++modelSelectionVersion;
    restoredChoices = null;
    fill({ ...modelSelectionStartedState(name), ...compilerConfigurationInvalidatedState() });
    const detail = await fetchSelectedDetail(name, version).catch((error: unknown) => {
      // Without the details, a run would take the step of the model before.
      if (version === modelSelectionVersion) set({ modelOpening: "failed" });
      throw error;
    });
    // An older request may finish after a newer model has been selected.
    if (version !== modelSelectionVersion) return false;
    // The step belongs to the model: one that was edited meanwhile was that of the experiment before it.
    const own = modelDetailLoadedState(detail, keepCurrent);
    fill({
      ...later.keep({ ...own, ...runtime }), dt: detail.dt, modelParams: { ...own.modelParams, ...params }, modelCompilerNotice: null,
    });
    return true;
  };

  /**
   * Choose a model, take over its details and run it.
   *
   * @param name - The model.
   * @param keepCurrent - Whether the current stands over the model's own default, as a shared run's does.
   */
  const openModel = async (name: string, keepCurrent = false): Promise<void> => {
    // Resolve once the model's first run is over, so whatever is asked for next is not refused as busy.
    if (await takeModel(name, editsFromNow(), null, {}, keepCurrent)) await get().runSimulation();
  };

  /** Outdate the model that is loading and forget the stored settings of a restored one, as equations take the page over. */
  const leaveModel = (): void => {
    modelSelectionVersion += 1;
    restoredChoices = null;
  };

  /**
   * Let an example wait while the reader's own equations stand on the page and nowhere else, since it would replace them.
   *
   * @param example - The example.
   * @param replace - Whether the reader has decided to go on.
   * @returns Whether it waits.
   */
  const waits = (example: StudioExampleWaiting, replace: boolean): boolean => {
    const waiting = !replace && studioEquationsUnsaved(get());
    set({ exampleWaiting: waiting ? example : null });
    return waiting;
  };

  const actions: StudioWorkspaceActions = {
  setSourceMode: (m) => {
    const changed = get().sourceMode !== m;
    if (changed) chooseExperiment();
    if (m === "ode") modelSelectionVersion += 1;
    set({ ...sourceModeState(m), ...(changed ? formerResultsClearedState() : {}), ...compilerConfigurationInvalidatedState() });
    if (m === "model" && get().modelDetail === null) {
      // Without a chosen model, the first of the catalogue opens as on a fresh page; loadModels opens it if the list is not here yet.
      const name = get().selectedModelName || get().models[0]?.name;
      if (restoredChoices !== null) void showRestoredModel(restoredChoices);
      else if (name !== undefined) void get().selectModel(name);
    } else if (changed) {
      // The run on screen belongs to the other source. Switching to the ODE
      // editor kept showing the catalogue model's trace, spike statistics
      // and firing pattern beside the equations until something was edited.
      get().autoSimulate();
    }
  },
  setEquations: (eqs) => {
    edited("source");
    set({ ...equationsState(eqs), ...compilerConfigurationInvalidatedState() });
    get().autoSimulate();
  },
  setThreshold: (t) => {
    edited("source");
    set({ ...thresholdState(t), ...compilerConfigurationInvalidatedState() });
    get().autoSimulate();
  },
  setReset: (r) => {
    edited("source");
    set({ ...resetState(r), ...compilerConfigurationInvalidatedState() });
    get().autoSimulate();
  },
  setDetection: (d) => {
    if (d === get().detection) return;
    edited("source");
    set({ ...detectionState(d), ...compilerConfigurationInvalidatedState() });
    get().autoSimulate();
  },
  setOdeParam: (key, value) => {
    edited("source");
    set((s) => ({
      ...numberRecordEntryState("odeParams", s.odeParams, key, value),
      ...compilerConfigurationInvalidatedState(),
    }));
    get().autoSimulate();
  },
  setOdeInit: (key, value) => {
    edited("source");
    set((s) => ({
      ...numberRecordEntryState("odeInit", s.odeInit, key, value),
      ...compilerConfigurationInvalidatedState(),
    }));
    get().autoSimulate();
  },
  setModelParam: (key, value) => {
    edited("source");
    set((s) => ({
      ...numberRecordEntryState("modelParams", s.modelParams, key, value),
      ...compilerConfigurationInvalidatedState(),
    }));
    get().autoSimulate();
  },
  setModelFunctionLowering: (modelFunctionLowering) => {
    edited("source");
    set({ modelFunctionLowering, modelCompilerNotice: null, ...compilerConfigurationInvalidatedState() });
  },
  setModelIntegrator: (modelIntegrator) => {
    edited("source");
    set({ modelIntegrator, modelCompilerNotice: null, ...compilerConfigurationInvalidatedState() });
  },
  setModelQFormat: (modelQFormat) => {
    edited("source");
    set({ modelQFormat, modelCompilerNotice: null, ...compilerConfigurationInvalidatedState() });
  },
  setDt: (dt) => {
    // The step of a model says nothing about the equations that may be loading.
    if (get().sourceMode === "ode") edited("dt");
    set({ ...dtState(dt), ...compilerConfigurationInvalidatedState() });
    get().autoSimulate();
  },
  setDuration: (d) => { edited("duration"); set(durationState(d)); get().autoSimulate(); },
  setCurrent: (c) => {
    edited("current");
    set({ ...currentState(c), ...compilerCosimInvalidatedState(get().sourceMode === "model") });
    get().autoSimulate();
  },
  setProtocol: (p) => { edited("protocol"); set(protocolState(p)); get().autoSimulate(); },
  setFrequencyHz: (frequencyHz) => { edited("frequencyHz"); set(frequencyHzState(frequencyHz)); get().autoSimulate(); },
  setSeed: (seed) => { edited("seed"); set(seedState(seed, get().sourceMode === "model" ? get().modelParams : undefined)); get().autoSimulate(); },
  setTrial: (trial) => { edited("trial"); set(trialState(trial)); get().autoSimulate(); },
  keepTrial: () => {
    const seed = drawnSeedOnView(get());
    if (seed === null) return;
    edited("trial");
    set(trialState("replay"));
    get().setSeed(seed);
  },
  setActiveTab: (tab) => { set(activeTabState(tab)); },
  setCandidateDraft: (text) => { set({ candidates: text === "" ? [] : [{ text }] }); },
  setModelFilter: (f) => { set(modelFilterState(f)); },
  setCompareModel: (compareModel) => { set({ compareModel }); },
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
        const selection = restoredChoices === null
          ? openModel(state.selectedModelName || firstModel.name) : openRestoredModel(restoredChoices);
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

  selectTemplate: (name, replace = false) => {
    const template = get().templates.find((candidate) => candidate.name === name);
    if (template === undefined || waits({ kind: "template", id: name, title: template.description }, replace)) return;
    chooseExperiment();
    leaveModel();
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

  loadPreset: async (id, replace = false) => {
    const title = get().presets.find((known) => known.id === id)?.title ?? id;
    if (waits({ kind: "example", id, title }, replace)) return;
    const choice = chooseExperiment();
    const later = editsFromNow(), { equationIrConfig } = get();
    set({ experimentOpenNotice: null });
    try {
      const preset = await fetchPreset(id);
      if (choice === experimentChoice && (later.source() || get().equationIrConfig !== equationIrConfig)) {
        set({ experimentOpenNotice: `The experiment "${title}" was not opened: the equations or parameters on the page were changed while it was loading. Choose it again to replace them.` });
        return;
      }
      for (const step of presetLoadSteps(presetSelection(preset))) {
        // The preset, its model and its run each take time, and the reader may have chosen something else meanwhile.
        if (choice !== experimentChoice) return;
        switch (step.kind) {
          case "open-model":
            await takeModel(step.modelName, later, step.runtime, step.params);
            break;
          case "set-equations":
            leaveModel();
            fill({ ...later.keep(step.state), ...compilerConfigurationInvalidatedState() });
            break;
          case "open-view":
            set(activeTabState(step.activeTab));
            break;
          case "simulate":
            await get().runSimulation();
            // An analysis of what the service refuses to run would only replace the refusal.
            if (get().error !== null) return;
            break;
          case "run-fi-curve":
            void get().runFICurve();
            break;
          case "run-precision":
            void get().runPrecision();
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
