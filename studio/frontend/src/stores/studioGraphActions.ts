// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio graph-editing actions

import { studioAnalysisErrorState, studioBusyRefusalState } from "../studioAnalysisState";
import { graphInputsChanged } from "../studioGraphAccountStore";
import { runBegunState, runWithdrawnState } from "../withdrawnRuns";
import {
  graphEditRecorded,
  graphRedone,
  graphSnapshotOf,
  graphUndone,
  isLayoutOnlyUpdate,
  type StudioGraphHistory,
  type StudioGraphHistoryStep,
  type StudioGraphRunSettings,
  type StudioGraphSnapshot,
} from "../studioGraphHistory";
import {
  type NetworkGraph,
  type PopulationNode,
  type ProjectionEdge,
  fetchGraphModels as apiFetchGraphModels,
  createPopulation as apiCreatePop,
  createProjection as apiCreateProj,
  simulateGraph as apiSimGraph,
  graphModelContract as apiGraphModelContract,
  validateGraph as apiValidateGraph,
  exportNIR as apiExportNIR,
  fetchNetworkNotebook,
  importNIR as apiImportNIR,
  runPipeline as apiRunPipeline,
} from "../api/client";
import {
  studioDefaultPopulationRequest,
  studioDefaultProjectionRequest,
  studioGraphFailureState,
  studioGraphImportedState,
  studioGraphModelsLoadedState,
  studioGraphSimulationCompletedState,
  studioGraphSimulationStartState,
  studioGraphWithout,
  studioPipelineCompletedState,
  studioPipelineStartState,
  studioPopulationAddedState,
  studioPopulationUpdatedState,
  studioProjectionAddedState,
  studioProjectionUpdatedState,
} from "../studioGraphRequests";
import { studioGraphValidatedState, studioGraphValidationLocatedState } from "../studioGraphValidation";
import { studioDuplicatePlan, studioDuplicateSummary } from "../studioGraphDuplicate";
import { downloadBrowserArtefact } from "../browserArtefactDownload";
import { networkStep, openNetworkRequest, stepOfNetwork } from "../studioOpenNetwork";
import { askedNow, forWhoAsked } from "../personAtPage";
import {
  networkNirExportNotice,
  networkNirExportPlan,
  networkNirImportNotice,
  networkNirImportRequest,
} from "../networkNirExport";
import { listLoad } from "./studioListLoad";
import type { StudioState, StudioStoreActions } from "./studioTypes";

/**
 * The graph the store currently holds, as a history snapshot.
 *
 * @param state - The store's graph fields.
 * @returns The snapshot.
 */
function studioGraphSnapshotFrom(state: {
  graphPopulations: PopulationNode[];
  graphProjections: ProjectionEdge[];
}): StudioGraphSnapshot {
  return graphSnapshotOf(state.graphPopulations, state.graphProjections);
}

/**
 * The graph the canvas holds and the settings of its run, for a step that may replace both.
 *
 * @param state - The store as it stands.
 * @returns The snapshot.
 */
function studioGraphRunSnapshotFrom(state: StudioState): StudioGraphSnapshot {
  const { duration, seed } = state;
  return { ...studioGraphSnapshotFrom(state), settings: { dt: networkStep(state), duration, seed } };
}

/**
 * The history after recording the graph as it stands before an edit.
 *
 * The snapshot is taken *before* the edit, which is what makes undo restore
 * the state the reader was looking at rather than the one they just created.
 *
 * @param state - The store's graph and history fields.
 * @returns The history with that snapshot recorded.
 */
function studioGraphEditRecordedFrom(state: {
  graphHistory: StudioGraphHistory;
  graphPopulations: PopulationNode[];
  graphProjections: ProjectionEdge[];
}): StudioGraphHistory {
  return graphEditRecorded(state.graphHistory, studioGraphSnapshotFrom(state));
}

/**
 * The state patch that reinstates one recorded graph.
 *
 * @param step - The history step to reinstate.
 * @param open - The experiment that is open, in whose unit the step is set.
 * @returns The patch: the graph as it was, with the settings the step brings back, and the history that produced it.
 */
function studioGraphRestoredState(step: StudioGraphHistoryStep, open: StudioState): Partial<StudioGraphRunSettings> & {
  graphHistory: StudioGraphHistory;
  graphPopulations: PopulationNode[];
  graphProjections: ProjectionEdge[];
  selectedPopulationIds: string[];
  selectedPopulationId: null;
  selectedProjectionId: null;
  graphNotice: null;
} {
  const { settings } = step.snapshot;
  return {
    selectedPopulationIds: [],
    selectedPopulationId: null,
    selectedProjectionId: null,
    graphNotice: null,
    graphHistory: step.history,
    graphPopulations: step.snapshot.populations,
    graphProjections: step.snapshot.projections,
    ...(settings === undefined ? {} : { ...settings, dt: stepOfNetwork(settings.dt, open) }),
  };
}

/**
 * The graph-editing actions: the network's populations and projections, their history, its files, and
 * its run through the hardware pipeline.
 */
export type StudioGraphActions = Pick<StudioStoreActions,
  "loadGraphModels" | "addPopulation" | "removeFromNetwork" | "removePopulation" | "updatePopulation" | "undoGraphEdit" | "redoGraphEdit" | "addProjection" | "removeProjection" | "updateProjection" | "selectProjection" | "selectPopulations" | "duplicateSelection" | "selectPopulation" | "loadPopulationModelContract" | "validateGraphAction" | "simulateGraphAction" | "exportGraphNIR" | "exportGraphNotebook" | "importGraphNIR" | "runPipelineAction">;

/**
 * Bind the graph-editing actions to the Studio store.
 *
 * The network graph is edited, undone and redone here, validated and simulated
 * through the server, run through the hardware pipeline for the chosen synthesis
 * target, and written to and read from NIR and notebook files. The
 * history of edits lives in the store; the only state kept in this closure is
 * the chain that runs population adds one after another, and the counts that
 * tell which answer is awaited.
 *
 * An edit that waits for the server belongs to the network it was asked for.
 * When another one has taken its place by then, nothing is sent any more, and
 * neither the answer nor the refusal reaches the page.
 *
 * @param set - Writes a patch into the store.
 * @param get - Reads the store as it stands.
 * @returns The graph-editing actions.
 */
export function createStudioGraphActions(
  set: (partial: Partial<StudioState> | ((state: StudioState) => Partial<StudioState>)) => void,
  get: () => StudioState,
): StudioGraphActions {
  // The adds of populations still waiting for the server, run one after another.
  let populationAdds: Promise<void> = Promise.resolve();
  // The model contract asked for last. The editor shows one population, so an earlier answer has no reader.
  let contractVersion = 0;
  // The check of the network asked for last. The answer to an earlier one is about a network edited since.
  let checkVersion = 0;
  // The file asked for last, and how many files have replaced the network so far.
  let importVersion = 0;
  let imports = 0;

  /**
   * Remember the workspace something is asked for in.
   *
   * @returns Whether it is still open, with the same person at the page.
   */
  const workspaceAsked = (): (() => boolean) => {
    const context = get().graphContextToken, theirs = askedNow();
    return () => get().graphContextToken === context && theirs();
  };

  /**
   * Remember the network an edit is asked for.
   *
   * @returns Whether the editor still holds it, however it was edited since.
   */
  const networkAsked = (): (() => boolean) => {
    const open = workspaceAsked(), file = imports;
    return () => open() && imports === file;
  };

  /**
   * Ask the server for a file of the network on the canvas and save it.
   *
   * The file and what is said about it are for the person who asked, whatever network they have opened meanwhile.
   * The page then says that it speaks of another one, and a refusal is no error of the one that is open.
   *
   * @param ask - Requests the file.
   * @param save - Writes the file, and gives what the page says about it.
   * @param failure - What the page says when the refusal gives no reason.
   */
  const saveNetworkFile = async <Made>(
    ask: (graph: NetworkGraph) => Promise<Made>, save: (made: Made) => string, failure: string,
  ): Promise<void> => {
    const s = get(), here = networkAsked();
    const ofTheOneLeft = (text: string) => ({ graphNotice: `About the network you left: ${text}` });
    await forWhoAsked(() => ask(openNetworkRequest(s)), (made) => {
      const said = save(made);
      set(here() ? { graphNotice: said } : ofTheOneLeft(said));
    }, (e) => {
      const refused = studioGraphFailureState(e, failure);
      set(here() ? refused : ofTheOneLeft(refused.error));
    });
  };

  return {
  loadGraphModels: listLoad(set, "graphModelsError",
    async () => studioGraphModelsLoadedState(await apiFetchGraphModels())),

  addPopulation: (neuronType) => {
    const awaited = networkAsked();
    // The label and position come from the population count, so an add reads
    // that count only after every earlier add has been answered and applied:
    // two adds made before the server answers would otherwise share both.
    const add = async () => {
      if (!awaited()) return;
      try {
        const s = get();
        const pop = await apiCreatePop(studioDefaultPopulationRequest(neuronType, s.graphPopulations.length));
        if (awaited()) {
          set((prev) => ({
            ...studioPopulationAddedState(prev.graphPopulations, pop),
            graphHistory: studioGraphEditRecordedFrom(prev),
          }));
        }
      } catch (e) { if (awaited()) set(studioGraphFailureState(e, "Population creation failed")); }
    };
    // `add` settles without rejecting, since everything it does before the
    // failure report is inside the `try`, so the chain never stops.
    populationAdds = populationAdds.then(add);
    return populationAdds;
  },

  removeFromNetwork: (populationIds, projectionIds) => {
    set((s) => {
      const graph = studioGraphWithout({
        populations: s.graphPopulations,
        projections: s.graphProjections,
      }, populationIds, projectionIds);
      if (graph.populations.length === s.graphPopulations.length
        && graph.projections.length === s.graphProjections.length) {
        return {};
      }
      const kept = new Set(graph.populations.map((population) => population.id));
      const survives = graph.projections.some(
        (projection) => projection.id === s.selectedProjectionId,
      );
      return {
        graphHistory: studioGraphEditRecordedFrom(s),
        graphPopulations: graph.populations,
        graphProjections: graph.projections,
        // Deleting a population takes its projections with it, and one of
        // them may be the projection the editor is editing: writing to one
        // that is no longer in the graph would write fields into nothing.
        selectedPopulationIds: s.selectedPopulationIds.filter((selected) => kept.has(selected)),
        selectedPopulationId: s.selectedPopulationId !== null && kept.has(s.selectedPopulationId)
          ? s.selectedPopulationId : null,
        selectedProjectionId: survives ? s.selectedProjectionId : null,
      };
    });
  },

  removePopulation: (id) => { get().removeFromNetwork([id], []); },

  updatePopulation: (id, updates) => {
    set((s) => {
      const patch = studioPopulationUpdatedState(s.graphPopulations, id, updates);
      // A drag writes a position on every frame; those are not edits to undo.
      if (isLayoutOnlyUpdate(updates)) {
        return patch;
      }
      return { ...patch, graphHistory: studioGraphEditRecordedFrom(s) };
    });
    // The editor offers the parameters of the model just chosen, which only that model's contract names.
    if (updates.model !== undefined && get().selectedPopulationId === id) {
      void get().loadPopulationModelContract(updates.model);
    }
  },

  undoGraphEdit: () => {
    set((s) => {
      const step = graphUndone(s.graphHistory, studioGraphRunSnapshotFrom(s));
      return step === null ? {} : studioGraphRestoredState(step, s);
    });
  },

  redoGraphEdit: () => {
    set((s) => {
      const step = graphRedone(s.graphHistory, studioGraphRunSnapshotFrom(s));
      return step === null ? {} : studioGraphRestoredState(step, s);
    });
  },

  addProjection: async (sourceId, targetId) => {
    const awaited = networkAsked();
    const populationOf = (id: string) => get().graphPopulations.find((population) => population.id === id);
    const source = populationOf(sourceId);
    if (!source || !populationOf(targetId)) {
      const missing = source ? `Target population ${targetId}` : `Source population ${sourceId}`;
      set(studioGraphFailureState(new Error(`${missing} not found`), "Projection creation failed"));
      return;
    }
    try {
      const proj = await apiCreateProj(studioDefaultProjectionRequest(sourceId, targetId, source.neuron_type, networkStep(get())));
      if (!awaited()) return;
      if (!populationOf(sourceId) || !populationOf(targetId)) {
        // An edit made while the server answered took an end away, and a projection without it cannot run.
        set({ graphNotice: "The projection was not added: a population it was to join has left the network." });
        return;
      }
      set((prev) => ({
        ...studioProjectionAddedState(prev.graphProjections, proj),
        graphHistory: studioGraphEditRecordedFrom(prev),
      }));
    } catch (e) { if (awaited()) set(studioGraphFailureState(e, "Projection creation failed")); }
  },

  removeProjection: (id) => { get().removeFromNetwork([], [id]); },

  updateProjection: (id, updates) => {
    set((s) => ({
      ...studioProjectionUpdatedState(s.graphProjections, id, updates),
      graphHistory: studioGraphEditRecordedFrom(s),
    }));
  },

  selectProjection: (id) => {
    set({ selectedProjectionId: id, selectedPopulationId: null });
  },

  selectPopulations: (ids) => {
    set({ selectedPopulationIds: ids });
  },

  duplicateSelection: async () => {
    const s = get(), open = workspaceAsked();
    const plan = studioDuplicatePlan(s.graphPopulations, s.graphProjections, s.selectedPopulationIds);
    if (plan.populations.length === 0) {
      set({ graphNotice: null });
      return;
    }
    let patch: Partial<StudioState>;
    try {
      // Identity is the server's: a client that minted ids would be a second
      // implementation of it, free to collide with the first.
      const created = new Map<string, string>();
      const populations: PopulationNode[] = [];
      for (const copy of plan.populations) {
        const made = await apiCreatePop({
          count: copy.count,
          drive: copy.drive,
          label: copy.label,
          model: copy.model,
          neuron_type: copy.neuron_type,
          params: copy.params,
          x: copy.x,
          y: copy.y,
        });
        created.set(copy.sourceId, made.id);
        populations.push(made);
      }
      const projections: ProjectionEdge[] = [];
      for (const copy of plan.projections) {
        const source = created.get(copy.sourceId);
        const target = created.get(copy.targetId);
        if (source === undefined || target === undefined) {
          // The plan only ever carries projections whose both endpoints were
          // copied, so this cannot happen — and if it ever did, dropping the
          // projection would hand back a graph quietly smaller than the one
          // the user asked for, which reads as success.
          throw new Error(
            `Duplicate produced a projection whose endpoint was not copied: ${copy.sourceId} → ${copy.targetId}`,
          );
        }
        const made = await apiCreateProj({
          delay: copy.delay,
          probability: copy.probability,
          rule: copy.rule,
          source_id: source,
          target_id: target,
          weight: copy.weight,
        });
        // The creation route carries neither seed nor autapses, and both are
        // executed; they are applied here so the copy runs as its original does.
        projections.push({
          ...made,
          ...(copy.autapses === undefined ? {} : { autapses: copy.autapses }),
          ...(copy.seed === undefined ? {} : { seed: copy.seed }),
        });
      }
      patch = {
        graphHistory: studioGraphEditRecordedFrom(s),
        selectedPopulationId: null,
        selectedProjectionId: null,
        graphNotice: studioDuplicateSummary(plan),
        graphPopulations: [...s.graphPopulations, ...populations],
        graphProjections: [...s.graphProjections, ...projections],
        selectedPopulationIds: populations.map((population) => population.id),
      };
    } catch (e) {
      patch = studioGraphFailureState(e, "Duplicating the selection failed");
    }
    // A response belongs to the graph and selection that requested the copy.
    // In particular, never replace an intervening edit's undo history.
    if (!open()) return;
    const current = get();
    if (current.graphPopulations !== s.graphPopulations || current.graphProjections !== s.graphProjections ||
        current.selectedPopulationIds !== s.selectedPopulationIds) {
      set({ graphNotice: "The network or selection changed. Select the populations again to duplicate them." });
      return;
    }
    set(patch);
  },

  selectPopulation: (id) => {
    set({ selectedPopulationId: id, selectedProjectionId: null });
    if (id === null) return;
    const population = get().graphPopulations.find((one) => one.id === id);
    if (population !== undefined) {
      void get().loadPopulationModelContract(population.model);
    }
  },

  loadPopulationModelContract: async (model) => {
    const version = ++contractVersion;
    if (get().populationModelContract?.model === model) return;
    let patch: Partial<StudioState>;
    try {
      patch = { populationModelContract: await apiGraphModelContract(model) };
    } catch (e) {
      // The parameters simply are not offered without their contract; the
      // identity and drive fields still are, and the failure is reported
      // rather than shown as a model with no parameters.
      patch = {
        ...studioGraphFailureState(e, `Model contract for ${model} could not be loaded`),
        populationModelContract: null,
      };
    }
    if (version === contractVersion) set(patch);
  },

  validateGraphAction: async () => {
    const s = get();
    const version = ++checkVersion;
    if (s.graphPopulations.length === 0) {
      // An empty canvas holds nothing that could be refused.
      set({ graphErrors: [], graphIssues: [] });
      return;
    }
    let patch: Partial<StudioState>;
    try {
      const graph = openNetworkRequest(s);
      const validation = await apiValidateGraph(graph);
      patch = studioGraphValidatedState(validation, s.graphPopulations, s.graphProjections);
    } catch (e) {
      patch = studioGraphFailureState(e, "Graph validation failed");
    }
    if (version !== checkVersion) return;
    const current = get();
    if (graphInputsChanged(s, current)) return current.validateGraphAction();
    set(patch);
  },

  simulateGraphAction: async () => {
    const s = get();
    if (s.isSimulating) {
      set(studioBusyRefusalState());
      return;
    }
    set({ ...studioGraphSimulationStartState(), ...runBegunState("canvas", s) });
    // Check every terminal patch, including refusals and transport errors.
    const finish = (patch: Partial<StudioState>) => {
      const current = get();
      // To another person at the page the run says nothing.
      if (current.authSession?.principal_id !== s.authSession?.principal_id) set({ isSimulating: false });
      else set(graphInputsChanged(s, current) ? runWithdrawnState("canvas", current) : patch);
    };
    try {
      const graph = openNetworkRequest(s);
      const validation = await apiValidateGraph(graph);
      if (!validation.valid) {
        finish(studioGraphValidationLocatedState(validation, s.graphPopulations, s.graphProjections));
        return;
      }
      const graphSimResult = await apiSimGraph(graph);
      finish(studioGraphSimulationCompletedState(graphSimResult));
    } catch (e) { finish(studioGraphFailureState(e, "Graph simulation failed", { clearBusy: true })); }
  },

  exportGraphNIR: () => saveNetworkFile(apiExportNIR, (exported) => {
    networkNirExportPlan(exported).writeArtefact();
    return networkNirExportNotice(exported);
  }, "Graph NIR export failed"),

  exportGraphNotebook: () => saveNetworkFile(fetchNetworkNotebook, (notebook) => {
    downloadBrowserArtefact(
      new Blob([JSON.stringify(notebook, null, 1)], { type: "application/x-ipynb+json" }),
      "network-tutorial.ipynb",
    );
    return "Notebook written: it rebuilds this network step by step and checks its spikes against this run.";
  }, "Network notebook export failed"),

  importGraphNIR: async (file) => {
    const s = get(), open = workspaceAsked(), version = ++importVersion;
    // Of two files the one chosen last is wanted, whichever the server has read first.
    const awaited = () => open() && version === importVersion;
    // A file that would take back edits made since it was chosen does not replace the network.
    const wanted = () => {
      if (!awaited()) return false;
      if (!graphInputsChanged(s, get())) return true;
      set({ graphNotice: "The file was not imported: the network was edited while it was read. Import it again to replace the network." });
      return false;
    };
    try {
      const request = await networkNirImportRequest(file);
      if (!wanted()) return;
      const imported = await apiImportNIR(request);
      if (!wanted()) return;
      imports += 1;
      const { dt } = imported.graph;
      set((prev) => ({
        ...studioGraphImportedState(imported.graph),
        ...(dt === undefined ? {} : { dt: stepOfNetwork(dt, prev) }),
        graphNotice: networkNirImportNotice(imported),
        // The file brings its own timestep, duration and seed, and Undo gives back those it replaced.
        graphHistory: graphEditRecorded(prev.graphHistory, studioGraphRunSnapshotFrom(prev)),
      }));
    } catch (e) { if (awaited()) set(studioGraphFailureState(e, "Graph NIR import failed")); }
  },

  runPipelineAction: async () => {
    const s = get();
    if (s.isSimulating) {
      set(studioBusyRefusalState());
      return;
    }
    if (s.graphPopulations.length === 0) {
      set(studioAnalysisErrorState("The network has no populations yet; add one before running the pipeline."));
      return;
    }
    set({ ...studioPipelineStartState(), ...runBegunState("canvas", s) });
    // Keep the busy lock until the backend responds, even after the editor changes.
    const finish = (patch: Partial<StudioState>) => {
      const current = get();
      if (current.pipelineInputRevision === s.pipelineInputRevision) set(patch);
      else if (current.authSession?.principal_id !== s.authSession?.principal_id) set({ pipelineRunning: false, isSimulating: false });
      else set({ ...runWithdrawnState("canvas", current), pipelineRunning: false });
    };
    try {
      const graph = openNetworkRequest(s);
      const pipelineResult = await apiRunPipeline(graph, s.synthTarget);
      finish(studioPipelineCompletedState(pipelineResult));
    } catch (e) {
      finish({ ...studioGraphFailureState(e, "Pipeline run failed", { clearBusy: true }), pipelineRunning: false });
    }
  },
  };
}
