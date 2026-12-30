// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio Zustand store
// Default initial field values for the Studio Zustand store.

import { emptyGraphHistory } from "../studioGraphHistory";
import type { StudioStateData } from "./studioTypes";
import { openStudioSessions } from "../studioSessionEntries";
import { freshEquationWork, settledEquationsState } from "../studioEquationWork";
import { NO_MODEL, UNSTATED_RUN_SETTINGS } from "../modelSelectionStoreState";
import { DEFAULT_PRECISION_Q_FORMAT } from "../studioSimulationConfig";
import { initialGraphWorkspaceId } from "../graphJobRecovery";
import { studioAdminSessionState } from "../adminStoreState";
import { beginPage } from "../studioFreshPage";

/** Read first of all: after a sign-out, nothing below may start from what the tab still remembers. */
const signOutNotice = beginPage();

/**
 * What every Studio field holds before anything has happened.
 *
 * Declared with `satisfies` rather than annotated, so each literal keeps its
 * own narrow type -- `sourceMode` stays `"model"` and not `string` -- while
 * still being checked against the state it initialises. That is what lets the
 * store be assembled without a cast: an annotation would widen the literals
 * and a cast would stop checking them altogether.
 *
 * The actions are attached in `studio.ts`; this is only the data.
 */
export const studioInitialData = {
  sourceMode: "model",
  ...settledEquationsState(freshEquationWork()),
  modelsError: null, presetsError: null, templatesError: null,
  models: [], ...NO_MODEL, modelQFormat: DEFAULT_PRECISION_Q_FORMAT,
  capabilities: [], capabilitiesLoading: false, capabilitiesError: null,
  authSession: null, authLoading: false, authError: signOutNotice, signedOut: false,
  ...studioAdminSessionState,
  templates: [], presets: [],
  dt: 0.1, duration: 100, current: 10, protocol: "constant",
  ...UNSTATED_RUN_SETTINGS, seed: null,
  result: null, fiResult: null, bifResult: null, sensResult: null, precResult: null,
  heatmapResult: null, compareModel: "", compareResult: null, nullclineResult: null, nullclineExperimentKey: null,
  heatmapExperimentKey: null,
  freqResult: null, staResult: null,
  charResult: null, multiResults: null, importedTrace: null, networkResult: null,
  networkParams: { n_exc: 80, n_inh: 20, w_ee: 0.1, w_ei: 0.4, w_ie: 0.1, w_ii: 0.4, p_conn: 0.2, ext_rate: 12.0 },
  verilogSrc: "", irText: "", irResult: null, irRequestKey: null,
  svSource: "", irErrors: [] as string[], compileTraceability: null, compiledRtlReplay: null,
  compiledNumericContract: null, cosimResult: null,
  progressPct: 0, progressMsg: "",
  candidates: [],
  graphPopulations: [], graphProjections: [], graphModels: [], graphSimResult: null, graphErrors: [], graphIssues: [], selectedProjectionId: null, selectedPopulationId: null, selectedPopulationIds: [],
  graphNotice: null, graphModelsError: null,
  graphWorkspaceId: initialGraphWorkspaceId(), graphContextToken: { restored: false }, graphJobRecovery: null,
  populationModelContract: null,
  graphHistory: emptyGraphHistory(),
  projectSaveResult: null, projectRevision: null, projectOpened: 0, serverProjects: [], serverProjectsError: null,
  deletedProjects: [], deletedProjectsError: null, pipelineResult: null, pipelineRunning: false, pipelineInputRevision: 0,
  synthTarget: "ice40", synthTargetRevision: 0, synthResult: null, synthEstimate: null, multiTargetResult: null,
  latestSynthesisJobId: null, latestMultiTargetSynthesisJobId: null, toolsAvailable: null, toolsAvailableError: null,
  trainingJobId: null, trainingStatus: "idle", trainingRunNotice: null, trainingCheckpointNotice: null, trainingEpochs: [],
  trainingJobs: [], trainingJobsLoading: false, trainingJobsError: null,
  trainingObservedConfig: null, trainingPreregistrationVerdict: null, trainingConversionResult: null,
  trainingWeightRestorePlan: null, trainingWeightRestoreVerification: null,
  trainingWeightMaterialization: null, trainingWeightAttach: null,
  trainingWeightLiveAttach: null, trainingLiveAttachOutcome: null,
  trainingSurrogates: [], trainingSurrogatesError: null, trainingTargetProfiles: [], trainingTargetProfilesError: null,
  trainingConfig: {
    dataset: "synthetic", epochs: 10, batch_size: 64, lr: 0.001,
    hidden: [128], timesteps: 25, surrogate: "atan_surrogate",
    learn_beta: false, learn_threshold: false,
  },
  codeExperimentKey: null, codeScript: "", codeOneliner: "", codeReplayScript: "", codeExperimentSha256: "",
  ...openStudioSessions(),
  sessionWriteResult: null,
  resultInputs: {}, resultExperimentKey: null, analysisExperimentKey: null, trainingExperimentKey: null,
  error: null, stageFailure: null, projectSaveNotice: null, projectOpenNotice: null, experimentOpenNotice: null, exampleWaiting: null, refusedEdits: [], keepingRefusedEdit: false, projectBranchMessage: null, reviewDrafts: {}, linkNotice: null, shareNotice: null, isSimulating: false, busyWith: "", panelAnalysis: null, withdrawnRuns: [], modelOpening: null, simulationQueued: false,
  activeTab: "trace", modelFilter: "", sweepParam: "", sweepParamY: "",

} satisfies StudioStateData;
