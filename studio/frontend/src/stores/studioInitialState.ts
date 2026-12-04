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
import { readStoredStudioSessions } from "../studioSavedSessions";
import { defaultEquationIrConfiguration } from "../equationIrConfig";
import { initialGraphWorkspaceId } from "../graphJobRecovery";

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
  equations: ["dv/dt = -(v - E_L) / tau_m + I / C"],
  threshold: "v > -50", reset: "v = -65",
  // A small high-resistance cell: tau_m 20 ms, C 10 pF (R = 2 GΩ), I in pA.
  // Rheobase 7.5 pA; the Studio's default 10 pA fires about 36 Hz. The
  // previous C = 1 put v_inf at +35 mV and fired about 590 Hz at 10.
  odeParams: { E_L: -65, tau_m: 20, C: 10 },
  odeInit: { v: -65 },
  equationIrConfig: defaultEquationIrConfiguration(),
  modelsError: null, presetsError: null,
  models: [], selectedModelName: "", modelDetail: null, modelParams: {},
  modelIntegrator: "", modelQFormat: "Q8.8", modelCompilerNotice: null,
  capabilities: [], capabilitiesLoading: false, capabilitiesError: null,
  authSession: null, authLoading: false, authError: null,
  auditStatus: null, auditExport: null,
  auditArchive: null, auditArchiveRetention: null, auditArchivePurge: null,
  auditArchiveRestore: null, auditArchiveValidation: null,
  evidenceBundle: null, evidenceBundleError: null, evidenceBundleLoading: false,
  bundleContexts: {},
  projectEvidenceBundle: null, projectEvidenceBundleError: null, projectEvidenceBundleLoading: false,
  compileEvidenceBundle: null, compileEvidenceBundleError: null, compileEvidenceBundleLoading: false,
  synthesisEvidenceBundle: null, synthesisEvidenceBundleError: null, synthesisEvidenceBundleLoading: false,
  jobStatus: null, jobRecords: [],
  identityBrowserUsers: [], identityServiceAccounts: [], operatorStatus: null,
  auditLoading: false, auditError: null,
  templates: [], presets: [],
  dt: 0.1, duration: 100, current: 10, protocol: "constant",
  frequencyHz: 10, seed: null, trial: "replay",
  result: null, fiResult: null, bifResult: null, sensResult: null, precResult: null,
  heatmapResult: null, compareResult: null, nullclineResult: null,
  heatmapExperimentKey: null,
  freqResult: null, staResult: null,
  charResult: null, multiResults: null, importedTrace: null, networkResult: null,
  networkParams: { n_exc: 80, n_inh: 20, w_ee: 0.1, w_ei: 0.4, w_ie: 0.1, w_ii: 0.4, p_conn: 0.2, ext_rate: 12.0 },
  verilogSrc: "", irText: "", irResult: null, irRequestKey: null,
  svSource: "", irErrors: [] as string[], compileTraceability: null, compiledRtlReplay: null,
  cosimResult: null,
  progressPct: 0, progressMsg: "",
  candidates: [],
  graphPopulations: [], graphProjections: [], graphModels: [], graphSimResult: null, graphErrors: [], graphIssues: [], selectedProjectionId: null, selectedPopulationId: null, selectedPopulationIds: [],
  graphNotice: null,
  graphWorkspaceId: initialGraphWorkspaceId(), graphContextToken: { restored: false }, graphJobRecovery: null,
  populationModelContract: null,
  graphHistory: emptyGraphHistory(),
  projectSaveResult: null, projectRevision: null, serverProjects: [],
  deletedProjects: [], pipelineResult: null, pipelineRunning: false,
  synthTarget: "ice40", synthResult: null, synthEstimate: null, multiTargetResult: null,
  latestSynthesisJobId: null, latestMultiTargetSynthesisJobId: null, toolsAvailable: null,
  trainingJobId: null, trainingStatus: "idle", trainingEpochs: [],
  trainingJobs: [], trainingJobsLoading: false, trainingJobsError: null,
  trainingObservedConfig: null, trainingPreregistrationVerdict: null, trainingConversionResult: null,
  trainingWeightRestorePlan: null, trainingWeightRestoreVerification: null,
  trainingWeightMaterialization: null, trainingWeightAttach: null,
  trainingWeightLiveAttach: null,
  trainingSurrogates: [], trainingTargetProfiles: [],
  trainingConfig: {
    dataset: "synthetic", epochs: 10, batch_size: 64, lr: 0.001,
    hidden: [128], timesteps: 25, surrogate: "atan_surrogate",
    learn_beta: false, learn_threshold: false,
  },
  codeScript: "", codeOneliner: "", codeReplayScript: "", codeExperimentSha256: "",
  savedSessions: readStoredStudioSessions(),
  sessionWriteResult: null,
  resultExperimentKey: null, analysisExperimentKey: null, trainingExperimentKey: null,
  error: null, stageFailure: null, projectSaveNotice: null, refusedEdit: null, keepingRefusedEdit: false, projectBranchMessage: null, linkNotice: null, shareNotice: null, isSimulating: false, busyWith: "",
  activeTab: "trace", modelFilter: "", sweepParam: "", sweepParamY: "",

} satisfies StudioStateData;
