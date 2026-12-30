// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio Zustand store
import type { ModelParameters } from "../modelInputs";
import type { SimulationSeedInput } from "../simulationSeed";
import type { EquationIrConfiguration } from "../equationIrConfig";
import type { EquationIRResult } from "../api/equationIrTypes";
import type { CompiledRtlReplay } from "../compilerStoreState";
// Studio store state shape and view-mode types.

import type { StudioGraphHistory } from "../studioGraphHistory";
import type { GraphJobRecovery } from "../graphJobRecovery";
import type { TrainingLiveAttachOutcome } from "../trainingLiveAttach";
import type { StudioGraphWorkspaceContext } from "../studioGraphWorkspace";
import type { StudioGraphIssueLocation } from "../studioGraphValidation";
import type {
  StudioTrialMode,
  HardwareNumericContract, CharacterizeResponse, CompileTraceability, ModelCosimReport, FICurveResponse, BifurcationResponse,
  SensitivityResponse, PrecisionResponse, HeatmapResponse, CompareResponse,
  NullclineResponse, FreqResponse, ImportedTrace, NetworkResult, NeuronTemplate,
  ModelSummary, ModelDetail, PresetSummary, SimulateResponse, SynthResult,
  SynthEstimate, MultiTargetResult, SynthToolInfo, SurrogateInfo, TrainingTargetProfile, TrainingEpochMetrics,
  TrainingWeightRestorePlan, TrainingWeightRestoreResult, TrainingWeightAttachResult,
  TrainingWeightLiveAttachResult, PopulationNode, PopulationModelContract, ProjectionEdge, GraphSimResult,
  DeletedProjectSummary, ProjectSaveResponse, ProjectSummary, PipelineResult,
  StudioAuditExport,
  StudioAuditStatus, StudioCapability, StudioAuditQuarantineArchivePurgeResult,
  StudioAuditQuarantineArchiveResult, StudioAuditQuarantineArchiveRetentionPlan,
  StudioAuditQuarantineArchiveRestoreResult, StudioAuditQuarantineArchiveValidation,
  StudioAuthSession, StudioEvidenceBundleRequest, StudioEvidenceBundleResponse,
  StudioIdentityBrowserUser, StudioIdentityBrowserUserCreate, StudioIdentityServiceAccount,
  StudioJobRecord, StudioJobStatus, StudioOperatorStatus, TrainingJobSummary,
  TrainingPreregistrationVerdict,
} from "../api/client";
import type { StudioSavedSession, StudioSessionWriteResult, StudioUnreadSession } from "../studioSessionEntries";
import type {
  StudioCandidateDraft,
  StudioProjectRevisionPointer,
  StudioProjectTrainingConfig,
} from "../studioProjectState";
import type { StudioNetworkParams } from "../studioInputState";
import type { EvidenceBundleSurface } from "../evidenceBundles";
import type { StudioBundleContext } from "../studioBundleContext";
import type { TrainingWeightRestoreVerification } from "../trainingRestore";
import type { TrainingConversionResult } from "../trainingConversion";
import type { GuidedFlowStepKey } from "../guidedFlowState";
import type { SpikeTriggeredAverage } from "../plots/analysisViews";
import type { PanelAnalysis } from "../panelAnalysis";
import type { ModelOpening } from "../studioAnalysisState";
import type { StudioResultInputs } from "../studioResultInputs";
import type { StudioReviewDraft, StudioReviewDrafts, StudioReviewRefusal } from "../studioReviewDiscussion";
import type { StudioStageFailure } from "./studioStageFailure";
import type { EventDetection } from "../studioEquationText";
import type { StudioSettledEquations } from "../studioEquationWork";

/** A template or an example that is to be opened once the reader has decided about their own equations. */
export interface StudioExampleWaiting {
  kind: "template" | "example";
  /** The template's name, or the example's id. */
  id: string;
  /** What the reader calls it. */
  title: string;
}

/** A submission the service refused because its project had moved on, with what keeping it needs. */
export interface StudioRefusedEdit {
  /** Its number among the saves of the page. */
  submission: number;
  /** The work it was made of, which changes when another project or session is opened. */
  work: number;
  /** The project it was for, the revision it was based on, and the identity of that project. */
  name: string;
  baseRevision: number;
  projectId: string | null;
  /** What was submitted, whatever has been edited since. */
  state: Record<string, unknown>;
}

/** Whether a run is driven by a catalogue model or by an ODE. */
export type SourceMode = "model" | "ode";
/** Every panel the Studio can show. */
export type ViewTab = "trace" | "phase" | "isi" | "fi-curve" | "bifurcation" |
  "sensitivity" | "precision" | "heatmap" | "verilog" | "code" |
  "compare" | "freq" | "sta" | "characterize" | "multi" | "network" | "ir" | "synth" | "train" | "canvas" | "delays" | "admin" | "candidate" | "fit" | "review";
export type { EvidenceBundleSurface };

/**
 * The whole Studio: every field it holds, and every action that changes one.
 *
 * Data and actions are declared together because that is what a component
 * selects from, and split apart by `StudioStateData` and `StudioStoreActions`
 * below for the two places that need one half without the other.
 */
export interface StudioState extends StudioSettledEquations {
  sourceMode: SourceMode;
  equations: string[];
  threshold: string;
  reset: string;
  detection: EventDetection;
  odeParams: Record<string, number>;
  odeInit: Record<string, number>;
  equationIrConfig: EquationIrConfiguration;
  models: ModelSummary[];
  /** Last catalogue or initial model-detail failure; cleared after a successful retry. */
  modelsError: string | null;
  selectedModelName: string;
  modelDetail: ModelDetail | null;
  modelParams: ModelParameters;
  /** The saved setting stays visible even if this compiler no longer offers it. */
  modelFunctionLowering: string;
  modelIntegrator: string;
  modelQFormat: string;
  modelCompilerNotice: string | null;
  capabilities: StudioCapability[];
  capabilitiesLoading: boolean;
  capabilitiesError: string | null;
  authSession: StudioAuthSession | null;
  authLoading: boolean;
  authError: string | null;
  /** The person has signed out: this page shows nothing any more, and a fresh one is to take its place. */
  signedOut: boolean;
  auditStatus: StudioAuditStatus | null;
  auditExport: StudioAuditExport | null;
  auditArchive: StudioAuditQuarantineArchiveResult | null;
  auditArchiveRetention: StudioAuditQuarantineArchiveRetentionPlan | null;
  auditArchivePurge: StudioAuditQuarantineArchivePurgeResult | null;
  auditArchiveRestore: StudioAuditQuarantineArchiveRestoreResult | null;
  auditArchiveValidation: StudioAuditQuarantineArchiveValidation | null;
  evidenceBundle: StudioEvidenceBundleResponse | null;
  bundleContexts: Partial<Record<EvidenceBundleSurface, StudioBundleContext>>;
  evidenceBundleError: string | null;
  evidenceBundleLoading: boolean;
  projectEvidenceBundle: StudioEvidenceBundleResponse | null;
  projectEvidenceBundleError: string | null;
  projectEvidenceBundleLoading: boolean;
  compileEvidenceBundle: StudioEvidenceBundleResponse | null;
  compileEvidenceBundleError: string | null;
  compileEvidenceBundleLoading: boolean;
  synthesisEvidenceBundle: StudioEvidenceBundleResponse | null;
  synthesisEvidenceBundleError: string | null;
  synthesisEvidenceBundleLoading: boolean;
  jobStatus: StudioJobStatus | null;
  jobRecords: StudioJobRecord[];
  identityBrowserUsers: StudioIdentityBrowserUser[];
  identityServiceAccounts: StudioIdentityServiceAccount[];
  operatorStatus: StudioOperatorStatus | null;
  auditLoading: boolean;
  auditError: string | null;
  templates: NeuronTemplate[];
  /** Template-list failure, independent of model loading and simulation. */
  templatesError: string | null;
  presets: PresetSummary[];
  /** Preset-list failure, independent of model loading and simulation. */
  presetsError: string | null;
  dt: number;
  duration: number;
  current: number;
  protocol: string;
  frequencyHz: number;
  seed: SimulationSeedInput | null;
  trial: StudioTrialMode;
  result: SimulateResponse | null;
  fiResult: FICurveResponse | null;
  bifResult: BifurcationResponse | null;
  sensResult: SensitivityResponse | null;
  precResult: PrecisionResponse | null;
  heatmapResult: HeatmapResponse | null;
  heatmapExperimentKey: string | null;
  /** The model last chosen as B for a comparison, empty for none; see `studioComparedModel`. */
  compareModel: string;
  compareResult: CompareResponse | null;
  nullclineResult: NullclineResponse | null;
  /** Identity of the displayed field, independent of later analyses. */
  nullclineExperimentKey: string | null;
  freqResult: FreqResponse | null;
  staResult: SpikeTriggeredAverage | null;
  charResult: CharacterizeResponse | null;
  /**
   * The experiment `result` was produced under, or `null` when none has been.
   *
   * A run is evidence only of the configuration that produced it. The guided
   * workflow compares this against the configuration in force, so a trace left
   * over from a model the reader has since replaced stops counting as a
   * completed simulation instead of quietly satisfying the step.
   */
  resultExperimentKey: string | null;
  /**
   * The experiment the most recent analysis was produced under.
   *
   * One key for all nine analyses: the workflow's analyse step asks whether
   * some analysis of the current run exists, not which one.
   */
  analysisExperimentKey: string | null;
  /** What each result on the page was computed with, to tell when the page has moved on. */
  resultInputs: StudioResultInputs;
  multiResults: SimulateResponse[] | null;
  importedTrace: ImportedTrace | null;
  networkResult: NetworkResult | null;
  networkParams: StudioNetworkParams;
  verilogSrc: string;
  irText: string;
  irResult: EquationIRResult | null;
  /** Actual request identity of the current native graph; withdrawn with its outputs. */
  irRequestKey: string | null;
  svSource: string;
  irErrors: string[];
  compileTraceability: CompileTraceability | null;
  compiledRtlReplay: CompiledRtlReplay | null;
  /** Measurements of the currently displayed RTL, including the submitted parameter overrides. */
  compiledNumericContract: HardwareNumericContract | null;
  cosimResult: ModelCosimReport | null;
  synthTarget: string;
  /** Local selection generation, never part of a saved project or hardware digest. */
  synthTargetRevision: number;
  synthResult: SynthResult | null;
  synthEstimate: SynthEstimate | null;
  multiTargetResult: MultiTargetResult | null;
  latestSynthesisJobId: string | null;
  latestMultiTargetSynthesisJobId: string | null;
  toolsAvailable: Record<string, SynthToolInfo> | null;
  /** Failure of the list of synthesis tools, shown apart from other errors with a retry of its own. */
  toolsAvailableError: string | null;
  /** Candidate model drafts the workspace holds, each exactly as typed. */
  candidates: StudioCandidateDraft[];
  graphPopulations: PopulationNode[];
  /** Graph edits that can be stepped back and forward; layout moves are not edits. */
  graphHistory: StudioGraphHistory;
  graphProjections: ProjectionEdge[];
  graphModels: string[];
  /** Failure of the population model list, shown apart from other errors with a retry of its own. */
  graphModelsError: string | null;
  graphSimResult: GraphSimResult | null;
  /** Stable graph workspace identity, retained in named sessions and server projects. */
  graphWorkspaceId: string;
  /** New object on every workspace restore, including an identical graph. Never persisted. */
  graphContextToken: StudioGraphWorkspaceContext;
  /** Only exact retry input and a selected job pointer; completed result bytes are reverified. */
  graphJobRecovery: GraphJobRecovery | null;
  progressPct: number;
  progressMsg: string;
  graphErrors: string[];
  /**
   * The same failures, each resolved to the population or projection it is
   * about. Kept beside `graphErrors` rather than replacing it, because a
   * caller that only wants the sentences should not have to locate them.
   */
  graphIssues: StudioGraphIssueLocation[];
  /** Which projection the property editor is editing, if any. */
  selectedProjectionId: string | null;
  /** Which population the property editor is editing, if any. */
  selectedPopulationId: string | null;
  /**
   * Every population the canvas currently has selected.
   *
   * Separate from the editor's single selection: a duplicate operates on a
   * whole group, and the editor on exactly one.
   */
  selectedPopulationIds: string[];
  /**
   * What the last graph operation did, in words, or `null`.
   *
   * A duplicate leaves projections at the boundary of its selection, and that
   * is not visible in the diagram; it has to be said.
   */
  graphNotice: string | null;
  /**
   * The contract of the selected population's model, once it has arrived.
   *
   * Which constructor fields a population may override is the server's answer,
   * so the editor waits for it rather than offering a guess.
   */
  populationModelContract: PopulationModelContract | null;
  projectSaveResult: ProjectSaveResponse | null;
  /** The workspace revision the editor loaded or last wrote. */
  projectRevision: StudioProjectRevisionPointer | null;
  /** Rises with each project that is opened, also with the same one again. What belongs to one opening begins anew with it. */
  projectOpened: number;
  /** Workspaces waiting in the recoverable trash, newest first. */
  deletedProjects: DeletedProjectSummary[];
  /** Failure of the list of deleted projects, shown apart from other errors with a retry of its own. */
  deletedProjectsError: string | null;
  serverProjects: ProjectSummary[];
  /** Failure of the project list, shown apart from other errors with a retry of its own. */
  serverProjectsError: string | null;
  pipelineResult: PipelineResult | null;
  /** Invalidate pending evidence even when an edit is undone before delivery. */
  pipelineInputRevision: number;
  /**
   * A pipeline run is in flight. It takes a minute or more (synthesis), and
   * the canvas said nothing while it ran but an ellipsis on another button.
   */
  pipelineRunning: boolean;
  trainingJobId: string | null;
  trainingStatus: string;
  /** The selected run's public failure, until dismissed or another run is opened. */
  trainingRunNotice: string | null;
  /** A refused checkpoint stays visible until dismissal, a successful import or sign-out. */
  trainingCheckpointNotice: string | null;
  trainingEpochs: TrainingEpochMetrics[];
  trainingJobs: TrainingJobSummary[];
  trainingJobsLoading: boolean;
  trainingJobsError: string | null;
  /** The retained run's configuration, separate from editable project settings. */
  trainingObservedConfig: StudioProjectTrainingConfig | null;
  /** How the selected finished run met the criterion stored before it started. */
  trainingPreregistrationVerdict: TrainingPreregistrationVerdict | null;
  /** The selected finished conversion run's converted and source accuracy. */
  trainingConversionResult: TrainingConversionResult | null;
  /**
   * The experiment the current training run was started under.
   *
   * Training is the one step whose artefact outlives its configuration on
   * purpose -- weights are restored into later runs -- so completion is bound
   * to the configuration that trained them rather than inferred from their
   * presence.
   */
  trainingExperimentKey: string | null;
  trainingWeightRestorePlan: TrainingWeightRestorePlan | null;
  trainingWeightRestoreVerification: TrainingWeightRestoreVerification | null;
  trainingWeightMaterialization: TrainingWeightRestoreResult | null;
  trainingWeightAttach: TrainingWeightAttachResult | null;
  trainingWeightLiveAttach: TrainingWeightLiveAttachResult | null;
  /** What the run on the page did with weights it was given while it went on. */
  trainingLiveAttachOutcome: TrainingLiveAttachOutcome | null;
  trainingSurrogates: SurrogateInfo[];
  /** Failure of the surrogate function list, shown apart from other errors with a retry of its own. */
  trainingSurrogatesError: string | null;
  /** Hardware profiles a conversion run can be calibrated for; empty until loaded. */
  trainingTargetProfiles: TrainingTargetProfile[];
  /** Failure of the target profile list, shown apart from other errors with a retry of its own. */
  trainingTargetProfilesError: string | null;
  trainingConfig: StudioProjectTrainingConfig;
  /** Local input identity of the generated script, separate from the server digest. */
  codeExperimentKey: string | null;
  codeScript: string;
  codeOneliner: string;
  /** Script that replays a saved pack and compares the run in full. */
  codeReplayScript: string;
  /** Digest of the exported effective experiment. */
  codeExperimentSha256: string;
  /** The sessions on view: those this page holds alone, then what the browser's storage held when it was last read. */
  savedSessions: StudioSavedSession[];
  /** Stored sessions that cannot be read. They stay in the storage until the reader removes them. */
  unreadSessions: StudioUnreadSession[];
  /** Outcome of the last change to the sessions; independent of simulation errors. */
  sessionWriteResult: StudioSessionWriteResult | null;
  error: string | null;
  /** The latest failed attempt at a workflow stage, with the experiment it failed under. */
  stageFailure: StudioStageFailure | null;
  /** Advice about the current draft (captureFailed) or a refusal by the named project. */
  projectSaveNotice: { name: string; message: string; captureFailed?: true } | null;
  /** Why a project that was asked for was not opened, until it is dismissed or the next one is asked for. */
  projectOpenNotice: string | null;
  /** Why the example that was chosen last was not opened, or null. */
  experimentOpenNotice: string | null;
  /** The template or example that was chosen while the reader's own equations stood unsaved, until they decide. */
  exampleWaiting: StudioExampleWaiting | null;
  /** What save conflicts have refused and the page offers to keep, in the order it was submitted. */
  refusedEdits: StudioRefusedEdit[];
  /** Whether a request to keep a refused edit is in flight. */
  keepingRefusedEdit: boolean;
  /** Outcome of the last attempt to save a refused edit as a separate project. */
  projectBranchMessage: string | null;
  /** The review comments that are being written or sent, or what became of the last ones, by what each is about. */
  reviewDrafts: StudioReviewDrafts;
  /**
   * Why a share or model link could not be applied. Kept apart from `error`,
   * which every run clears on starting: the startup simulation wiped the
   * message a moment after it appeared.
   */
  linkNotice: string | null;
  /** Feedback for the most recent attempt to copy a share link. */
  shareNotice: string | null;
  /** One run at a time: set by every simulation, analysis, compile, synthesis and graph run. */
  isSimulating: boolean;
  /**
   * What the current run is, named for the operator ("Simulation", "f-I curve",
   * "Network pipeline"). Read only while `isSimulating`; the busy flag alone
   * made every run read as "Simulation running".
   */
  busyWith: string;
  /** What the toolbar has running, or null; it does not hold the Studio as `isSimulating` does. See `panelAnalysis.ts`. */
  panelAnalysis: PanelAnalysis | null;
  /** The views of the runs whose outcome was dropped, because the settings had changed; see `withdrawnRuns.ts`. */
  withdrawnRuns: readonly ViewTab[];
  /**
   * What became of the details of the chosen model: on their way, not to be had, or there (null). Without them its
   * parameters and its step are not known.
   */
  modelOpening: ModelOpening;
  /**
   * A simulation was asked for while another run held the Studio, or the chosen model was still loading. It runs,
   * once, with the settings as they are when that is over; the status bar says so meanwhile.
   */
  simulationQueued: boolean;
  activeTab: ViewTab;
  modelFilter: string;
  sweepParam: string;

  setSourceMode: (m: SourceMode) => void;
  setEquations: (eqs: string[]) => void;
  setThreshold: (t: string) => void;
  setReset: (r: string) => void;
  setDetection: (d: EventDetection) => void;
  setOdeParam: (key: string, value: number) => void;
  setOdeInit: (key: string, value: number) => void;
  setEquationIrConfig: (config: EquationIrConfiguration) => void;
  runVerifyIR: () => Promise<void>;
  runReplayIR: () => Promise<void>;
  setModelParam: (key: string, value: number) => void;
  setModelFunctionLowering: (lowering: string) => void;
  setModelIntegrator: (integrator: string) => void;
  setModelQFormat: (qFormat: string) => void;
  setDt: (dt: number) => void;
  setDuration: (d: number) => void;
  setCurrent: (c: number) => void;
  setProtocol: (p: string) => void;
  setFrequencyHz: (frequencyHz: number) => void;
  setSeed: (seed: SimulationSeedInput | null) => void;
  setTrial: (trial: StudioTrialMode) => void;
  /** Replay the trial on view from now on, with the seed that its run drew. */
  keepTrial: () => void;
  setActiveTab: (tab: ViewTab) => void;
  /** Replace the workspace's candidate draft; an empty draft removes it. */
  setCandidateDraft: (text: string) => void;
  setModelFilter: (f: string) => void;
  setCompareModel: (name: string) => void;
  setSweepParam: (p: string) => void;

  loadTemplates: () => Promise<void>;
  loadModels: () => Promise<void>;
  loadPresets: () => Promise<void>;
  loadCapabilities: () => Promise<void>;
  loadAuthSession: () => Promise<void>;
  loginBrowserUser: (username: string, password: string) => Promise<void>;
  logoutBrowserUser: () => Promise<void>;
  loadAuditStatus: () => Promise<void>;
  loadAuditExport: () => Promise<void>;
  createAuditQuarantineArchive: (limit: number) => Promise<void>;
  validateAuditQuarantineArchive: (
    archive: Record<string, unknown>,
    manifest: Record<string, unknown> | null,
  ) => Promise<void>;
  loadAuditQuarantineArchiveRetention: (retainLatest: number) => Promise<void>;
  restoreAuditQuarantineArchive: (
    archive: Record<string, unknown>,
    manifest: Record<string, unknown> | null,
  ) => Promise<void>;
  purgeAuditQuarantineArchiveRetention: (retainLatest: number, reviewedJobIds: readonly string[]) => Promise<void>;
  createEvidenceBundle: (request: StudioEvidenceBundleRequest) => Promise<void>;
  createEvidenceBundleForSurface: (
    surface: EvidenceBundleSurface,
    request: StudioEvidenceBundleRequest,
  ) => Promise<void>;
  exportCompileEvidenceBundle: () => Promise<void>;
  downloadEvidenceBundleArtifact: (relativePath: string) => Promise<void>;
  downloadEvidenceBundleArtifactForSurface: (
    surface: EvidenceBundleSurface,
    relativePath: string,
  ) => Promise<void>;
  loadJobStatus: () => Promise<void>;
  loadIdentityServiceAccounts: () => Promise<void>;
  /** Create a user; it resolves to whether the service did and the person who asked is still signed in. */
  createIdentityBrowserUser: (create: StudioIdentityBrowserUserCreate) => Promise<boolean>;
  updateIdentityServiceAccount: (
    principalId: string,
    update: { active: boolean; expires_at_utc: string | null; roles: string[] },
  ) => Promise<boolean>;
  /** Change a user; it resolves to whether the service did and the person who asked is still signed in. */
  updateIdentityBrowserUser: (
    username: string,
    update: { active: boolean; expires_at_utc: string | null; roles: string[] },
  ) => Promise<boolean>;
  /** Give a user a new password; it resolves to whether the service did and the person who asked is still signed in. */
  rotateIdentityBrowserUserPassword: (username: string, password: string) => Promise<boolean>;
  loadOperatorStatus: () => Promise<void>;
  /** Open a template. While the reader's own equations stand unsaved, it asks first, unless `replace` says to go on. */
  selectTemplate: (name: string, replace?: boolean) => void;
  /** Choose a model; `keepCurrent` leaves the current as it is where the model has a default of its own. */
  selectModel: (name: string, keepCurrent?: boolean) => Promise<void>;
  /** Open an example. While the reader's own equations stand unsaved, it asks first, unless `replace` says to go on. */
  loadPreset: (id: string, replace?: boolean) => Promise<void>;
  runSimulation: () => Promise<void>;
  runFICurve: () => Promise<void>;
  runBifurcation: () => Promise<void>;
  runSensitivity: () => Promise<void>;
  runPrecision: () => Promise<void>;
  runHeatmap: () => Promise<void>;
  runCodegen: () => Promise<void>;
  exportReplayPack: () => Promise<void>;
  /** Download a cited notebook that carries and replays the sealed pack. */
  exportReplayNotebook: () => Promise<void>;
  runCompile: () => Promise<void>;
  runCosim: () => Promise<void>;
  runCharacterize: () => void;
  runMultiSimulate: (modelNames: string[]) => Promise<void>;
  runNetwork: () => Promise<void>;
  setNetworkParam: <K extends keyof StudioNetworkParams>(
    key: K,
    value: StudioNetworkParams[K],
  ) => void;
  importCSV: (csv: string) => Promise<void>;
  /** Compare the run on the page with a catalogue model under the same drive, or with a configuration of its own. */
  runCompare: (other: string | Record<string, unknown>) => Promise<void>;
  runNullclines: () => Promise<void>;
  runFreqResponse: () => Promise<void>;
  computeSTA: () => void;
  runBuildIR: () => Promise<void>;
  runEmitSV: () => Promise<void>;
  setSynthTarget: (t: string) => void;
  runSynthesis: () => Promise<void>;
  /** Record how a guided attempt at a stage ended: its failure, or `null` on success. */
  recordStageOutcome: (stage: GuidedFlowStepKey, failure: string | null) => void;
  runMultiTargetSynthesis: () => Promise<void>;
  runSynthEstimate: () => Promise<void>;
  checkSynthTools: () => Promise<void>;
  /** Resolves to why the service refused the save, or `null` once it stands. */
  saveProjectToServer: (name: string) => Promise<string | null>;
  /**
   * Store an edit a save conflict refused, as its own branch.
   *
   * A no-op unless the edit is still among `refusedEdits`, to which only a
   * conflict adds: there is nothing to keep otherwise.
   */
  keepRefusedEdit: (submission: number, branchName?: string) => Promise<void>;
  /** Write a comment on the revision that is open, or choose what it answers. Nothing changes while it is on its way. */
  writeReviewComment: (patch: Partial<Pick<StudioReviewDraft, "body" | "replyTo">>) => void;
  /** Send that comment, once. After a lost answer it waits until the discussion was read again. */
  sendReviewComment: () => Promise<void>;
  /**
   * Take note that the discussion was read.
   *
   * @param about - Whose discussion, of which revision.
   * @param refusal - What the page said of the comment on it when the reading began.
   */
  noteReviewRead: (about: string, refusal: StudioReviewRefusal | null) => void;
  /** Offer a refused edit no longer; it is held nowhere else. A no-op while an edit is being kept. */
  discardRefusedEdit: (submission: number) => void;
  /**
   * Apply the workspace a share link was opened with.
   *
   * A no-op without a link. When the link names a model this catalogue does
   * not hold — the corpus renames identities — it says so rather than
   * selecting nothing.
   */
  applyShareLink: () => Promise<void>;
  loadProjectFromServer: (name: string, revision?: number | null) => Promise<void>;
  listServerProjects: () => Promise<void>;
  /** Delete the project a list showed; one that has taken its name since stays. */
  deleteServerProject: (name: string, projectId: string | null) => Promise<void>;
  listDeletedServerProjects: () => Promise<void>;
  restoreDeletedServerProject: (token: string) => Promise<void>;
  runPipelineAction: () => Promise<void>;
  loadGraphModels: () => Promise<void>;
  addPopulation: (neuronType: "excitatory" | "inhibitory") => Promise<void>;
  /**
   * Delete populations and projections as one edit, which one undo takes back.
   *
   * Every projection into or out of a deleted population goes with it.
   */
  removeFromNetwork: (populationIds: readonly string[], projectionIds: readonly string[]) => void;
  removePopulation: (id: string) => void;
  undoGraphEdit: () => void;
  redoGraphEdit: () => void;
  updatePopulation: (id: string, updates: Partial<PopulationNode>) => void;
  addProjection: (sourceId: string, targetId: string) => Promise<void>;
  removeProjection: (id: string) => void;
  updateProjection: (id: string, updates: Partial<ProjectionEdge>) => void;
  /** Select the projection the property editor edits, or clear the selection. */
  selectProjection: (id: string | null) => void;
  /** Select the population the property editor edits, or clear the selection. */
  selectPopulation: (id: string | null) => void;
  /** Record the canvas's current multi-selection of populations. */
  selectPopulations: (ids: string[]) => void;
  /**
   * Duplicate the selected populations and the projections between them.
   *
   * A projection with one end outside the selection is not copied; the notice
   * says how many were left behind.
   */
  duplicateSelection: () => Promise<void>;
  /** Fetch the contract of one model, so its parameters can be edited. */
  loadPopulationModelContract: (model: string) => Promise<void>;
  /**
   * Ask the server whether the graph is admissible as it now stands.
   *
   * Separate from running it: an editor has to be able to check a change
   * without starting a simulation, and a graph the server accepts must clear
   * the previous refusal rather than leave it beside the fixed field.
   */
  validateGraphAction: () => Promise<void>;
  simulateGraphAction: () => Promise<void>;
  /** Write the canvas network as a NIR file and say what the file does not carry. */
  exportGraphNIR: () => Promise<void>;
  /** Download a notebook that rebuilds the canvas network by hand and checks its spikes. */
  exportGraphNotebook: () => Promise<void>;
  /** Replace the canvas with the network in a NIR file or a saved graph envelope. */
  importGraphNIR: (file: Blob & { name: string }) => Promise<void>;
  loadSurrogates: () => Promise<void>;
  loadTargetProfiles: () => Promise<void>;
  loadTrainingJobs: () => Promise<void>;
  selectTrainingJob: (jobId: string) => Promise<void>;
  startTraining: () => Promise<void>;
  stopTraining: () => Promise<void>;
  exportTrainingCheckpoint: () => Promise<void>;
  importTrainingCheckpointText: (checkpointJson: string | Promise<string>) => Promise<void>;
  verifyTrainingWeightRestoreArtifact: () => Promise<void>;
  exportTrainingWeightRestoreVerification: () => void;
  materializeTrainingWeights: () => Promise<void>;
  attachTrainingWeights: (mode?: "warm_start" | "exact_resume") => Promise<void>;
  liveAttachTrainingWeights: () => Promise<void>;
  setTrainingConfig: <K extends keyof StudioProjectTrainingConfig>(
    key: K,
    value: StudioProjectTrainingConfig[K],
  ) => void;
  autoSimulate: () => void;
  exportData: () => void;
  exportCSV: () => void;
  exportSVG: () => void;
  resetDefaults: () => void;
  /** Keep a snapshot in this page and return whether its browser copy was saved. */
  saveSession: (name: string) => StudioSessionWriteResult;
  /** Open the session on view under this id. */
  loadSession: (id: string) => void;
  /** Delete the session on view under this id, and no other of the same name. */
  deleteSession: (id: string) => void;
  /** Read the stored sessions again, after another tab has changed them. */
  refreshSessions: () => void;
  /** Remove the stored sessions that cannot be read. */
  removeUnreadSessions: () => void;
  shareURL: () => void;
  sweepParamY: string;
  setSweepParamY: (p: string) => void;
}

/**
 * The store's action half: every field of the state that is callable.
 *
 * Derived rather than written out, so an action added to `StudioState` is
 * automatically required of the actions factory instead of quietly becoming
 * optional. Before this existed the factory returned `Partial<StudioState>`
 * and the store was assembled through a cast, which meant a forgotten action
 * was a runtime `undefined` rather than a type error.
 */
export type StudioStoreActions = {
  [K in keyof StudioState as StudioState[K] extends (...args: never[]) => unknown
    ? K
    : never]: StudioState[K];
};

/** The store's data half: everything the state holds that is not an action. */
export type StudioStateData = Omit<StudioState, keyof StudioStoreActions>;
