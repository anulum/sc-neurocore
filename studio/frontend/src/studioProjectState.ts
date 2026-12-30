// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio project state snapshot helpers
import { readModelParameters, type ModelParameters } from "./modelInputs";
import { readModelCompilerChoices, snapshotModelCompilerChoices, type SavedModelCompilerChoices } from "./modelCompilerPersistence";
import { readSimulationSeed, type SimulationSeedInput } from "./simulationSeed";
import { readEquationIrConfiguration, type EquationIrConfiguration } from "./equationIrConfig";
import { saveStudioGraphWorkspace, restoreStudioGraphWorkspace, type StudioGraphWorkspaceInput, type StudioGraphWorkspaceRestoreState } from "./studioGraphWorkspace";

/**
 * Turning the store into a saved workspace, and a saved workspace back.
 *
 * The two directions are deliberately asymmetric. Saving takes a typed
 * snapshot of what the store holds. Loading reads a document that may have
 * been written by an older build, so every field goes through an accessor with
 * a fallback for missing legacy fields. Explicitly malformed experiment fields
 * are refused: silently replacing a seed, trial or frequency would run a
 * different experiment.
 */

import { readEventTrainingData, type EventTrainingData } from "./studioEventTrainingData";
import { readTrainingPreregistration } from "./trainingPreregistration";
import { readTrainingModelKind, readTrainingTargetProfile } from "./trainingRequest";
import { StudioRequestError } from "./api/client";
import { type EventDetection, storedEquations, storedEventDetection } from "./studioEquationText";
import type {
  DeletedProjectSummary,
  PopulationNode,
  ProjectSaveResponse,
  ProjectSummary,
  ProjectionEdge,
  TrainingModelKind,
  TrainingPreregistration,
} from "./api/client";
import type { StudioSimulationSourceMode, StudioSimulationTrial } from "./studioSimulationConfig";
import { errorText } from "./failureText";

/** The training settings a workspace carries. */
export interface StudioProjectTrainingConfig {
  /** Absent for the spiking route; the cell settings below stay editable either way. */
  model_kind?: TrainingModelKind;
  /** A conversion run's target profile; kept while the kind changes, sent only with conversion. */
  target_profile?: string;
  dataset: string;
  epochs: number;
  batch_size: number;
  lr: number;
  hidden: number[];
  timesteps: number;
  surrogate: string;
  learn_beta: boolean;
  learn_threshold: boolean;
  seed?: number;
  max_grad_norm?: number;
  event_data?: EventTrainingData;
  preregistration?: TrainingPreregistration;
}

/** A candidate model draft, kept exactly as its author typed it. */
export interface StudioCandidateDraft {
  text: string;
}

/** Everything the store contributes to a snapshot. */
export interface StudioProjectSnapshotInput extends StudioGraphWorkspaceInput, SavedModelCompilerChoices {
  sourceMode: StudioSimulationSourceMode;
  equations: string[];
  threshold: string;
  reset: string;
  detection: EventDetection;
  odeParams: Record<string, number>;
  odeInit: Record<string, number>;
  equationIrConfig: EquationIrConfiguration;
  selectedModelName: string;
  modelParams: ModelParameters;
  dt: number;
  duration: number;
  current: number;
  protocol: string;
  /** Sine frequency in hertz, including when another protocol is selected. */
  frequencyHz: number;
  /** Explicit simulation seed, or null to use the model/playground default. */
  seed: SimulationSeedInput | null;
  /** Whether a reopened run replays its seed or requests a fresh trial. */
  trial: StudioSimulationTrial;
  graphPopulations: PopulationNode[];
  graphProjections: ProjectionEdge[];
  synthTarget: string;
  trainingConfig: StudioProjectTrainingConfig;
  /** Stored as the workspace's `candidates` block. */
  candidates: StudioCandidateDraft[];
}

/** A workspace as it is stored. */
export interface StudioProjectStateSnapshot
  extends StudioProjectSnapshotInput, Record<string, unknown> {}

/** Which workspace revision the editor is currently working from. */
export interface StudioProjectRevisionPointer {
  name: string;
  revision: number;
  /**
   * Which project had the name when it was opened or saved; null when the
   * service did not say. A project can be deleted and another one saved under
   * its name, beginning with revision 1 again.
   */
  projectId: string | null;
  /**
   * The digest of the state that was opened or saved; null when the service
   * did not say. The file of a revision can be repaired or replaced by hand,
   * so the number alone does not tell what was read.
   */
  stateSha256: string | null;
}

/** A save succeeded: the revision it wrote and when. */
export interface StudioProjectSavedStatePatch {
  projectSaveResult: ProjectSaveResponse;
  projectRevision: StudioProjectRevisionPointer;
}

/** A deleted workspace came back, under the revision it returned at. */
export interface StudioProjectRestorePointerPatch {
  projectRevision: StudioProjectRevisionPointer | null;
}

/** The stored workspaces arrived. */
export interface StudioProjectListLoadedStatePatch {
  serverProjects: ProjectSummary[];
}

/** The recoverable trash arrived. */
export interface StudioProjectDeletedListedStatePatch {
  deletedProjects: DeletedProjectSummary[];
}

/**
 * The person signed out: the lists of the stored workspaces, readable only when signed in, are gone, and so are a
 * notice that names one and the comments that were being written on them.
 */
export interface StudioProjectSignedOutStatePatch {
  deletedProjects: [];
  deletedProjectsError: null;
  projectOpenNotice: null;
  reviewDrafts: Record<string, never>;
  serverProjects: [];
  serverProjectsError: null;
}

/** A workspace operation failed, with the message to show. */
export interface StudioProjectFailureStatePatch {
  error: string;
  /**
   * The workspace and revision a refused edit diverged from, when the refusal
   * was a save conflict. Present only then: it is what
   * `keepRefusedEdit` needs, and its absence is how the UI knows there is
   * nothing to keep.
   */
  refusedEdit?: { name: string; baseRevision: number } | null;
}

/**
 * Refuse an experiment the editor could not reopen, before either store writes it.
 *
 * Keep this check at the save actions. The editor and the simulation request
 * must still carry the exact draft, including a seed the user is correcting.
 *
 * @param input - The simulation settings in the open workspace.
 * @throws {Error} When a frequency, trial or seed cannot be read back.
 */
export function requireRestorableExperiment(
  input: Pick<StudioProjectSnapshotInput, "frequencyHz" | "trial" | "seed">,
): void {
  simulationFrequencyValue(input.frequencyHz);
  simulationTrialValue(input.trial);
  try {
    readSimulationSeed(input.seed);
  } catch {
    throw new Error("Enter a whole simulation seed from 0 to 9223372036854775807, or leave it empty.");
  }
}

/**
 * Take a snapshot of the store, for saving.
 *
 * @param input - What the store holds.
 * @returns The workspace to store.
 */
export function studioProjectSaveState(input: StudioProjectSnapshotInput): StudioProjectStateSnapshot {
  return {
    ...saveStudioGraphWorkspace(input),
    sourceMode: input.sourceMode,
    equations: input.equations,
    threshold: input.threshold,
    reset: input.reset,
    detection: input.detection,
    odeParams: input.odeParams,
    odeInit: input.odeInit,
    equationIrConfig: readEquationIrConfiguration(input.equationIrConfig),
    selectedModelName: input.selectedModelName,
    modelParams: input.modelParams,
    ...snapshotModelCompilerChoices(input),
    dt: input.dt,
    duration: input.duration,
    current: input.current,
    protocol: input.protocol,
    frequencyHz: input.frequencyHz,
    seed: input.seed,
    trial: input.trial,
    graphPopulations: structuredClone(input.graphPopulations),
    graphProjections: structuredClone(input.graphProjections),
    synthTarget: input.synthTarget,
    trainingConfig: input.trainingConfig,
    candidates: input.candidates,
  };
}

/**
 * Record a successful save.
 *
 * @param projectSaveResult - What the server wrote.
 * @returns The patch.
 */
export function studioProjectSavedState(
  projectSaveResult: ProjectSaveResponse,
): StudioProjectSavedStatePatch {
  return {
    projectRevision: {
      name: projectSaveResult.name,
      revision: projectSaveResult.revision,
      projectId: projectSaveResult.project_id,
      stateSha256: projectSaveResult.state_sha256,
    },
    projectSaveResult,
  };
}

/**
 * What a save under `name` started from: the revision and the project it states.
 *
 * Null means "the editor has not loaded this workspace", which the server
 * reads as a claim that it is new. Saving under a different name than the one
 * that was loaded is such a claim, so the pointer only counts for its own
 * workspace.
 *
 * @param pointer - The revision the editor loaded, if it loaded one.
 * @param name - The workspace being saved under.
 * @returns The revision and project to claim, or `null` for a new workspace.
 */
export function studioProjectSavedFrom(
  pointer: StudioProjectRevisionPointer | null,
  name: string,
): StudioProjectRevisionPointer | null {
  return pointer?.name === name ? pointer : null;
}

/**
 * Whether the service refused because the name holds another project, or none.
 *
 * @param error - Whatever the request threw or rejected with.
 * @returns Whether the project that was opened is gone from its name.
 */
export function isReplacedProject(error: unknown): boolean {
  return error instanceof StudioRequestError && recordValue(error.detail).error === "workspace_replaced";
}

/**
 * Whether the service refused a comment because the revision holds another state than the one it is about.
 *
 * @param error - Whatever the request threw or rejected with.
 * @returns Whether the revision has to be opened again before anything can be said about it.
 */
export function isChangedRevision(error: unknown): boolean {
  return error instanceof StudioRequestError && recordValue(error.detail).error === "workspace_review_state_changed";
}

/**
 * Whether the service refused to branch an edit because what it was made from is not there any more: the
 * name holds another project, or neither the project nor its revision is found.
 *
 * @param error - Whatever the request threw or rejected with.
 * @returns Whether there is nothing to branch from.
 */
export function hasNothingToBranchFrom(error: unknown): boolean {
  return isReplacedProject(error) || (error instanceof StudioRequestError && error.status === 404);
}

/**
 * Read the revision out of a load response, or `null` when it carries none.
 *
 * @param response - The load response.
 * @param name - The workspace it was loaded for.
 * @returns The pointer, or `null`.
 */
export function studioProjectRevisionFromLoadResponse(
  response: unknown,
  name: string,
): StudioProjectRevisionPointer | null {
  const { revision, project_id: projectId, state_sha256: stateSha256 } = recordValue(response);
  if (typeof revision !== "number" || !Number.isInteger(revision) || revision < 1) {
    return null;
  }
  return {
    name, revision, projectId: typeof projectId === "string" ? projectId : null,
    stateSha256: typeof stateSha256 === "string" ? stateSha256 : null,
  };
}

/**
 * Report a refused save without adopting the revision that refused it.
 *
 * Taking the server's current revision here would make the next save
 * overwrite the other editor's work with the state this one still holds —
 * the lost update the conflict exists to prevent. The editor keeps its own
 * revision and the message says the workspace was left alone.
 *
 * A busy workspace (503) is a different answer and deserves a different one
 * back: another writer held the workspace for the whole of the server's wait,
 * nothing was written, and the very same save can be sent again. Reporting it
 * as an ordinary failure would push a user into reloading and reapplying work
 * that was never in conflict with anything.
 *
 * A name that holds another project by now has nothing to branch from either.
 * The service's own sentence says what can be done, and the work stays here.
 *
 * @param error - Whatever the save threw or rejected with.
 * @param name - The workspace the save was for.
 * @param baseRevision - The revision the edit started from, or `null`.
 * @returns The patch, with the message the reader should see.
 */
export function studioProjectSaveFailureState(
  error: unknown,
  name = "",
  baseRevision: number | null = null,
): StudioProjectFailureStatePatch {
  if (error instanceof StudioRequestError && error.status === 409 && !isReplacedProject(error)) {
    // The refusal protected the other editor. It did not keep this one's work,
    // which still exists only here — so say that it can be kept, and carry what
    // keeping it needs.
    return {
      error: baseRevision === null
        ? `${error.message} Choose an unused project name to save this draft.`
        : `${error.message} Use Keep refused edit to save the submitted version. To save later edits, use Save project with a new name.`,
      refusedEdit: baseRevision === null ? null : { name, baseRevision },
    };
  }
  return studioProjectFailureState(error, "Project save failed");
}

/**
 * Take the stored workspaces into the store.
 *
 * @param serverProjects - The workspaces as the server listed them.
 * @returns The patch.
 */
export function studioProjectListLoadedState(
  serverProjects: ProjectSummary[],
): StudioProjectListLoadedStatePatch {
  return { serverProjects };
}

/**
 * Take the recoverable trash into the store.
 *
 * @param deletedProjects - The deleted workspaces.
 * @returns The patch.
 */
export function studioProjectDeletedListedState(
  deletedProjects: DeletedProjectSummary[],
): StudioProjectDeletedListedStatePatch {
  return { deletedProjects };
}

/**
 * Forget the names of the stored workspaces, kept and deleted, and unsent comments, when the person signs out.
 *
 * The service names them only to a person who is signed in. The work on screen stays.
 *
 * @returns The patch.
 */
export function studioProjectSignedOutState(): StudioProjectSignedOutStatePatch {
  return {
    deletedProjects: [], deletedProjectsError: null, projectOpenNotice: null, reviewDrafts: {}, serverProjects: [], serverProjectsError: null,
  };
}

/**
 * Record that a deleted workspace came back.
 *
 * @param projectState - The restored workspace's name and revision.
 * @returns The patch.
 */
export function studioProjectRestoreState(
  projectState: StudioProjectStateSnapshot,
): StudioProjectStateSnapshot & StudioGraphWorkspaceRestoreState {
  return { ...studioProjectSaveState(projectState), ...restoreStudioGraphWorkspace(projectState) };
}

/**
 * Report a failed workspace operation.
 *
 * @param error - Whatever was thrown or rejected.
 * @param fallbackMessage - What to show when the error carries no message.
 * @returns The patch.
 */
export function studioProjectFailureState(
  error: unknown,
  fallbackMessage: string,
): { error: string } {
  return {
    error: errorText(error, fallbackMessage),
  };
}

/**
 * Read a stored workspace into the store, tolerating an older shape.
 *
 * Missing experiment fields in older revisions use the historical defaults.
 * Malformed explicit frequency, seed or trial fields refuse the load before
 * the caller applies any of it; replacing them would change the experiment.
 *
 * @param response - The stored document.
 * @param fallbackTrainingConfig - The training settings to fall back to, field
 *   by field, for anything the document does not carry.
 * @returns The patch.
 * @throws {Error} When an explicit simulation frequency, seed, trial or compiler choice is invalid.
 */
export function studioProjectStateFromLoadResponse(
  response: unknown,
  fallbackTrainingConfig: StudioProjectTrainingConfig,
): StudioProjectStateSnapshot {
  const state = recordValue(recordValue(response).state);
  return {
    sourceMode: sourceModeValue(state.sourceMode),
    equations: storedEquations(stringArrayValue(state.equations)),
    threshold: stringValue(state.threshold, ""),
    reset: stringValue(state.reset, ""),
    detection: storedEventDetection(state.detection),
    odeParams: numberRecordValue(state.odeParams),
    odeInit: numberRecordValue(state.odeInit),
    equationIrConfig: readEquationIrConfiguration(state.equationIrConfig),
    selectedModelName: stringValue(state.selectedModelName, ""),
    modelParams: readModelParameters(state.modelParams),
    ...readModelCompilerChoices(state),
    dt: positiveNumberValue(state.dt, 0.1),
    duration: positiveNumberValue(state.duration, 100),
    current: finiteNumberValue(state.current, 10),
    protocol: stringValue(state.protocol, "constant"),
    frequencyHz: simulationFrequencyValue(state.frequencyHz),
    seed: readSimulationSeed(state.seed),
    trial: simulationTrialValue(state.trial),
    ...restoreStudioGraphWorkspace(state),
    synthTarget: stringValue(state.synthTarget, "ice40"),
    trainingConfig: trainingConfigValue(state.trainingConfig, fallbackTrainingConfig),
    candidates: candidateDraftsValue(state.candidates),
  };
}

/**
 * Read stored candidate drafts, keeping only entries that carry text.
 *
 * @param value - The stored `candidates` block.
 * @returns The drafts, or none for a workspace saved before candidates.
 */
function candidateDraftsValue(value: unknown): StudioCandidateDraft[] {
  if (!Array.isArray(value)) return [];
  return value.flatMap((entry: unknown) => {
    const text = recordValue(entry).text;
    return typeof text === "string" ? [{ text }] : [];
  });
}

/**
 * Read the saved sine frequency, defaulting only for a legacy missing field.
 *
 * @param value - Stored frequency in hertz.
 * @returns The original positive frequency, or the historical 10 Hz default.
 * @throws {Error} When an explicit frequency is not finite and positive.
 */
function simulationFrequencyValue(value: unknown): number {
  if (value === undefined) return 10;
  if (typeof value !== "number" || !Number.isFinite(value) || value <= 0) {
    throw new Error("Saved simulation frequency must be finite and positive");
  }
  return value;
}



/**
 * Read a trial mode, retaining fresh trials and refusing unknown modes.
 *
 * @param value - Stored trial mode.
 * @returns The saved mode, or replay for a revision predating the field.
 * @throws {Error} When an explicit mode is neither replay nor fresh.
 */
function simulationTrialValue(value: unknown): StudioSimulationTrial {
  if (value === undefined) return "replay";
  if (value !== "replay" && value !== "fresh") {
    throw new Error("Saved simulation trial must be replay or fresh");
  }
  return value;
}

/**
 * Read a stored object, or an empty one.
 *
 * @param value - The stored value.
 * @returns The object.
 */
function recordValue(value: unknown): Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value)
    ? value as Record<string, unknown>
    : {};
}

/**
 * Read the stored source mode, defaulting to a catalogue model.
 *
 * @param value - The stored value.
 * @returns The mode.
 */
function sourceModeValue(value: unknown): StudioSimulationSourceMode {
  return value === "ode" ? "ode" : "model";
}

/**
 * Read a stored string, falling back when it is not one.
 *
 * @param value - The stored value.
 * @param fallback - What to use instead.
 * @returns The string.
 */
function stringValue(value: unknown, fallback: string): string {
  return typeof value === "string" ? value : fallback;
}

/**
 * Read a stored number, falling back for anything not finite.
 *
 * @param value - The stored value.
 * @param fallback - What to use instead.
 * @returns The number.
 */
function finiteNumberValue(value: unknown, fallback: number): number {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

/**
 * Read a stored number that has to be above zero.
 *
 * A stored zero would divide or step by nothing; the fallback is used instead.
 *
 * @param value - The stored value.
 * @param fallback - What to use instead.
 * @returns The number.
 */
function positiveNumberValue(value: unknown, fallback: number): number {
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : fallback;
}

/**
 * Read a stored boolean, falling back when it is not one.
 *
 * @param value - The stored value.
 * @param fallback - What to use instead.
 * @returns The boolean.
 */
function booleanValue(value: unknown, fallback: boolean): boolean {
  return typeof value === "boolean" ? value : fallback;
}

/**
 * Read a stored list of strings, dropping anything that is not one.
 *
 * @param value - The stored value.
 * @returns The strings.
 */
function stringArrayValue(value: unknown): string[] {
  return Array.isArray(value) && value.every((item) => typeof item === "string") ? value : [];
}

/**
 * Read a stored record of numbers, dropping entries that are not.
 *
 * @param value - The stored value.
 * @returns The record.
 */
function numberRecordValue(value: unknown): Record<string, number> {
  const record = recordValue(value);
  return Object.fromEntries(
    Object.entries(record).filter((entry): entry is [string, number] =>
      typeof entry[1] === "number" && Number.isFinite(entry[1])),
  );
}

/**
 * Read a stored list of numbers, falling back when it is not one.
 *
 * @param value - The stored value.
 * @param fallback - What to use instead.
 * @returns The numbers.
 */
function numberArrayValue(value: unknown, fallback: number[]): number[] {
  if (!Array.isArray(value)) return fallback;
  const numbers: number[] = [];
  for (const item of value as unknown[]) {
    // A single non-finite entry disqualifies the list: a trace with one `NaN`
    // in it is not a trace that can be plotted or sent.
    if (typeof item !== "number" || !Number.isFinite(item)) return fallback;
    numbers.push(item);
  }
  return numbers;
}

/**
 * Read the stored training settings, field by field.
 *
 * @param value - The stored value.
 * @param fallback - The settings to fall back to, field by field.
 * @returns The settings.
 */
function trainingConfigValue(
  value: unknown,
  fallback: StudioProjectTrainingConfig,
): StudioProjectTrainingConfig {
  if (value === undefined || value === null) return { ...fallback, hidden: [...fallback.hidden] };
  const config = recordValue(value);
  const dataset = stringValue(config.dataset, fallback.dataset);
  const timesteps = finiteNumberValue(config.timesteps, fallback.timesteps);
  const eventData = readEventTrainingData(config.event_data, dataset, timesteps);
  const preregistration = readTrainingPreregistration(config.preregistration);
  const modelKind = readTrainingModelKind(config.model_kind);
  const targetProfile = readTrainingTargetProfile(config.target_profile);
  return {
    ...(modelKind !== undefined ? { model_kind: modelKind } : {}),
    ...(targetProfile !== undefined ? { target_profile: targetProfile } : {}),
    dataset,
    epochs: finiteNumberValue(config.epochs, fallback.epochs),
    batch_size: finiteNumberValue(config.batch_size, fallback.batch_size),
    lr: finiteNumberValue(config.lr, fallback.lr),
    hidden: numberArrayValue(config.hidden, fallback.hidden),
    timesteps,
    surrogate: stringValue(config.surrogate, fallback.surrogate),
    learn_beta: booleanValue(config.learn_beta, fallback.learn_beta),
    learn_threshold: booleanValue(config.learn_threshold, fallback.learn_threshold),
    ...(config.seed !== undefined ? { seed: replaySeed(config.seed) } : {}),
    ...(config.max_grad_norm !== undefined ? { max_grad_norm: gradientLimit(config.max_grad_norm) } : {}),
    ...(eventData !== undefined ? { event_data: eventData } : {}),
    ...(preregistration !== undefined ? { preregistration } : {}),
  };
}

/**
 * Refuse a saved replay seed that the server cannot honour.
 *
 * @param value - Stored seed.
 * @returns The original unsigned 32-bit seed.
 * @throws {Error} If the seed is invalid.
 */
function replaySeed(value: unknown): number {
  if (typeof value !== "number" || !Number.isInteger(value) || value < 0 || value >= 2 ** 32) {
    throw new Error("Saved training seed is invalid");
  }
  return value;
}

/**
 * Preserve an explicit zero gradient limit without replacing invalid values.
 *
 * @param value - Stored gradient limit.
 * @returns The finite nonnegative limit.
 * @throws {Error} If the limit is invalid.
 */
function gradientLimit(value: unknown): number {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0) {
    throw new Error("Saved training gradient limit is invalid");
  }
  return value;
}
