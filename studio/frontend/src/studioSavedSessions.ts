// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio saved-session snapshots
import { readModelParameters, type ModelParameters } from "./modelInputs";
import { readModelCompilerChoices, snapshotModelCompilerChoices, type SavedModelCompilerChoices } from "./modelCompilerPersistence";
import { readSimulationSeed, type SimulationSeedInput } from "./simulationSeed";
import { readEquationIrConfiguration, type EquationIrConfiguration } from "./equationIrConfig";
import { saveStudioGraphWorkspace, restoreStudioGraphWorkspace, type StudioGraphWorkspaceInput, type StudioGraphWorkspaceRestoreState } from "./studioGraphWorkspace";
import { type EventDetection, storedEquations, storedEventDetection } from "./studioEquationText";

/**
 * Taking a snapshot of an experiment, and reading one back.
 *
 * A browser session is independent of a server project: saving a session
 * does not create a server copy. Where the snapshots are kept is the matter of
 * `studioSessionEntries.ts`.
 *
 * Reading is asymmetric with writing on purpose. A session is written as a
 * typed snapshot; it is read back as a document that may predate any field it
 * is missing, so every value goes through an accessor with a stated fallback.
 */

/** Whether a workspace was driven by a catalogue model or by an ODE. */
export type StudioSavedSessionSourceMode = "model" | "ode";

/** Everything a workspace remembers, as the panel holds it. */
export interface StudioSavedSessionInput extends StudioGraphWorkspaceInput, SavedModelCompilerChoices {
  sourceMode: StudioSavedSessionSourceMode;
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
  frequencyHz: number;
  seed: SimulationSeedInput | null;
  trial: StudioSavedSessionTrial;
}

/**
 * Whether a restored run repeats the original seed or draws a fresh one.
 * `replay` is the default everywhere, because a workspace reopened is expected
 * to reproduce what it showed.
 */
export type StudioSavedSessionTrial = "replay" | "fresh";

/**
 * What a restore produces. Identical to the input by construction: a workspace
 * must restore to the shape it was saved from, and stating that as the same
 * type is what keeps the two from drifting.
 */
export type StudioSavedSessionRestoreState = StudioSavedSessionInput & Partial<StudioGraphWorkspaceRestoreState>;

/**
 * Whether a value is a plain object.
 *
 * @param value - The value.
 * @returns Whether it is one.
 */
function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/**
 * Read a string field, falling back when it is anything else.
 *
 * @param value - The stored value.
 * @param fallback - What to use instead.
 * @returns The string.
 */
function stringValue(value: unknown, fallback: string): string {
  return typeof value === "string" ? value : fallback;
}

/**
 * Read the source mode.
 *
 * @param value - The stored value.
 * @returns `ode` only when it says so; a workspace whose mode was lost opens
 *   as a model, which is the mode most of them are.
 */
function sourceModeValue(value: unknown): StudioSavedSessionSourceMode {
  return value === "ode" ? "ode" : "model";
}

/**
 * Read a list of strings, keeping only the entries that are strings.
 *
 * @param value - The stored value.
 * @returns The strings, or an empty list.
 */
function stringArrayValue(value: unknown): string[] {
  return Array.isArray(value)
    ? value.filter((item): item is string => typeof item === "string")
    : [];
}

/**
 * Read a number that must not be zero, such as a step or a duration.
 *
 * @param value - The stored value.
 * @param fallback - What to use instead.
 * @returns The number. Zero falls back, because a zero step or duration makes
 *   a run that cannot start.
 */
function nonZeroFiniteNumberValue(value: unknown, fallback: number): number {
  return typeof value === "number" && Number.isFinite(value) && value !== 0
    ? value
    : fallback;
}

/**
 * Read a number that may be zero, such as an injected current.
 *
 * @param value - The stored value.
 * @param fallback - What to use instead.
 * @returns The number.
 */
function finiteNumberValue(value: unknown, fallback: number): number {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

/**
 * Read a number that must be above zero, such as a frequency.
 *
 * @param value - The stored value.
 * @param fallback - What to use instead.
 * @returns The number.
 */
function positiveFiniteNumberValue(value: unknown, fallback: number): number {
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : fallback;
}



/**
 * Read whether the restore should replay or draw fresh.
 *
 * @param value - The stored value.
 * @returns `fresh` only when it says so.
 */
function trialValue(value: unknown): StudioSavedSessionTrial {
  return value === "fresh" ? "fresh" : "replay";
}

/**
 * Read a map of parameters, dropping every entry that is not a number.
 *
 * @param value - The stored value.
 * @returns The parameters that survived.
 */
function numberRecordValue(value: unknown): Record<string, number> {
  if (!isRecord(value)) {
    return {};
  }
  return Object.fromEntries(
    Object.entries(value).filter((entry): entry is [string, number] =>
      typeof entry[1] === "number" && Number.isFinite(entry[1])),
  );
}

/**
 * Take the snapshot that gets written.
 *
 * @param input - The workspace as the panel holds it.
 * @returns The document to store.
 */
export function studioSavedSessionState(input: StudioSavedSessionInput): Record<string, unknown> {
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
  };
}

/**
 * Read a stored document back into a workspace.
 *
 * Every field goes through an accessor with a stated fallback, because the
 * document may have been written by an older build that did not have it.
 *
 * @param state - The stored document.
 * @returns The workspace, complete whatever the document was missing.
 * @throws {Error} When an explicit seed or compiler choice is unreadable.
 */
export function studioSavedSessionRestoreState(
  state: Record<string, unknown>,
): StudioSavedSessionRestoreState {
  return {
    ...(state.graphPopulations === undefined && state.graphProjections === undefined
      ? {} : restoreStudioGraphWorkspace(state)),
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
    dt: nonZeroFiniteNumberValue(state.dt, 0.1),
    duration: nonZeroFiniteNumberValue(state.duration, 100),
    current: finiteNumberValue(state.current, 10),
    protocol: stringValue(state.protocol, "constant"),
    frequencyHz: positiveFiniteNumberValue(state.frequencyHz, 10),
    seed: readSimulationSeed(state.seed),
    trial: trialValue(state.trial),
  };
}
