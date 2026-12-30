// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio model selection store state helpers

/**
 * The state patches that follow from choosing what to run.
 *
 * Selecting a model or a preset replaces most of the experiment, so these are
 * the largest patches in the store. A preset is read defensively — it is a
 * stored document that may predate any field it is missing — which is why
 * `presetSelection` reads each value through a typed accessor with a fallback
 * rather than trusting the shape.
 */
import type { ModelDetail, ModelSummary, NeuronTemplate, PresetSummary } from "./api/client";
import { defaultEquationIrConfiguration } from "./equationIrConfig";
import { DEFAULT_MODEL_FUNCTION_LOWERING } from "./modelCompileConfig";
import { storedEventDetection } from "./studioEquationText";
import {
  freshEquationWork, settledEquationsState, type StudioEquationWork, type StudioSettledEquations,
} from "./studioEquationWork";
import { DEFAULT_PRECISION_Q_FORMAT, type StudioSimulationConfigInput } from "./studioSimulationConfig";

/** The tabs a selection may move the Studio to. */
export type StudioSelectionViewTab =
  "trace" | "phase" | "isi" | "fi-curve" | "bifurcation" | "sensitivity" |
  "precision" | "heatmap" | "verilog" | "code" | "compare" | "freq" |
  "sta" | "characterize" | "multi" | "network" | "ir" | "synth" |
  "train" | "canvas" | "admin";

/** What a preset asks the Studio to do once it is loaded. */
export type StudioPresetPostLoadAction =
  | { kind: "fi-curve" }
  | { kind: "precision" }
  | { activeTab: StudioSelectionViewTab; kind: "simulate" };

/** The editable templates arrived. */
export interface TemplatesLoadedStatePatch {
  templates: NeuronTemplate[];
}

/** The catalogue arrived. */
export interface ModelsLoadedStatePatch {
  models: ModelSummary[];
}

/** The saved presets arrived. */
export interface PresetsLoadedStatePatch {
  presets: PresetSummary[];
}

/** Another experiment takes the page: nothing that was computed for the former one is shown any more. */
export interface FormerResultsClearedStatePatch {
  analysisExperimentKey: null;
  bifResult: null;
  charResult: null;
  compareResult: null;
  fiResult: null;
  freqResult: null;
  heatmapExperimentKey: null;
  heatmapResult: null;
  nullclineExperimentKey: null;
  nullclineResult: null;
  precResult: null;
  result: null;
  resultExperimentKey: null;
  sensResult: null;
  staResult: null;
  withdrawnRuns: [];
}

/** No catalogue model stands behind the experiment, as on a page that has just been opened. */
export interface NoModelStatePatch {
  modelCompilerNotice: null;
  modelDetail: null;
  modelFunctionLowering: string;
  modelIntegrator: string;
  modelParams: Record<string, never>;
  selectedModelName: string;
}

/** What neither a template nor an example states of its run. */
export interface UnstatedRunSettings {
  frequencyHz: number;
  trial: "replay";
}

/**
 * An experiment of equations from the library. It sets both sources and every setting of a run, so that it is stored
 * and runs alike whatever was on the page before.
 */
interface LibraryEquationsStatePatch extends FormerResultsClearedStatePatch, NoModelStatePatch, UnstatedRunSettings,
  StudioEquationWork, StudioSettledEquations {
  current: number;
  dt: number;
  duration: number;
  modelQFormat: string;
  protocol: string;
  seed: null;
  sourceMode: "ode";
}

/** A template was chosen: its equations, parameters and run settings replace the experiment. */
export interface TemplateSelectedStatePatch extends LibraryEquationsStatePatch {
  error: null;
}

/** A model was chosen and its contract is being fetched. */
export interface ModelSelectionStartedStatePatch extends FormerResultsClearedStatePatch {
  error: null;
  modelDetail: null;
  modelParams: Record<string, number>;
  selectedModelName: string;
  sourceMode: "model";
}

/** A model's contract arrived: its defaults become the experiment. */
export interface ModelDetailLoadedStatePatch {
  current?: number;
  dt: number;
  modelDetail: ModelDetail;
  seed: null;
  modelParams: Record<string, number>;
  modelFunctionLowering: string;
  modelIntegrator: string;
  modelQFormat: string;
  sourceMode: "model";
}

/** The run settings of a model preset, as against the model it names, and the equations of a fresh page behind it. */
export interface ModelPresetRuntimeStatePatch extends UnstatedRunSettings, StudioEquationWork, StudioSettledEquations {
  current: number;
  duration: number;
  protocol: string;
}

/** The experiment of equations a preset carries. */
export type OdePresetSelectedStatePatch = LibraryEquationsStatePatch;

/** Everything a preset asks for: which model, which run settings, and what to do next. */
export interface StudioPresetSelection {
  action: StudioPresetPostLoadAction;
  modelName: string | null;
  /**
   * The run settings, or null for a selection that brings none. presetSelection always fills
   * them, with the Studio's default current, duration and protocol for whatever a preset omits.
   */
  modelRuntimeState: ModelPresetRuntimeStatePatch | null;
  /** The model parameters that the preset sets; every other one keeps the model's own value. */
  modelParams: Record<string, number>;
  odeState: OdePresetSelectedStatePatch | null;
}

/** One thing the Studio does, in order, to load a preset. */
export type StudioPresetLoadStep =
  | { kind: "open-model"; modelName: string; runtime: ModelPresetRuntimeStatePatch | null; params: Record<string, number> }
  | { kind: "set-equations"; state: OdePresetSelectedStatePatch }
  | { kind: "open-view"; activeTab: StudioSelectionViewTab }
  | { kind: "simulate" }
  | { kind: "run-fi-curve" }
  | { kind: "run-precision" };

/**
 * Take what was computed for the former experiment off the page.
 *
 * Runs of a network, of several models and an imported trace are not results of the experiment and stay.
 *
 * @returns The patch.
 */
export function formerResultsClearedState(): FormerResultsClearedStatePatch {
  return {
    analysisExperimentKey: null, bifResult: null, charResult: null, compareResult: null, fiResult: null, freqResult: null,
    heatmapExperimentKey: null, heatmapResult: null, nullclineExperimentKey: null, nullclineResult: null, precResult: null,
    result: null, resultExperimentKey: null, sensResult: null, staResult: null, withdrawnRuns: [],
  };
}

/**
 * Take the templates into the store.
 *
 * @param templates - The templates.
 * @returns The patch.
 */
export function templatesLoadedState(templates: NeuronTemplate[]): TemplatesLoadedStatePatch {
  return { templates };
}

/**
 * Take the catalogue into the store.
 *
 * @param models - The catalogue.
 * @returns The patch.
 */
export function modelsLoadedState(models: ModelSummary[]): ModelsLoadedStatePatch {
  return { models };
}

/**
 * Take the presets into the store.
 *
 * @param presets - The presets.
 * @returns The patch.
 */
export function presetsLoadedState(presets: PresetSummary[]): PresetsLoadedStatePatch {
  return { presets };
}

/** The state of the page while no catalogue model is chosen. */
export const NO_MODEL: Readonly<NoModelStatePatch> = {
  modelCompilerNotice: null, modelDetail: null, modelFunctionLowering: "", modelIntegrator: "", modelParams: {}, selectedModelName: "",
};

/** The run settings that the library leaves open, as a page that has just been opened has them. */
export const UNSTATED_RUN_SETTINGS: Readonly<UnstatedRunSettings> = { frequencyHz: 10, trial: "replay" };

/** What an entry of the library states of its equations and their run. */
type LibraryEquations = Omit<StudioEquationWork, "equationIrConfig">
  & Pick<LibraryEquationsStatePatch, "current" | "dt" | "duration" | "protocol">;

/**
 * Replace the experiment with equations from the library.
 *
 * @param stated - What the entry states.
 * @returns The patch.
 */
function libraryEquationsState(stated: LibraryEquations): LibraryEquationsStatePatch {
  const { current, dt, duration, protocol, ...equations } = stated;
  const { model, ...compiler } = defaultEquationIrConfiguration();
  return {
    ...formerResultsClearedState(), ...NO_MODEL, ...UNSTATED_RUN_SETTINGS,
    // Units and compiler settings belong to the variables they were given for.
    // The typed compiler begins with the entry's own way of counting spikes, so that its module counts as the run does.
    ...settledEquationsState({
      ...freshEquationWork(), ...equations,
      equationIrConfig: { ...compiler, model: { ...model, detection: equations.detection } },
    }),
    current, dt, duration, protocol, modelQFormat: DEFAULT_PRECISION_Q_FORMAT,
    // A seed is refused for equations that draw no noise, so one of the work before must not stay.
    seed: null, sourceMode: "ode",
  };
}

/**
 * Replace the experiment with a template's own definition, under a constant current.
 *
 * @param template - The chosen template.
 * @returns The patch.
 */
export function templateSelectedState(template: NeuronTemplate): TemplateSelectedStatePatch {
  const { current, dt, duration, threshold, reset, detection } = template;
  return {
    ...libraryEquationsState({
      current, dt, duration, threshold, reset, detection, protocol: "constant",
      equations: [...template.equations], odeInit: { ...template.init }, odeParams: { ...template.params },
    }),
    error: null,
  };
}

/** What of the page tells whether it holds the experiment that a template sets. */
export type TemplateWork = StudioEquationWork & Pick<StudioSimulationConfigInput,
  "sourceMode" | "dt" | "duration" | "current" | "protocol" | "seed" | "trial">;

/**
 * Write an experiment of equations down for a comparison.
 *
 * @param work - The experiment.
 * @returns One text for all experiments that run alike, in whatever order their parameters are held.
 */
function templateWorkText(work: TemplateWork): string {
  const values = [work.odeParams, work.odeInit].map((held) => Object.entries(held).sort(([a], [b]) => (a < b ? -1 : 1)));
  return JSON.stringify([work.sourceMode, work.equations, work.threshold, work.reset, work.detection, work.dt, work.duration,
    work.current, work.protocol, String(work.seed), work.trial, work.equationIrConfig, ...values]);
}

/**
 * Name the template whose experiment is on the page as the template sets it.
 *
 * @param templates - The templates on offer.
 * @param work - The experiment on the page.
 * @returns The template's name, or an empty text once anything of it was changed.
 */
export function templateOnPage(templates: readonly NeuronTemplate[], work: TemplateWork): string {
  const present = templateWorkText(work);
  return templates.find((template) => templateWorkText(templateSelectedState(template)) === present)?.name ?? "";
}

/**
 * Answer a choice in the list of templates.
 *
 * The first line of the list only names it and cannot be chosen. This check stands behind it, so that a choice of that
 * line which still arrives asks for no template.
 *
 * @param name - The name behind the chosen line, empty for the first one.
 * @param select - Opens the template of a name.
 */
export function chooseListedTemplate(name: string, select: (name: string) => void): void {
  if (name !== "") select(name);
}

/**
 * Record that a model was chosen, before its contract has arrived.
 *
 * @param selectedModelName - The model's name.
 * @returns The patch.
 */
export function modelSelectionStartedState(
  selectedModelName: string,
): ModelSelectionStartedStatePatch {
  return {
    ...formerResultsClearedState(),
    error: null, modelDetail: null, modelParams: {}, selectedModelName, sourceMode: "model",
  };
}

/**
 * Replace the experiment with a model's own defaults.
 *
 * @param detail - The model's contract.
 * @param preserveCurrent - Whether the operator edited the current during selection.
 * @returns The patch.
 */
export function modelDetailLoadedState(
  detail: ModelDetail,
  preserveCurrent = false,
): ModelDetailLoadedStatePatch {
  const compileConfiguration = detail.compile_configuration;
  return {
    ...(detail.default_current != null && !preserveCurrent ? { current: detail.default_current } : {}),
    dt: detail.dt,
    modelDetail: detail,
    seed: null,
    modelParams: modelDefaultParameters(detail),
    modelFunctionLowering: compileConfiguration ? DEFAULT_MODEL_FUNCTION_LOWERING : "",
    modelIntegrator: compileConfiguration?.default_integrator ?? detail.integration_method,
    // A model with a compile configuration but no representable format gets
    // no format, so a compile is refused with the reasons instead of guessed.
    modelQFormat: compileConfiguration ? (compileConfiguration.default_q_format ?? "") : "Q8.8",
    sourceMode: "model",
  };
}

/**
 * Find the numeric kind of an editable model constructor field.
 *
 * The timestep and seed have their own controls. Missing admission metadata
 * leaves catalogue fields read-only rather than guessing from state names.
 *
 * @param detail - The served model contract.
 * @param name - The declared parameter or state name.
 * @returns The numeric kind, or null for a read-only or separately bound field.
 */
export function modelParameterKind(detail: ModelDetail, name: string): "float" | "int" | null {
  if (name === "dt" || name === "seed" || name === detail.timestep_parameter) return null;
  return detail.parameter_kinds?.[name] ?? null;
}

/**
 * Collect only admitted constructor defaults, including writable initial state.
 *
 * @param detail - The model's contract.
 * @returns Name to default value, excluding the separately bound seed and timestep.
 */
export function modelDefaultParameters(detail: ModelDetail): Record<string, number> {
  const modelParams: Record<string, number> = {};
  for (const field of [...detail.params, ...detail.state_vars]) {
    if (modelParameterKind(detail, field.name) !== null) {
      modelParams[field.name] = field.default;
    }
  }
  return modelParams;
}

/**
 * Read a stored preset into everything it asks the Studio to do.
 *
 * The preset is a stored document that may predate any field it is missing, so
 * every value is read through a typed accessor with a fallback rather than
 * being trusted.
 *
 * @param preset - The stored preset.
 * @returns What it selects and what to do next.
 */
export function presetSelection(preset: Record<string, unknown>): StudioPresetSelection {
  return {
    action: presetPostLoadAction(preset.suggested_view),
    modelName: modelPresetName(preset),
    modelRuntimeState: modelPresetRuntimeState(preset),
    modelParams: preset.mode === "model" ? numberRecordValue(preset.params) : {},
    odeState: odePresetState(preset),
  };
}

/**
 * The steps that load a preset, in the order the Studio takes them.
 *
 * A model preset opens its model with the preset's run settings and parameters
 * in place, and with the model's own where it brings none; an equation preset sets its
 * equations; a preset with neither changes no experiment. Every preset is then
 * simulated once, in the view it names, so that the trace on the page is its
 * own. The f-I curve or the precision comparison that it suggests follows.
 *
 * @param selection - What the preset selects (presetSelection).
 * @returns The steps.
 */
export function presetLoadSteps(selection: StudioPresetSelection): StudioPresetLoadStep[] {
  const steps: StudioPresetLoadStep[] = [];
  if (selection.modelName !== null) {
    steps.push({
      kind: "open-model", modelName: selection.modelName, runtime: selection.modelRuntimeState, params: selection.modelParams,
    });
  } else if (selection.odeState !== null) {
    steps.push({ kind: "set-equations", state: selection.odeState });
  }
  if (selection.action.kind === "simulate") steps.push({ kind: "open-view", activeTab: selection.action.activeTab });
  steps.push({ kind: "simulate" });
  if (selection.action.kind === "fi-curve") steps.push({ kind: "run-fi-curve" });
  if (selection.action.kind === "precision") steps.push({ kind: "run-precision" });
  return steps;
}

/**
 * The model a preset names, when it names one at all.
 *
 * @param preset - The stored preset.
 * @returns The model's name, or `null` for a preset that is not model-based.
 */
function modelPresetName(preset: Record<string, unknown>): string | null {
  return preset.mode === "model" && typeof preset.model_name === "string"
    ? preset.model_name
    : null;
}

/**
 * The run settings a preset carries, with the Studio's defaults for what it omits.
 *
 * The equations of the work before go as well: they are no part of the preset, and a copy of it would pass them on.
 *
 * @param preset - The stored preset.
 * @returns The settings.
 */
function modelPresetRuntimeState(preset: Record<string, unknown>): ModelPresetRuntimeStatePatch {
  return {
    ...UNSTATED_RUN_SETTINGS, ...settledEquationsState(freshEquationWork()),
    current: finiteNumberValue(preset.current, 10),
    duration: finiteNumberValue(preset.duration, 200),
    protocol: stringValue(preset.protocol, "constant"),
  };
}

/**
 * The typed-equation experiment a preset carries, if it carries one.
 *
 * @param preset - The stored preset.
 * @returns The experiment, or `null` when the preset has no equations.
 */
function odePresetState(preset: Record<string, unknown>): OdePresetSelectedStatePatch | null {
  const equations = stringArrayValue(preset.equations);
  if (equations.length === 0) return null;
  return libraryEquationsState({
    current: finiteNumberValue(preset.current, 10),
    dt: finiteNumberValue(preset.dt, 0.1),
    duration: finiteNumberValue(preset.duration, 200),
    equations,
    odeInit: numberRecordValue(preset.init),
    odeParams: numberRecordValue(preset.params),
    protocol: stringValue(preset.protocol, "constant"),
    reset: stringValue(preset.reset, ""),
    threshold: stringValue(preset.threshold, ""),
    detection: storedEventDetection(preset.detection),
  });
}

/**
 * What a preset asks the Studio to do once it is loaded.
 *
 * @param value - The preset's `suggested_view`, of any shape.
 * @returns The action, falling back to showing the trace.
 */
function presetPostLoadAction(value: unknown): StudioPresetPostLoadAction {
  if (value === "fi-curve") return { kind: "fi-curve" };
  if (value === "precision") return { kind: "precision" };
  return { activeTab: viewTabValue(value), kind: "simulate" };
}

/**
 * Read a stored tab name, ignoring one this build does not know.
 *
 * @param value - The stored value.
 * @returns The tab, or the trace tab.
 */
function viewTabValue(value: unknown): StudioSelectionViewTab {
  return typeof value === "string" && isSelectionViewTab(value) ? value : "trace";
}

/**
 * Whether a string is one of the tabs a preset may select.
 *
 * @param value - The string.
 * @returns Whether it is a tab.
 */
function isSelectionViewTab(value: string): value is StudioSelectionViewTab {
  return [
    "trace", "phase", "isi", "fi-curve", "bifurcation", "sensitivity",
    "precision", "heatmap", "verilog", "code", "compare", "freq", "sta",
    "characterize", "multi", "network", "ir", "synth", "train", "canvas",
    "admin",
  ].includes(value);
}

/**
 * Read a stored string, falling back when it is not one.
 *
 * @param value - The stored value.
 * @param fallback - What to use instead.
 * @returns The string.
 */
function stringValue(value: unknown, fallback: string): string {
  return typeof value === "string" && value.length > 0 ? value : fallback;
}

/**
 * Read a stored number, falling back for anything not finite.
 *
 * `NaN` and the infinities are rejected as well as non-numbers, because each
 * of them would travel silently into a request.
 *
 * @param value - The stored value.
 * @param fallback - What to use instead.
 * @returns The number.
 */
function finiteNumberValue(value: unknown, fallback: number): number {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

/**
 * Read a stored list of strings, dropping anything that is not one.
 *
 * @param value - The stored value.
 * @returns The strings, empty when there were none.
 */
function stringArrayValue(value: unknown): string[] {
  return Array.isArray(value) && value.every((item): item is string => typeof item === "string")
    ? [...value]
    : [];
}

/**
 * Read a stored record of numbers, dropping entries that are not.
 *
 * @param value - The stored value.
 * @returns The record, empty when there was none.
 */
function numberRecordValue(value: unknown): Record<string, number> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return {};
  const record: Record<string, number> = {};
  for (const [key, item] of Object.entries(value)) {
    if (typeof item === "number" && Number.isFinite(item)) record[key] = item;
  }
  return record;
}
