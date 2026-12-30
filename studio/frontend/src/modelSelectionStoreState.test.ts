// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio model selection store state helper tests
import { describe, expect, it } from "vitest";

import type { ModelDetail, ModelSummary, NeuronTemplate, PresetSummary } from "./api/client";
import { defaultEquationIrConfiguration } from "./equationIrConfig";
import { freshEquationWork, settledEquationsState, type StudioEquationWork } from "./studioEquationWork";
import {
  chooseListedTemplate,
  formerResultsClearedState,
  modelDefaultParameters,
  modelParameterKind,
  modelDetailLoadedState,
  modelSelectionStartedState,
  modelsLoadedState,
  presetLoadSteps,
  presetSelection,
  presetsLoadedState,
  templateOnPage,
  templateSelectedState,
  templatesLoadedState,
} from "./modelSelectionStoreState";

/** What no template and no example states of its run, as a fresh page has it. */
const UNSTATED = { frequencyHz: 10, trial: "replay" };

/**
 * What an entry of the library with equations leaves on the page beside its results and run settings.
 *
 * @param equations - Its equations.
 * @returns Those equations as saved work, no model behind them, and the settings that the entry does not state.
 */
function withEquations(equations: Omit<StudioEquationWork, "equationIrConfig">) {
  return {
    ...UNSTATED, ...settledEquationsState({ ...equations, equationIrConfig: defaultEquationIrConfiguration() }),
    modelCompilerNotice: null, modelDetail: null, modelFunctionLowering: "", modelIntegrator: "", modelParams: {}, selectedModelName: "",
    modelQFormat: "Q8.8", seed: null, sourceMode: "ode",
  };
}

/** What an example of a model leaves on the page beside the model and its own run settings. */
const withModel = { ...UNSTATED, ...settledEquationsState(freshEquationWork()) };

/**
 * An editable ODE template.
 *
 * @param overrides - Fields to set on top of the default.
 * @returns The fixture.
 */
function template(overrides: Partial<NeuronTemplate> = {}): NeuronTemplate {
  return {
    current: overrides.current ?? 10,
    description: overrides.description ?? "Leaky integrate-and-fire",
    dt: overrides.dt ?? 0.1,
    duration: overrides.duration ?? 100,
    equations: overrides.equations ?? ["dv/dt = -(v - E_L) / tau_m + I / C"],
    init: overrides.init ?? { v: -65 },
    name: overrides.name ?? "lif",
    params: overrides.params ?? { C: 1, E_L: -65, tau_m: 10 },
    reset: overrides.reset ?? "v = -65",
    detection: overrides.detection ?? "level",
    threshold: overrides.threshold ?? "v > -50",
  };
}

/**
 * A catalogue entry, enough to browse by.
 *
 * @param overrides - Fields to set on top of the default.
 * @returns The fixture.
 */
function modelSummary(overrides: Partial<ModelSummary> = {}): ModelSummary {
  return {
    name: "lif",
    module: "lif",
    category: "point",
    tier: 2,
    evidence_kind: "curated",
    science_tier: 2,
    science_label: "S2",
    silicon_tier: null,
    silicon_label: "none",
    verified_science_tier: 0,
    verified_science_label: "S0",
    verified_silicon_tier: null,
    verified_silicon_label: "none",
    verified_profile: null,
    is_perfect_verified: false,
    validation_metric: "none",
    integration_method: "euler",
    terminal_silicon_tier: "",
    terminal_reason: "No terminal silicon target declared.",
    category_slug: "point",
    category_source: "declared",
    metadata_state: "available", metadata_error: null,
    identity_kind: "source-literature", counts_in_source_catalogue: true,
    public_label: "", aliases: [],
    family: "point",
    maturity: "experimental",
    biophysical_detail: "point",
    n_params: 2,
    n_state_vars: 1,
    state_var_names: ["v"],
    dt: 0.1, source_dt: 0.1,
    description: "LIF",
    intended_use: [],
    hardware_fit: [],
    behavior_tags: [],
    provenance: null,
    ...overrides,
  };
}

/**
 * A model's full contract.
 *
 * @param overrides - Fields to set on top of the default.
 * @returns The fixture.
 */
function modelDetail(overrides: Partial<ModelDetail> = {}): ModelDetail {
  return {
    ...modelSummary(overrides),
    docstring: "Leaky integrate-and-fire neuron.",
    display_name: "",
    dt: 0.05,
    params: [
      { default: 10, name: "tau_m", unit: "", range: null, biological_range: null, meaning: "" },
      { default: -65, name: "E_L", unit: "", range: null, biological_range: null, meaning: "" },
    ],
    state_vars: [{ default: -65, name: "v", unit: "", meaning: "" }],
    parameter_kinds: { tau_m: "float", E_L: "float", v: "float" },
    dynamics: {},
    backends: [],
    reproducibility: { reference_config: "", golden_trace_sha256: "", reproducible: false },
    documentation_slug: "",
    compile_configuration: {
      schema_name: "lif",
      default_integrator: "euler",
      integrators: ["euler", "rk4"],
      cosim_integrators: ["euler"],
      default_q_format: "Q8.8",
      q_formats: ["Q8.8", "Q16.16"],
      numeric_contracts: {},
    },
    ...overrides,
  };
}

/**
 * A saved preset.
 *
 * @param overrides - Fields to set on top of the default.
 * @returns The fixture.
 */
function presetSummary(overrides: Partial<PresetSummary> = {}): PresetSummary {
  return {
    description: overrides.description ?? "Baseline LIF preset",
    id: overrides.id ?? "lif-baseline",
    suggested_view: overrides.suggested_view ?? "trace",
    title: overrides.title ?? "LIF baseline",
  };
}

describe("model selection store state helpers", () => {
  it("builds loaded list patches", () => {
    const templates = [template()];
    const models = [modelSummary()];
    const presets = [presetSummary()];

    expect(templatesLoadedState(templates)).toEqual({ templates });
    expect(modelsLoadedState(models)).toEqual({ models });
    expect(presetsLoadedState(presets)).toEqual({ presets });
  });

  it("builds ODE template selection patches with copied mutable records", () => {
    const selected = template();
    const state = templateSelectedState(selected);

    expect(state).toEqual({
      ...formerResultsClearedState(),
      ...withEquations({
        equations: ["dv/dt = -(v - E_L) / tau_m + I / C"], threshold: "v > -50", reset: "v = -65",
        detection: "level", odeParams: { C: 1, E_L: -65, tau_m: 10 }, odeInit: { v: -65 },
      }),
      current: 10,
      dt: 0.1,
      duration: 100,
      error: null,
      protocol: "constant",
    });
    expect(state.equations).not.toBe(selected.equations);
    expect(state.odeInit).not.toBe(selected.init);
    expect(state.odeParams).not.toBe(selected.params);
  });

  it("brings the way of counting spikes with a template, for the run and for the typed compiler", () => {
    const selected = template({ reset: "", detection: "crossing" }), state = templateSelectedState(selected);
    expect([state.detection, state.equationIrConfig.model.detection]).toEqual(["crossing", "crossing"]);
    const page = { ...state, seed: null, trial: "replay" as const };
    expect(templateOnPage([selected], page)).toBe("lif");
    expect(templateOnPage([selected], { ...page, detection: "level" })).toBe("");
  });

  it("reads the way of counting spikes of a preset, and refuses one that is not known", () => {
    const preset = { equations: ["dv/dt = -v + I"], threshold: "v > 1" };
    expect(presetSelection(preset).odeState?.detection).toBe("level");
    expect(presetSelection({ ...preset, detection: "crossing" }).odeState?.detection).toBe("crossing");
    expect(() => presetSelection({ ...preset, detection: "edge" })).toThrow("in a way that is not known here");
  });

  it("names the template on the page, in whatever order its parameters are held, and none once a value differs", () => {
    const templates = [template(), template({ name: "slow", params: { C: 1, E_L: -65, tau_m: 40 } })];
    const work = templateSelectedState(template({ params: { C: 1, E_L: -65, tau_m: 40 } }));
    expect(templateOnPage(templates, work)).toBe("slow");
    expect(templateOnPage(templates, { ...work, odeParams: { tau_m: 40, E_L: -65, C: 1 } })).toBe("slow");
    expect(templateOnPage(templates, { ...work, odeParams: { tau_m: 10, E_L: -65, C: 1 } })).toBe("lif");
    expect(templateOnPage(templates, { ...work, odeParams: { ...work.odeParams, tau_m: NaN } })).toBe("");
    expect(templateOnPage(templates, { ...work, sourceMode: "model" })).toBe("");
    // A seed beyond the safe integers is held as a bigint, which plain JSON refuses.
    expect(templateOnPage(templates, { ...work, seed: 2n ** 62n })).toBe("");
    expect(templateOnPage([], work)).toBe("");
  });

  it("asks for the template of a chosen line, and for none by the line that names the list", () => {
    const asked: string[] = [];
    for (const name of ["", "lif"]) chooseListedTemplate(name, (chosen) => { asked.push(chosen); });
    expect(asked).toEqual(["lif"]);
  });

  it("builds model selection and default parameter patches", () => {
    const detail = modelDetail();

    expect(modelSelectionStartedState("lif")).toEqual({
      ...formerResultsClearedState(),
      error: null,
      modelDetail: null,
      modelParams: {},
      selectedModelName: "lif",
      sourceMode: "model",
    });
    expect(modelDefaultParameters(detail)).toEqual({
      E_L: -65,
      tau_m: 10,
      v: -65,
    });
    expect(modelDetailLoadedState(detail)).toEqual({
      dt: 0.05,
      modelDetail: detail,
      seed: null,
      modelParams: { E_L: -65, tau_m: 10, v: -65 },
      modelFunctionLowering: "v2",
      modelIntegrator: "euler",
      modelQFormat: "Q8.8",
      sourceMode: "model",
    });
    const unfit = modelDetail();
    if (unfit.compile_configuration) {
      unfit.compile_configuration = {
        ...unfit.compile_configuration, default_q_format: null, q_formats: [],
      };
    }
    expect(modelDetailLoadedState(unfit).modelQFormat).toBe("");
    expect(modelDetailLoadedState({ ...detail, compile_configuration: null }).modelQFormat)
      .toBe("Q8.8");
  });

  it("adopts a declared launch current while preserving an edit made during selection", () => {
    const detail = { ...modelDetail(), default_current: 0 };
    expect(modelDetailLoadedState(detail, false)).toMatchObject({ current: 0 });
    expect(modelDetailLoadedState(detail, true)).not.toHaveProperty("current");
  });

  it("parses model presets into model runtime state and post-load action", () => {
    expect(presetSelection({
      current: 7,
      duration: 250,
      mode: "model",
      model_name: "adex",
      params: { b: 0.18, bad: "x" },
      protocol: "step",
      suggested_view: "phase",
    })).toEqual({
      action: { activeTab: "phase", kind: "simulate" },
      modelName: "adex",
      modelRuntimeState: { ...withModel, current: 7, duration: 250, protocol: "step" },
      modelParams: { b: 0.18 },
      odeState: null,
    });
  });

  it("parses ODE presets and rejects malformed numeric payload fields", () => {
    expect(presetSelection({
      current: 0,
      dt: 0.2,
      duration: Number.NaN,
      equations: ["dv/dt = -v / tau"],
      init: { bad: "x", v: -65 },
      mode: "ode",
      params: { bad: "x", tau: 10 },
      protocol: "",
      reset: "v = -65",
      suggested_view: "fi-curve",
      threshold: "v > -50",
    })).toEqual({
      action: { kind: "fi-curve" },
      modelName: null,
      modelRuntimeState: { ...withModel, current: 0, duration: 200, protocol: "constant" },
      modelParams: {},
      odeState: {
        ...formerResultsClearedState(),
        ...withEquations({
          equations: ["dv/dt = -v / tau"], threshold: "v > -50", reset: "v = -65", detection: "level",
          odeParams: { tau: 10 }, odeInit: { v: -65 },
        }),
        current: 0,
        dt: 0.2,
        duration: 200,
        protocol: "constant",
      },
    });
  });

  it("falls back to trace simulation for unknown suggested views", () => {
    expect(presetSelection({
      equations: ["dv/dt = -v / tau"],
      suggested_view: "unknown-panel",
    }).action).toEqual({ activeTab: "trace", kind: "simulate" });
    expect(presetSelection({ equations: [1, "bad"] }).odeState).toBeNull();
  });
});

describe("the steps that load a preset", () => {
  // In-memory presets (ruling R1(b)): the plan is a pure function of what the reader made of a preset.
  it("opens a model preset's model with its run settings, runs it, then the f-I curve it suggests", () => {
    expect(presetLoadSteps(presetSelection({
      mode: "model", model_name: "HodgkinHuxleyNeuron", current: 42, duration: 350, protocol: "ramp", suggested_view: "fi-curve",
    }))).toEqual([
      { kind: "open-model", modelName: "HodgkinHuxleyNeuron", runtime: { ...withModel, current: 42, duration: 350, protocol: "ramp" }, params: {} },
      { kind: "simulate" },
      { kind: "run-fi-curve" },
    ]);
  });

  it("opens the model and leaves its run settings alone when the selection brings none", () => {
    expect(presetLoadSteps({
      action: { kind: "simulate", activeTab: "trace" }, modelName: "HodgkinHuxleyNeuron", modelRuntimeState: null, modelParams: { gna: 90 }, odeState: null,
    })).toEqual([
      { kind: "open-model", modelName: "HodgkinHuxleyNeuron", runtime: null, params: { gna: 90 } },
      { kind: "open-view", activeTab: "trace" },
      { kind: "simulate" },
    ]);
  });

  it("sets an equation preset's equations, runs them, then the precision comparison it suggests", () => {
    const steps = presetLoadSteps(presetSelection({ equations: ["dv/dt = -v + I"], params: { tau: 12 }, suggested_view: "precision" }));
    expect(steps.map((step) => step.kind)).toEqual(["set-equations", "simulate", "run-precision"]);
    expect(steps[0]).toMatchObject({ state: {
      ...formerResultsClearedState(),
      ...withEquations({ equations: ["dv/dt = -v + I"], threshold: "", reset: "", detection: "level", odeParams: { tau: 12 }, odeInit: {} }),
    } });
  });

  it("opens the view an equation preset names and runs it", () => {
    expect(presetLoadSteps(presetSelection({ equations: ["dv/dt = -v"], suggested_view: "phase" })).slice(1))
      .toEqual([{ kind: "open-view", activeTab: "phase" }, { kind: "simulate" }]);
  });

  it("changes no experiment for a preset that names none, and only opens its view and runs", () => {
    // The service's catalogue sends no such preset; the plan still says what loading one would do.
    expect(presetLoadSteps(presetSelection({ suggested_view: "isi" }))).toEqual([{ kind: "open-view", activeTab: "isi" }, { kind: "simulate" }]);
  });
});

describe("constructor input admission", () => {
  it("keeps writable state and integer inputs, excluding derived state and separate controls", () => {
    const detail = modelDetail({
      params: [
        { default: 3, name: "count", unit: "", range: null, biological_range: null, meaning: "" },
        { default: 11, name: "seed", unit: "", range: null, biological_range: null, meaning: "" },
        { default: 0.1, name: "dt", unit: "", range: null, biological_range: null, meaning: "" },
      ],
      state_vars: [
        { default: -65, name: "v", unit: "", meaning: "" },
        { default: 11, name: "rng_state", unit: "", meaning: "" },
      ],
      parameter_kinds: { count: "int", seed: "int", dt: "float", v: "float" },
    });
    expect(modelDefaultParameters(detail)).toEqual({ count: 3, v: -65 });
    expect(modelParameterKind(detail, "count")).toBe("int");
    expect(modelParameterKind(detail, "v")).toBe("float");
    for (const field of ["dt", "seed", "rng_state"]) {
      expect(modelParameterKind(detail, field)).toBeNull();
    }
    expect(modelDetailLoadedState(detail).seed).toBeNull();
    expect(modelDefaultParameters({ ...detail, timestep_parameter: "count" })).toEqual({ v: -65 });
  });

  it.each([undefined, null, {}])("leaves fields read-only without admission metadata (%s)", (kinds) => {
    const detail = modelDetail({ parameter_kinds: kinds });
    expect(modelDefaultParameters(detail)).toEqual({});
    expect(modelParameterKind(detail, "v")).toBeNull();
  });
});
