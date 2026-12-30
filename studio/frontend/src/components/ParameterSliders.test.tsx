// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio parameter and RTL configuration rendering tests
// @vitest-environment happy-dom


import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";

import type { ModelDetail } from "../api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { restoreModelCompilerChoices, type SavedModelCompilerChoices } from "../modelCompilerPersistence";
import { modelDetailLoadedState } from "../modelSelectionStoreState";
import { useStudioStore } from "../stores/studio";
import { currentStudioStageFailure, studioStageExperimentKey } from "../stores/studioStageFailure";
import ParameterSliders, { boundsHolding, sliderBounds } from "./ParameterSliders";
import { hostTime } from "../hostTime";

describe("sliderBounds", () => {
  it("uses the curated range when it is a valid interval", () => {
    const [lo, hi, step] = sliderBounds(20, [1, 100]);
    expect(lo).toBe(1);
    expect(hi).toBe(100);
    expect(step).toBe("any");
  });

  it("falls back to the value heuristic when no range is given", () => {
    const [lo, hi] = sliderBounds(10, null);
    expect(lo).toBeLessThan(10);
    expect(hi).toBeGreaterThan(10);
  });

  it("falls back when the range is degenerate (lo >= hi)", () => {
    const heuristic = sliderBounds(5, null);
    expect(sliderBounds(5, [3, 3])).toEqual(heuristic);
    expect(sliderBounds(5, [9, 1])).toEqual(heuristic);
  });

  it("keeps narrow floating-point intervals continuous instead of quantising them", () => {
    const [, , step] = sliderBounds(0, [0, 0.000001]);
    expect(step).toBe("any");
  });
});

describe("integer constructor slider bounds", () => {
  it("offers integral endpoints and unit steps for declared ranges", () => {
    expect(sliderBounds(3, [0.2, 9.8], "int")).toEqual([1, 9, 1]);
  });
  it("keeps heuristic integer sliders integral, including zero and negative values", () => {
    expect(sliderBounds(0, null, "int")).toEqual([-2, 2, 1]);
    expect(sliderBounds(-3, null, "int")).toEqual([-9, 3, 1]);
    expect(sliderBounds(3, [9, 1], "int")).toEqual([-3, 9, 1]);
  });
});

describe("the bounds of a slider that is given a value", () => {
  it.each<[string, [number, number, number | "any"], number, [number, number, number | "any"]]>([
    ["stay as usual for a value on their steps", [-100, 100, 0.1], 12.5, [-100, 100, 0.1]],
    ["stay as usual at the bound itself", [10, 2000, 10], 2000, [10, 2000, 10]],
    ["reach as far again above a larger value", [-100, 100, 0.1], 500, [-100, 1000, 0.1]],
    ["reach as far again below a smaller negative value", [-100, 100, 0.1], -250, [-500, 100, 0.1]],
    ["begin at a smaller positive value, and stay above zero", [10, 2000, 10], 4, [4, 2000, 1]],
    ["end at a larger negative value, and stay below zero", [-9, -5, 1], -2, [-9, -2, 1]],
    ["become as fine as the value", [-100, 100, 0.1], 0.04, [-100, 100, 0.01]],
    ["become as fine as a whole number", [10, 2000, 10], 255, [10, 2000, 1]],
    ["become both wider and finer", [10, 2000, 10], 4000.25, [10, 8000.5, 0.01]],
    ["have no step for a value with many digits", [-100, 100, 0.1], 1 / 3, [-100, 100, "any"]],
    ["keep the finest step that is offered", [-100, 100, 0.1], 0.0000007, [-100, 100, 1e-7]],
    ["stay without a step if they had none", [1, 9, "any"], 12.345, [1, 24.69, "any"]],
  ])("%s", (_, usual, value, expected) => {
    expect(boundsHolding(usual, value)).toEqual(expected);
  });
});

const dom = window as unknown as Window;
const previous = dom.location.href;
const settings = dom.happyDOM.settings.fetch;
const initialHeaders = settings.requestHeaders;
const initial = useStudioStore.getState();
let server: CandidateTestServer;
let stopServer: CandidateTestServer["stop"] | undefined;
let container: HTMLDivElement;
let root: Root;

beforeAll(async () => {
  server = await startCandidateTestServer();
  stopServer = server.stop;
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{
    url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/u,
    headers: { "sec-fetch-site": "same-origin" },
  }];
});

beforeEach(() => {
  container = document.createElement("div");
  document.body.append(container);
  root = createRoot(container);
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
});

afterEach(async () => {
  await act(async () => { root.unmount(); });
  useStudioStore.setState(initial, true);
  container.remove();
  vi.unstubAllGlobals();
});

afterAll(async () => {
  settings.requestHeaders = initialHeaders;
  dom.happyDOM.setURL(previous);
  await stopServer?.();
});

/** Open the catalogue definition in the real workspace, optionally restoring compiler choices. */
async function openModel(name: string, saved?: SavedModelCompilerChoices) {
  const response = await fetch(`${server.origin}/api/models/${name}`);
  expect(response.status).toBe(200);
  const model = await response.json() as ModelDetail;
  await act(async () => {
    useStudioStore.setState({
      ...modelDetailLoadedState(model), selectedModelName: name,
      ...(saved && restoreModelCompilerChoices(saved, model, "model")),
    });
    root.render(<ParameterSliders />);
  });
}

/** Locate an input by its spoken label. */
function input(label: string) {
  const control = container.querySelector(`input[aria-label="${label}"]`);
  if (!(control instanceof HTMLInputElement)) throw new Error(`Missing input: ${label}`);
  return control;
}

/** Apply an actual browser edit without bypassing React's input change detection. */
async function edit(label: string, text: string) {
  const control = input(label);
  await act(async () => {
    Reflect.set(HTMLInputElement.prototype, "value", text, control);
    control.dispatchEvent(new Event("input", { bubbles: true }));
  });
}

/** Locate a selector by its spoken label. */
function dropdown(label: string) {
  const control = container.querySelector(`select[aria-label="${label}"]`);
  if (!(control instanceof HTMLSelectElement)) throw new Error(`Missing select: ${label}`);
  return control;
}

/** Select an option and let the workspace consume the change. */
async function choose(label: string, option: string) {
  const control = dropdown(label);
  await act(async () => {
    control.value = option;
    control.dispatchEvent(new Event("change", { bubbles: true }));
  });
}

/** Wait for the debounced simulation to complete before leaving this workspace. */
async function simulation() {
  await act(async () => {
    await vi.waitFor(() => {
      const { result, error } = useStudioStore.getState();
      expect(result, error ?? "Waiting for the simulated trace").not.toBeNull();
    }, { timeout: hostTime(120_000) });
  });
  const { result } = useStudioStore.getState();
  if (!result) throw new Error("Missing simulation");
  return result;
}

it("recovers unavailable saved compiler settings with supported choices", async () => {
  await openModel("AdExNeuron", { modelIntegrator: "heun", modelQFormat: "Q8.8", modelFunctionLowering: "future" });
  for (const [label, value] of [["Integrator", "heun"], ["Q-format", "Q8.8"], ["Functions", "future"]] as const) {
    const selected = dropdown(label).selectedOptions[0];
    expect(selected?.value).toBe(value);
    expect(selected?.disabled).toBe(true);
    expect(selected?.textContent).toContain("(unavailable)");
  }
  expect(container.querySelector('[data-testid="q-format-refusal"]')?.textContent).toContain("Q8.8 not offered");
  await choose("Integrator", "rk4");
  await choose("Q-format", "Q16.16");
  await act(async () => { await useStudioStore.getState().runCompile(); });
  expect(currentStudioStageFailure(useStudioStore.getState())).toMatchObject({
    stage: "compile", message: "Function lowering future is unavailable. Choose v2 or lut-v1.",
  });
  await choose("Functions", "lut-v1");
  expect(currentStudioStageFailure(useStudioStore.getState())).toBeNull();
  expect(useStudioStore.getState()).toMatchObject({
    modelIntegrator: "rk4", modelQFormat: "Q16.16", modelFunctionLowering: "lut-v1",
  });
  expect(container.textContent).not.toContain("(unavailable)");
});

it("names the new default on an older project and lets the reader recover the table circuit", async () => {
  await openModel("ResonateAndFireNeuron", { modelIntegrator: "map", modelQFormat: "Q16.16" });
  const functions = dropdown("Functions");
  expect(functions.value).toBe("v2");
  expect(container.querySelector('[role="status"]')?.textContent).toContain("Choose lut-v1");
  const experiment = studioStageExperimentKey(useStudioStore.getState());
  expect(experiment).not.toBeNull();
  await choose("Functions", "lut-v1");
  expect(functions.value).toBe("lut-v1");
  expect(container.querySelector('[role="status"]')).toBeNull();
  const updated = studioStageExperimentKey(useStudioStore.getState());
  expect(updated).not.toBeNull();
  // A circuit change does not change the floating-point simulation.
  expect(updated).toBe(experiment);
  await choose("Functions", "v2");
  expect(studioStageExperimentKey(useStudioStore.getState())).toBe(experiment);
});

it("clears the legacy defaults notice when the reader selects a Q-format", async () => {
  await openModel("FitzHughNagumoNeuron", {});
  expect(container.querySelector('[role="status"]')?.textContent).toContain("current catalogue defaults");
  const format = dropdown("Q-format").value === "Q8.8" ? "Q16.16" : "Q8.8";
  await choose("Q-format", format);
  expect(useStudioStore.getState().modelQFormat).toBe(format);
  expect(container.querySelector('[role="status"]')).toBeNull();
});

it("states the fixed Hodgkin-Huxley macro step without inventing state metadata", async () => {
  await openModel("HodgkinHuxleyNeuron");
  const row = container.querySelector('[data-testid="macro-step-row"]');
  expect(row?.textContent.replace(/\s+/g, " ")).toContain("0.01 ms, fixed: one step is 1 ms of 100 sub-steps");
  expect(row?.querySelector("input")).toBeNull();
  expect(input("v₀").closest(".slider-row")?.hasAttribute("title")).toBe(false);
  expect(input("v₀").getAttribute("aria-valuetext")).toBe("-65.00");
});

it("binds an edited integer state to the simulated initial condition", async () => {
  await openModel("IntegerQIFNeuron");
  expect(input("v₀ (integer)").step).toBe("1");
  await edit("v₀ (integer)", "129");
  expect(useStudioStore.getState().modelParams.v).toBe(129);
  const result = await simulation();
  expect(result.experiment?.parameters.v).toBe(129);
  expect(result.initial_state?.v).toBe(129);
});

it("marks unadmitted state read-only even without a declared unit", async () => {
  await openModel("AdaptiveThresholdMoENeuron");
  expect(container.querySelector('[data-testid="read-only-state-v"]')?.textContent).toContain("v (state): read-only");
  expect(container.querySelector('[data-testid="slider-v₀"]')).toBeNull();
  expect(useStudioStore.getState().modelParams).not.toHaveProperty("v");
});

it("keeps the catalogue browsable with unavailable constructor metadata", async () => {
  await openModel("GLMNeuron");
  expect(container.textContent).toContain("Constructor input metadata unavailable");
  expect(container.textContent).toMatch(/n_k: .*\(read-only\)/u);
  expect(container.querySelector('[data-testid="slider-n_k"]')).toBeNull();
  expect(container.textContent).toContain("No canonical schema-backed RTL path");
});

it("preserves seed drafts exactly and replays the chosen Poisson trial", async () => {
  await openModel("PoissonNeuron");
  expect(container.querySelector('[data-testid="read-only-state-rng_state"]')?.textContent).toContain("rng_state (integer)");
  for (const name of ["seed", "dt_ms", "rng_state₀"]) {
    expect(container.querySelector(`[data-testid="slider-${name}"]`)).toBeNull();
  }
  await choose("trial mode", "fresh");
  expect(useStudioStore.getState().trial).toBe("fresh");
  await choose("trial mode", "replay");
  for (const [value, expected] of [
    ["1.5", 1.5], ["-1", -1], ["0", 0], ["9007199254740993", 9007199254740993n],
    ["9223372036854775807", 9223372036854775807n], ["1e3", "1e3"], ["", null], ["123", 123],
  ] as const) {
    await edit("seed", value);
    expect(useStudioStore.getState().seed).toBe(expected);
    expect(input("seed").value).toBe(value);
  }
  await edit("rate_hz (Hz)", "85");
  const result = await simulation();
  expect(result.experiment?.randomness).toMatchObject({ seed: 123, trial: "replay" });
  expect(result.experiment?.parameters.rate_hz).toBe(85);
});

/** What the panel says about the seed that the run on view drew. */
const drawnSeed = () => container.querySelector('[data-testid="drawn-seed"]');

/** Wait for a run whose seed came from the named source, with the settings that are on the page now. */
async function runOnView(source: string) {
  await act(async () => {
    await vi.waitFor(() => {
      const state = useStudioStore.getState();
      expect(state.error).toBeNull();
      expect(state.isSimulating).toBe(false);
      expect(state.resultExperimentKey).toBe(studioStageExperimentKey(state));
      expect(state.result?.experiment?.randomness.seed_source).toBe(source);
    }, { timeout: hostTime(120_000) });
  });
  const { result } = useStudioStore.getState();
  if (!result?.experiment) throw new Error("Missing simulation");
  const { randomness, experiment_sha256: experiment } = result.experiment;
  return { seed: randomness.seed, experiment, trace: result.states, spikes: result.spikes };
}

it("keeps the trial on view with the seed that its run drew, only while the page still describes that run", async () => {
  await openModel("PoissonNeuron");
  await edit("rate_hz (Hz)", "85");
  await runOnView("model-default");
  expect(drawnSeed()).toBeNull();

  await choose("trial mode", "fresh");
  const former = await runOnView("drawn");
  expect(drawnSeed()?.textContent).toContain(`The run on view drew the seed ${String(former.seed)}.`);

  // The page has moved on: that seed belongs to another rate, and nothing is taken over.
  await edit("rate_hz (Hz)", "90");
  expect(drawnSeed()).toBeNull();
  await act(async () => { useStudioStore.getState().keepTrial(); });
  expect(useStudioStore.getState()).toMatchObject({ trial: "fresh", seed: null });

  const drawn = await runOnView("drawn");
  expect(drawn.seed).not.toBe(former.seed);
  await act(async () => { drawnSeed()?.querySelector("button")?.click(); });
  expect(useStudioStore.getState()).toMatchObject({ trial: "replay", seed: drawn.seed });
  expect(drawnSeed()).toBeNull();
  expect(input("seed").value).toBe(String(drawn.seed));
  expect(document.activeElement).toBe(input("seed"));
  const kept = await runOnView("request");
  expect([kept.seed, kept.trace, kept.spikes]).toEqual([drawn.seed, drawn.trace, drawn.spikes]);
});

it("offers no trial to keep where the model draws nothing", async () => {
  await openModel("PerfectIntegratorNeuron");
  await choose("trial mode", "fresh");
  await runOnView("none");
  expect(drawnSeed()).toBeNull();
});

it("holds a loaded current and duration, and keeps its room while they are moved", async () => {
  await openModel("PerfectIntegratorNeuron");
  const reach = (label: string) => { const { min, max, step, value } = input(label); return [min, max, step, value]; };
  await act(async () => { useStudioStore.setState({ current: 500, duration: 4000 }); });
  expect([reach("I"), reach("T (ms)")]).toEqual([["-100", "1000", "0.1", "500"], ["10", "8000", "10", "4000"]]);
  await edit("I", "20");
  await edit("T (ms)", "50");
  // The room does not shrink under the thumb.
  expect([reach("I"), reach("T (ms)")]).toEqual([["-100", "1000", "0.1", "20"], ["10", "8000", "10", "50"]]);
  expect(useStudioStore.getState()).toMatchObject({ current: 20, duration: 50 });
  await act(async () => { useStudioStore.setState({ current: 0.04 }); });
  expect(reach("I")).toEqual(["-100", "100", "0.01", "0.04"]);
  expect(input("I").getAttribute("aria-valuetext")).toBe("0.0400");
  await simulation();
});

it("holds a loaded parameter outside the range that its model declares", async () => {
  await openModel("AdExNeuron");
  const declared = Number(input("tau_w (ms)").max);
  await act(async () => { useStudioStore.setState((state) => ({ modelParams: { ...state.modelParams, tau_w: 2 * declared } })); });
  expect([input("tau_w (ms)").value, input("tau_w (ms)").max]).toEqual([String(2 * declared), String(4 * declared)]);
});

it("runs the edited ODE and its sinusoidal input independently of an inactive model seed", async () => {
  await act(async () => {
    useStudioStore.setState({ sourceMode: "ode", modelParams: { seed: 9223372036854775807n } });
    root.render(<ParameterSliders />);
  });
  expect(input("seed").value).toBe("");
  expect(input("dt").value).toBe("0.1");
  expect(input("T (ms)").value).toBe("100");
  expect(container.querySelector('[aria-label="f (Hz)"]')).toBeNull();
  await choose("Current protocol", "sine");
  await edit("f (Hz)", "50");
  await edit("tau_m", "25");
  await edit("v₀", "-60");
  for (const slider of container.querySelectorAll('input[type="range"]')) {
    expect(slider.getAttribute("aria-label")).toBeTruthy();
    expect(slider.getAttribute("aria-valuetext")).toBeTruthy();
  }
  const result = await simulation();
  expect(result.experiment).toMatchObject({ source: "ode", parameters: { tau_m: 25 }, initial_state: { v: -60 } });
  expect(result.raw?.drive?.[50]).toBeCloseTo(10);
  expect(result.raw?.drive?.[150]).toBeCloseTo(-10);
});
