// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio saved-session persistence tests

import { defaultEquationIrConfiguration } from "./equationIrConfig";
import { describe, expect, it } from "vitest";

import { studioSavedSessionRestoreState, studioSavedSessionState, type StudioSavedSessionInput } from "./studioSavedSessions";
import { parseStudioJson, stringifyStudioJson } from "./studioJson";

/**
 * Take a snapshot through the text that the browser keeps.
 *
 * @param state - The snapshot.
 * @returns What is read back.
 */
const reread = (state: Record<string, unknown>) => parseStudioJson(stringifyStudioJson(state)) as Record<string, unknown>;

describe("Studio saved-session snapshots", () => {
  const demoInput: StudioSavedSessionInput = {
    current: 10,
    dt: 0.1,
    duration: 100,
    equations: ["dv/dt = -v / tau"],
    modelParams: { tau: 10 },
    odeInit: { v: -65 },
    equationIrConfig: defaultEquationIrConfiguration(),
    odeParams: { tau: 20 },
    protocol: "constant",
    reset: "v = -65",
    detection: "level",
    selectedModelName: "lif",
    sourceMode: "model",
    threshold: "v > -50",
    frequencyHz: 10,
    seed: 42,
    trial: "replay",
  };

  it("keeps the exact method and format through browser session serialization", () => {
    const saved = studioSavedSessionState({ ...demoInput, modelIntegrator: "rk4", modelQFormat: "Q16.16" });
    expect(studioSavedSessionRestoreState(reread(saved)))
      .toMatchObject({ modelIntegrator: "rk4", modelQFormat: "Q16.16" });
    expect(() => studioSavedSessionRestoreState({ ...saved, modelIntegrator: 7 }))
      .toThrow("Saved RTL integrator must be a non-empty option.");
  });

  it("builds the persisted state snapshot from the active Studio state", () => {
    expect(studioSavedSessionState(demoInput)).toEqual({
      equationIrConfig: defaultEquationIrConfiguration(),
      current: 10,
      dt: 0.1,
      duration: 100,
      equations: ["dv/dt = -v / tau"],
      modelParams: { tau: 10 },
      odeInit: { v: -65 },
      odeParams: { tau: 20 },
      protocol: "constant",
      reset: "v = -65",
      detection: "level",
      selectedModelName: "lif",
      sourceMode: "model",
      threshold: "v > -50",
      frequencyHz: 10,
      seed: 42,
      trial: "replay",
    });
  });

  it("restores valid persisted state with finite numeric records and zero current", () => {
    expect(studioSavedSessionRestoreState({
      ...studioSavedSessionState(demoInput),
      current: 0,
      equations: ["ok", 4],
      modelParams: { keep: 1, drop: Number.NaN, text: "x" },
      odeInit: { v: -64, invalid: Number.POSITIVE_INFINITY },
      sourceMode: "ode",
    })).toEqual({
      ...demoInput,
      current: 0,
      equations: ["ok"],
      modelParams: { keep: 1 },
      odeInit: { v: -64 },
      sourceMode: "ode",
    });
  });

  it("keeps how spikes are counted, and refuses a way that is not known", () => {
    const kept = studioSavedSessionState({ ...demoInput, reset: "", detection: "crossing" });
    expect(studioSavedSessionRestoreState(kept).detection).toBe("crossing");
    expect(() => studioSavedSessionRestoreState({ ...kept, detection: "edge" })).toThrow("in a way that is not known here");
  });

  it("takes equations and rules over several lines as they are stored, without a remark among the equations", () => {
    expect(studioSavedSessionRestoreState({
      ...studioSavedSessionState(demoInput),
      equations: [" dv/dt =\r\n2", "# note"], threshold: "v >\n1 ", reset: "v = 0;\r\nw = 1",
    })).toMatchObject({ equations: [" dv/dt =\r\n2"], threshold: "v >\n1 ", reset: "v = 0;\r\nw = 1" });
  });

  it("falls back safely for malformed restored session fields", () => {
    expect(studioSavedSessionRestoreState({
      current: Number.NaN,
      dt: 0,
      duration: Number.POSITIVE_INFINITY,
      equations: "not-array",
      modelParams: [],
      odeInit: null,
      odeParams: { keep: 2, bad: "x" },
      protocol: 4,
      reset: null,
      selectedModelName: false,
      sourceMode: "invalid",
      threshold: undefined,
      frequencyHz: -3,
      seed: undefined,
      trial: "random",
    })).toEqual({
      equationIrConfig: defaultEquationIrConfiguration(),
      current: 10,
      dt: 0.1,
      duration: 100,
      equations: [],
      modelParams: {},
      odeInit: {},
      odeParams: { keep: 2 },
      protocol: "constant",
      reset: "",
      detection: "level",
      selectedModelName: "",
      sourceMode: "model",
      threshold: "",
      frequencyHz: 10,
      seed: null,
      trial: "replay",
    });
  });

  it("restores an explicit fresh trial and a missing seed as the model default", () => {
    expect(studioSavedSessionRestoreState({
      ...studioSavedSessionState(demoInput),
      seed: undefined,
      trial: "fresh",
      frequencyHz: 40,
    })).toEqual({ ...demoInput, seed: null, trial: "fresh", frequencyHz: 40 });
  });
});

describe("exact saved-session seeds", () => {
  it("preserves a full-domain seed and inactive legacy model seed across the stored text", () => {
    const text = '{"sourceMode":"ode","seed":9223372036854775807,"modelParams":{"seed":9007199254740993}}';
    const state = parseStudioJson(text) as Record<string, unknown>;
    const snapshot = studioSavedSessionRestoreState(state);
    expect(snapshot.seed).toBe(9223372036854775807n);
    expect(snapshot.modelParams.seed).toBe(9007199254740993n);
    expect(stringifyStudioJson(state)).toBe(text);
  });
  it.each([1.5, -1, "42", 2n ** 63n])("refuses malformed explicit seed %s before restoration", (seed) => {
    expect(() => studioSavedSessionRestoreState({ seed })).toThrow("Saved simulation seed");
  });
});

it("restores ODE coefficient maps to their Float64 domain while preserving their separate simulation seed", () => {
  const restored = studioSavedSessionRestoreState(parseStudioJson('{"sourceMode":"ode","seed":9223372036854775807,'
    + '"odeParams":{"seed":9007199254740993},"odeInit":{"seed":9007199254740993}}') as Record<string, unknown>);
  expect(restored.seed).toBe(9223372036854775807n);
  expect(restored.odeParams.seed).toBe(Number(9007199254740993n));
  expect(restored.odeInit.seed).toBe(Number(9007199254740993n));
});
