// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the step count of a run on the decimal grid, and the length of a step in each unit

import { describe, expect, it } from "vitest";

import { milliseconds, runSteps, runStepsText, seconds, stepMilliseconds } from "./studioRunSteps";

describe("runSteps", () => {
  it.each([
    [2.3, 0.01, 230], [0.3, 0.1, 3], [100, 0.1, 1000], [82, 4.1, 20], [100, 0.3, 333], [2000, 10, 200], [0.05, 0.1, 0],
    [1000.01, 0.01, 100_001], [1, 3, 0], [1e21, 1e20, 10], [5e-324, 5e-324, 1],
  ])("counts %d ms in steps of %d ms as the service does", (duration, step, steps) => {
    expect(runSteps(duration, step)).toBe(steps);
  });

  it.each([[0, 0.1], [-1, 0.1], [10, 0], [10, -0.1], [Number.NaN, 1], [1, Number.NaN], [Infinity, 1], [1, Infinity]])(
    "has no count for %d ms in steps of %d ms", (duration, step) => {
      expect(runSteps(duration, step)).toBeNull();
      expect(runStepsText(duration, step)).toBe("—");
    });
});

describe("runStepsText", () => {
  it("names the limit from the first step beyond it, and a run without a step", () => {
    const most = (100_000).toLocaleString();
    expect(runStepsText(1000, 0.01)).toBe(most);
    expect(runStepsText(1000.01, 0.01)).toBe(`${(100_001).toLocaleString()} · a run may take ${most}`);
    expect(runStepsText(0.05, 0.1)).toBe("0 · the run is shorter than one step");
  });
});

describe("seconds", () => {
  it("is the way back from milliseconds", () => {
    expect([4.1, 0.1, 10, 0.3].map(seconds)).toEqual([0.0041, 0.0001, 0.01, 0.0003]);
    expect([0.0041, 0.0049, 0.0001].map((step) => seconds(milliseconds(step)))).toEqual([0.0041, 0.0049, 0.0001]);
  });
});

describe("stepMilliseconds", () => {
  it("moves the decimal point of a step in seconds", () => {
    expect([0.0041, 0.0049, 0.01, 2, 1e-7].map(milliseconds)).toEqual([4.1, 4.9, 10, 2000, 1e-4]);
    expect(stepMilliseconds(0.0041, { clock: { unit: "s", mode: "adjustable" } })).toBe(4.1);
  });

  it("keeps a step in milliseconds, and takes the macro step where a model has one", () => {
    expect([stepMilliseconds(0.1, null), stepMilliseconds(0.1, {}), stepMilliseconds(0.1, { clock: { unit: "ms", mode: "fixed" } })]).toEqual([0.1, 0.1, 0.1]);
    expect(stepMilliseconds(0.01, { clock: { unit: "ms", mode: "fixed" }, macro_step: { sub_step_ms: 0.01, step_ms: 0.5 } })).toBe(0.5);
  });
});
