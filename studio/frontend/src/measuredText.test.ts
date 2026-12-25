// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — a small measured number reads as what it is

import { describe, expect, it } from "vitest";

import { measuredText, percentText, sampleTimeText } from "./measuredText";

describe("a measured number", () => {
  it.each([
    [-64.0710109, 2, "-64.07"],
    [1, 2, "1.00"],
    [0.13302961, 2, "0.133"],
    [0.0001, 2, "0.0001"],
    [-0.00346354, 2, "-0.00346"],
    [0.386719, 4, "0.3867"],
    [0.01, 4, "0.0100"],
    [0.001511, 4, "0.00151"],
    [6e-6, 4, "0.000006"],
    [2.4e-8, 4, "2.4e-8"],
  ])("keeps what there is to see of %d with %d decimals", (value, decimals, text) => {
    expect(measuredText(value, decimals)).toBe(text);
  });

  it("is zero only when it is zero", () => {
    expect([measuredText(0, 2), measuredText(0, 4)]).toEqual(["0.00", "0.0000"]);
    for (let power = -1; power > -12; power -= 1) expect(Number(measuredText(4 * 10 ** power, 2))).toBeCloseTo(4 * 10 ** power, 12 - power);
  });
});

describe("a percentage", () => {
  it.each([
    [0.8125, "81.3%"], [1.18125, "118.1%"], [0.0025065, "0.3%"], [0.001, "0.1%"], [0.00045113, "0.05%"], [0.0000028, "0.0003%"],
    [-0.0001, "-0.01%"], [0, "0.0%"],
  ])("of %d is %s", (fraction, text) => {
    expect(percentText(fraction)).toBe(text);
  });
});

describe("the time of a sample", () => {
  it.each([
    [251, 1, "251.0"],
    [12.3, 0.1, "12.3"],
    [0.15000000000000002, 0.05, "0.15"],
    [2.475, 0.025, "2.475"],
    [20, 0.01, "20.00"],
    [1 / 3, 1 / 3, "0.333333"],
  ])("of %d ms in a run with a step of %d ms is %s", (time, step, text) => {
    expect(sampleTimeText(time, step)).toBe(text);
  });

  it.each([1, 0.5, 0.1, 0.05, 0.025, 0.01, 0.0125, 0.001])("differs from the one before it at a step of %d ms", (step) => {
    const times = Array.from({ length: 400 }, (_, index) => sampleTimeText((index + 1) * step, step));
    expect(new Set(times).size).toBe(times.length);
  });
});
