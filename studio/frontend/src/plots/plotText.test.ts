// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — cases for the text on a plot

/** Cases for the numbers of the plots' axes, measured and drawn on a real canvas. */

import { describe, expect, it } from "vitest";

import { axisTicks, drawAxisNumbers, niceStep, PLOT_FONT, stepDecimals } from "./plotText";
import { plotCanvas } from "./plotTestSupport";

/** The numbers of an axis. */
const numbers = (min: number, max: number, count = 4): string[] => axisTicks(min, max, count).map(({ text }) => text);

describe("niceStep", () => {
  it("returns 1 for non-positive or non-finite ranges", () => {
    expect(niceStep(0, 5)).toBe(1);
    expect(niceStep(-10, 5)).toBe(1);
    expect(niceStep(Number.NaN, 5)).toBe(1);
    expect(niceStep(Number.POSITIVE_INFINITY, 5)).toBe(1);
  });

  it("snaps rough steps onto the 1–2–5 decade ladder", () => {
    expect(niceStep(100, 5)).toBe(20);
    expect(niceStep(10, 5)).toBe(2);
    expect(niceStep(1, 5)).toBe(0.2);
    expect(niceStep(30, 5)).toBe(5);
    expect(niceStep(40, 5)).toBe(10);
  });
});

describe("stepDecimals", () => {
  it("gives a step the places it needs and no more", () => {
    expect([200, 10, 1, 0.5, 0.2, 0.1, 0.001, 0.0005, 1e-7].map(stepDecimals)).toEqual([0, 0, 0, 1, 1, 1, 3, 4, 7]);
    // The most places a number can be written with.
    expect(stepDecimals(1e-200)).toBe(100);
  });
});

describe("axisTicks", () => {
  it("numbers the round values from one end of an axis to the other, also at its ends", () => {
    expect(numbers(0, 10)).toEqual(["0", "2", "4", "6", "8", "10"]);
    axisTicks(0, 10, 4).forEach(({ value }, i) => { expect(value).toBeCloseTo(2 * i, 9); });
    expect(numbers(-67.7, -17.3)).toEqual(["-60", "-50", "-40", "-30", "-20"]);
    // 0.1 is no sum of halves of itself: a tick a rounding error past an end is still on it.
    expect(numbers(0.1, 0.4, 6)).toEqual(["0.10", "0.15", "0.20", "0.25", "0.30", "0.35", "0.40"]);
    expect(numbers(-0.3, 0.3, 6)).toEqual(["-0.3", "-0.2", "-0.1", "0.0", "0.1", "0.2", "0.3"]);
  });

  it("tells the gridlines of a narrow axis apart", () => {
    // Three digits, or two places, gave every line of these axes the same number.
    expect(numbers(-65.004, -65)).toEqual(["-65.004", "-65.003", "-65.002", "-65.001", "-65.000"]);
    expect(numbers(1000, 1004)).toEqual(["1000", "1001", "1002", "1003", "1004"]);
    expect(numbers(0.0001, 0.0003)).toEqual(["1.0e-4", "1.5e-4", "2.0e-4", "2.5e-4", "3.0e-4"]);
  });

  it("writes long numbers with a power of ten where that is shorter, all of an axis alike", () => {
    expect(numbers(0, 1_200_000, 6)).toEqual(["0", "2e+5", "4e+5", "6e+5", "8e+5", "1.0e+6", "1.2e+6"]);
    expect(numbers(0, 0.000004)).toEqual(["0", "1e-6", "2e-6", "3e-6", "4e-6"]);
    expect(numbers(-1_000_000, 0)).toEqual(["-1.0e+6", "-8e+5", "-6e+5", "-4e+5", "-2e+5", "0"]);
    // Six characters fit as they are, and a power of ten would not make these shorter.
    expect(numbers(0, 400_000)).toEqual(["0", "100000", "200000", "300000", "400000"]);
    expect(numbers(1_234_560, 1_234_564)).toEqual(["1234560", "1234561", "1234562", "1234563", "1234564"]);
  });

  it("ends where no step leads on, and gives an axis without an end no numbers", () => {
    expect(axisTicks(1, 1 + Number.EPSILON, 4)).toEqual([]);
    expect(axisTicks(1e300, 1e300, 4)).toEqual([]);
    expect(axisTicks(0, Infinity, 4)).toEqual([]);
    expect(axisTicks(NaN, 1, 4)).toEqual([]);
    expect(axisTicks(3, 3, 4)).toEqual([{ value: 3, text: "3" }]);
  });
});

describe("drawAxisNumbers", () => {
  it("centres each number under its line, moves the last one onto the canvas and leaves out one that would touch", () => {
    const { ctx, drawn } = plotCanvas(400, 50);
    ctx.fillStyle = "#727d8b";
    ctx.font = "20px serif";
    ctx.textAlign = "left";

    drawAxisNumbers(ctx, [["0", 52], ["10000", 100], ["20000", 130], ["30000", 160], ["40000", 388]].map(([text, x]) =>
      ({ text: String(text), x: Number(x) })), 20, 398);

    const { texts } = drawn();
    ctx.font = PLOT_FONT;
    const width = ctx.measureText("10000").width;
    // 20000 would lie over 10000, so its line has no number; 30000 has room again.
    expect(texts.map(({ text }) => text)).toEqual(["0", "10000", "30000", "40000"]);
    const middles = texts.map((text) => text.at[0] + text.width / 2);
    [52, 100, 160, 398 - width / 2].forEach((x, i) => { expect(middles[i]).toBeCloseTo(x, 2); });
    expect(texts.every(({ at: [, y], colour }) => y === 20 && colour === "#727d8b")).toBe(true);
  });

  it("keeps four pixels between two numbers", () => {
    const { ctx, drawn } = plotCanvas(200, 50);
    ctx.font = PLOT_FONT;
    const width = ctx.measureText("100").width;
    /** How many of two numbers this far apart are written. */
    const written = (apart: number) => {
      drawAxisNumbers(ctx, [{ text: "100", x: 50 }, { text: "200", x: 50 + width + apart }], 20, 200);
      return drawn().texts.length;
    };

    expect([3.9, 4.1].map(written)).toEqual([1, 2]);
  });
});
