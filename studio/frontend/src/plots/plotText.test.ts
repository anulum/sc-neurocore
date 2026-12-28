// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — cases for the text on a plot

/** Cases for the numbers, legends and sentences of the plots, measured and drawn on a real canvas. */

import { describe, expect, it } from "vitest";

import { plotFrame } from "./plotFrame";
import {
  axisTicks, drawAxisNumbers, legendSlots, niceStep, PLOT_FONT, PLOT_ROW, stepDecimals, textRows, writeLegend, writeRows,
  type PlotText,
} from "./plotText";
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

  it("numbers an axis that runs downwards from its beginning as well", () => {
    expect(numbers(-0.4, -5)).toEqual(["-1", "-2", "-3", "-4", "-5"]);
    expect(axisTicks(10, 0, 4)).toEqual(axisTicks(0, 10, 4).reverse());
    expect(axisTicks(-Infinity, Infinity, 4)).toEqual([]);
    expect(axisTicks(Infinity, -Infinity, 4)).toEqual([]);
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

  it("numbers an axis that ends at the largest number, and one that is wider than it", () => {
    const most = Number.MAX_VALUE;

    expect(numbers(0, most)).toEqual(["0", "5e+307", "1e+308", "1.5e+308"]);
    expect(numbers(-most, most)).toEqual(["-1e+308", "0", "1e+308"]);
    expect(numbers(-most, most, 6)).toEqual(["-1.5e+308", "-1e+308", "-5e+307", "0", "5e+307", "1e+308", "1.5e+308"]);
    expect(axisTicks(most, -most, 6)).toEqual(axisTicks(-most, most, 6).reverse());
    // The one round step that a single number asks for would be 2e308, which is infinite.
    expect(numbers(0, most, 1)).toEqual(["0", "1e+308"]);
    expect(numbers(-most, most, 1)).toEqual(["-1e+308", "0", "1e+308"]);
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

const [GREY, AMBER] = ["#727d8b", "#ffb74d"];

describe("textRows", () => {
  const { ctx } = plotCanvas(10, 10);
  ctx.font = PLOT_FONT;
  const letter = ctx.measureText("m").width;
  /** The words of the rows a text takes. */
  const rows = (text: string, width: number, room?: number) =>
    textRows(ctx, [{ text, colour: GREY }], width, room).map((row) => row.text);

  it("breaks a text at its blanks where the next word would leave the row", () => {
    expect(rows("one two three", 13 * letter + 0.1)).toEqual(["one two three"]);
    expect(rows("one two three", 13 * letter - 0.1)).toEqual(["one two", "three"]);
    expect(rows("one two three", 5 * letter + 0.1)).toEqual(["one", "two", "three"]);
  });

  it("gives a word wider than a row a row of its own", () => {
    expect(rows("a characterisation of", 6 * letter)).toEqual(["a", "characterisation", "of"]);
    expect(rows("characterisation", 6 * letter)).toEqual(["characterisation"]);
  });

  it("measures in the type of the plot, whatever type the canvas was left in", () => {
    ctx.font = "30px monospace";

    expect(rows("one two three", 13 * letter + 0.1)).toEqual(["one two three"]);
  });

  it("writes each row of a text like the text", () => {
    const texts: PlotText[] = [{ text: "State ranges", colour: AMBER, heading: true }, { text: "", colour: GREY }, { text: "v", colour: GREY }];

    expect(textRows(ctx, texts, 7 * letter)).toEqual([
      { text: "State", colour: AMBER, heading: true }, { text: "ranges", colour: AMBER, heading: true },
      { text: "", colour: GREY }, { text: "v", colour: GREY },
    ]);
  });

  it("ends before the first text that does not fit whole", () => {
    const texts = ["one two", "three four", "five"].map((text): PlotText => ({ text, colour: GREY }));
    /** How many rows are kept in a height. */
    const kept = (room: number) => textRows(ctx, texts, 5 * letter + 0.1, room).map(({ text }) => text);

    expect(kept(5 * PLOT_ROW)).toEqual(["one", "two", "three", "four", "five"]);
    expect(kept(5 * PLOT_ROW - 1)).toEqual(["one", "two", "three", "four"]);
    // Neither half of the second text, nor the third one without it.
    expect(kept(4 * PLOT_ROW - 1)).toEqual(["one", "two"]);
    expect(kept(PLOT_ROW)).toEqual([]);
  });
});

describe("writeRows", () => {
  const frame = plotFrame(200, 150);

  it("writes one row under the other from the top of the frame, and gives what is left", () => {
    const { ctx, drawn } = plotCanvas(frame.width, frame.height);

    const left = writeRows(ctx, frame, [{ text: "Ranges", colour: AMBER, heading: true }, { text: "v: 1", colour: GREY }]);

    const { texts } = drawn();
    expect(texts.map(({ text, colour, bold, at }) => [text, colour, bold, ...at])).toEqual([
      ["Ranges", AMBER, true, frame.left, frame.top + 10], ["v: 1", GREY, false, frame.left, frame.top + 24],
    ]);
    ctx.font = PLOT_FONT;
    const plain = ctx.measureText("v: 1").width;
    ctx.font = `bold ${PLOT_FONT}`;
    expect(texts[0]?.width).toBeCloseTo(ctx.measureText("Ranges").width, 2);
    expect(texts[1]?.width).toBeCloseTo(plain, 2);
    expect(left).toEqual({ ...frame, top: frame.top + 2 * PLOT_ROW });
    expect(writeRows(ctx, frame, [])).toEqual(frame);
  });

  it("squeezes a row that is wider than the frame into it", () => {
    const { ctx, drawn } = plotCanvas(frame.width, frame.height);

    writeRows(ctx, frame, [{ text: "threshold_adaptation_increment", colour: GREY }]);

    expect(drawn().texts[0]?.width).toBeCloseTo(frame.plotWidth, 0);
  });
});

describe("legendSlots", () => {
  it("keeps entries on one row while they fit and wraps before one would leave the plot", () => {
    expect(legendSlots([50, 50, 50], 300)).toEqual([
      { x: 0, row: 0 }, { x: 78, row: 0 }, { x: 156, row: 0 },
    ]);
    expect(legendSlots([100, 100, 100], 300)).toEqual([
      { x: 0, row: 0 }, { x: 128, row: 0 }, { x: 0, row: 1 },
    ]);
  });

  it("gives an entry wider than the plot a row of its own", () => {
    expect(legendSlots([500, 20], 300)).toEqual([{ x: 0, row: 0 }, { x: 0, row: 1 }]);
  });
});

describe("writeLegend", () => {
  const frame = plotFrame(200, 150);
  /** Write a legend and give what the canvas shows and what is left below it. */
  function legend(...names: string[]) {
    const { ctx, drawn } = plotCanvas(frame.width, frame.height);
    // Whatever was drawn before, the entries begin right of their swatches.
    ctx.textAlign = "center";
    const left = writeLegend(ctx, frame, names.map((text, i) => ({ text, colour: i % 2 === 0 ? GREY : AMBER })));
    return { left, ...drawn() };
  }

  it("writes each name in its colour behind a swatch of that colour, and gives what is left", () => {
    const { left, texts, rects } = legend("v", "w");

    expect(texts.map(({ text, colour }) => [text, colour])).toEqual([["v", GREY], ["w", AMBER]]);
    expect(rects.map(({ colour, width, height }) => [colour, width, height])).toEqual([[GREY, 8, 2], [AMBER, 8, 2]]);
    texts.forEach(({ at: [x, y] }, i) => { expect([x - (rects[i]?.x ?? 0), y - (rects[i]?.y ?? 0)]).toEqual([11, 5]); });
    expect(rects[0]).toMatchObject({ x: frame.left, y: frame.top + 5 });
    expect(left).toEqual({ ...frame, top: frame.top + PLOT_ROW });
  });

  it("wraps where the names need it, and squeezes one that is wider than the frame", () => {
    const { left, texts } = legend("recovery", "threshold_adaptation_increment", "v");

    expect(texts.map(({ at: [, y] }) => y)).toEqual([18, 32, 46]);
    expect((texts[1]?.at[0] ?? NaN) + (texts[1]?.width ?? NaN)).toBeCloseTo(frame.left + frame.plotWidth, 0);
    expect(left.top).toBe(frame.top + 3 * PLOT_ROW);
  });

  it("takes no room without an entry", () => {
    expect(legend()).toEqual({ left: frame, texts: [], rects: [], lines: [], shapes: [] });
  });
});
