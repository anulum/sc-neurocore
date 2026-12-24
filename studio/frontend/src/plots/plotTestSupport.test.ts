// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — cases for the support of the plot cases

/** What the plot cases rely on: that a drawing is read as it was drawn, and a reading never guesses. */

import { Window } from "happy-dom";
import { describe, expect, it } from "vitest";

import { drawPageCanvases, drawPlotPanel, extentOf, plotCanvas, readDrawing } from "./plotTestSupport";

describe("a canvas read back", () => {
  it("gives each text whole, wherever Skia cut it, and keeps two texts of one line apart", () => {
    const { ctx, drawn } = plotCanvas(600, 100);
    const written = ["zoom: 0.1–0.3 ms (dbl-click to reset)", "b vs a  (0–10 Hz, 2 unavailable)", "phase lag (°) · signed drive maximum",
      "|float64 − bit-true| < ½ LSB & |Δrate/Δp|·|p|", "a \"b\" 'c' > d", "E: 11Hz  I: 21Hz"];
    ctx.font = "11px monospace";
    written.forEach((text, row) => { ctx.fillText(text, 10, 12 * (row + 1)); });
    ctx.fillText("0.10", 10, 90);
    ctx.fillText("0.20", 50, 90);
    ctx.font = "bold 13px sans-serif";
    ctx.fillText("State Variable Ranges", 100, 90);

    const { texts } = drawn();

    expect(texts.map(({ text }) => text)).toEqual([...written, "0.10", "0.20", "State Variable Ranges"]);
    expect(texts.map(({ bold }) => bold)).toEqual([...written.map(() => false), false, false, true]);
    expect(texts.slice(0, -1).map(({ width }) => width)).toEqual(
      [...written, "0.10", "0.20"].map((text) => { ctx.font = "11px monospace"; return ctx.measureText(text).width; }));
    expect(texts.map(({ at }) => at)).toEqual([[10, 12], [10, 24], [10, 36], [10, 48], [10, 60], [10, 72], [10, 90], [50, 90], [100, 90]]);
  });

  it("leaves two letters that share one sign, and a sign it cannot name, as they are written", () => {
    const font = 'font-size="11" font-family="DejaVu Sans Mono" y="1, "';
    expect(readDrawing(`<svg><text ${font} x="1, ">fi</text><text ${font} x="90, ">&unknown;</text></svg>`).texts.map(({ text }) => text))
      .toEqual(["fi", "&unknown;"]);
  });

  it("does not join a text to one of another colour, line or direction that ends where it starts", () => {
    const { ctx, drawn } = plotCanvas(200, 100);
    ctx.font = "11px monospace";
    const next = 10 + ctx.measureText("ab").width;
    ctx.fillText("ab", 10, 20);
    ctx.fillStyle = "#ff0000";
    ctx.fillText("cd", next, 20);
    ctx.fillText("ef", next + ctx.measureText("cd").width, 21);
    ctx.translate(0, 100);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("gh", next + ctx.measureText("cdef").width, 21);

    expect(drawn().texts.map(({ text, colour, upwards }) => [text, colour, upwards])).toEqual([
      ["ab", "#000000", false], ["cd", "#ff0000", false], ["ef", "#ff0000", false], ["gh", "#ff0000", true],
    ]);
  });

  it("gives the place of a text by its first character, however it was aligned, turned or squeezed", () => {
    const { ctx, drawn } = plotCanvas(400, 300);
    ctx.font = "11px monospace";
    const width = ctx.measureText("a·b").width;
    ctx.textAlign = "right";
    ctx.fillText("a·b", 100, 20);
    ctx.save();
    ctx.translate(10, 150);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.fillText("a·b", 0, 0);
    ctx.restore();
    ctx.textAlign = "left";
    ctx.fillText("a·b", 200, 40, width / 2);

    const { texts } = drawn();

    expect(texts.map(({ text }) => text)).toEqual(["a·b", "a·b", "a·b"]);
    [[100 - width, 20], [10, 150 + width / 2], [200, 40]].forEach(([x = NaN, y = NaN], i) => {
      expect(texts[i]?.at[0]).toBeCloseTo(x, 2);
      expect(texts[i]?.at[1]).toBeCloseTo(y, 2);
    });
    // The width of a text is the one it has on the canvas.
    [width, width, width / 2].forEach((shown, i) => { expect(texts[i]?.width).toBeCloseTo(shown, 2); });
  });

  it("gives rectangles, lines and shapes with their colours, their cover and what they are cut to", () => {
    const { ctx, drawn } = plotCanvas(200, 100);
    ctx.scale(2, 2);
    ctx.fillStyle = "rgba(79, 195, 247, 0.6)";
    ctx.fillRect(1, 2, 3, 4);
    ctx.strokeStyle = "#30363d";
    ctx.strokeRect(0, 0, 10, 20);
    ctx.save();
    ctx.beginPath();
    ctx.rect(5, 6, 7, 8);
    ctx.clip();
    ctx.strokeStyle = "white";
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(20, 10);
    ctx.moveTo(1, 1);
    ctx.lineTo(2, 2);
    ctx.stroke();
    ctx.restore();
    ctx.beginPath();
    ctx.arc(30, 20, 4, 0, 2 * Math.PI);
    ctx.fill();

    const { rects, lines, shapes } = drawn();

    expect(rects).toEqual([
      { colour: "#4fc3f7", opacity: expect.closeTo(0.6, 6) as number, clip: null, x: 2, y: 4, width: 6, height: 8, outline: false },
      { colour: "#30363d", opacity: 1, clip: null, x: 0, y: 0, width: 20, height: 40, outline: true },
    ]);
    expect(lines).toEqual([{
      colour: "#ffffff", opacity: 1, clip: { x: 10, y: 12, width: 14, height: 16 }, parts: [[[0, 0], [40, 20]], [[2, 2], [4, 4]]],
    }]);
    expect(shapes).toHaveLength(1);
    expect(shapes[0]?.clip).toBeNull();
    const dot = extentOf(shapes[0]?.parts ?? []);
    expect([dot.x, dot.y, dot.width, dot.height].map(Math.round)).toEqual([52, 32, 16, 16]);
  });

  it("shows nothing for a place that is no number, and only what is new after a reading", () => {
    const { ctx, drawn } = plotCanvas(100, 100);
    ctx.fillRect(NaN, 0, 10, 10);
    ctx.fillText("lost", 0, NaN);
    ctx.beginPath();
    ctx.moveTo(NaN, 0);
    ctx.lineTo(NaN, 5);
    ctx.stroke();
    expect(drawn()).toEqual({ texts: [], rects: [], lines: [], shapes: [] });
    ctx.fillRect(1, 1, 2, 2);
    expect(drawn().rects).toHaveLength(1);
    expect(drawn().rects).toHaveLength(0);
  });

  it.each([
    ["a colour that is a pattern", '<rect fill="url(#gr_1)" width="1" height="1"/>', "the colour url(#gr_1)"],
    ["a transform it does not know", '<rect transform="skewX(3)" width="1" height="1"/>', "the transform skewX(3)"],
    ["a transform without numbers", '<rect transform="none" width="1" height="1"/>', "the transform none"],
    ["a group without a clip", '<g opacity="0.5"></g>', 'the group opacity="0.5"'],
    ["a clip inside a clip", '<clipPath id="a"><rect width="1" height="1"/></clipPath><g clip-path="url(#a)"><g clip-path="url(#a)"></g></g>', "the group clip-path"],
    ["a clip nobody can name", '<clipPath><rect width="1" height="1"/></clipPath>', "a clip that has no name"],
    ["a clip along a curve", '<clipPath id="a"><path d="M0 0L1 1"/></clipPath>', "cut to a path"],
    ["a path without points", '<path fill="red"/>', "a path that has no points"],
    ["a text without a size", '<text font-family="DejaVu Sans" x="1, " y="1, ">a</text>', 'the text font-family="DejaVu Sans"'],
    ["a text without a family", '<text font-size="11" x="1, " y="1, ">a</text>', 'the text font-size="11"'],
    ["a picture", '<image width="1" height="1"/>', "a image"],
  ])("refuses %s instead of leaving it out", (_, svg, named) => {
    expect(() => readDrawing(`<svg>${svg}</svg>`)).toThrow(named);
  });
});

describe("the canvases of a page", () => {
  it("draw, are emptied by a new size, and are read one by one", () => {
    const page = new Window();
    const shown = drawPageCanvases(page);
    const [first, second] = [0, 1].map(() => page.document.createElement("canvas") as unknown as HTMLCanvasElement);
    if (first === undefined || second === undefined) throw new Error("The page made no canvas");
    expect(first.getContext("webgl")).toBeNull();
    expect(() => shown(first)).toThrow("Nothing asked this canvas for a context");
    first.width = 40;
    first.getContext("2d")?.scale(2, 2);
    first.getContext("2d")?.fillRect(0, 0, 5, 5);
    second.getContext("2d")?.fillRect(1, 1, 1, 1);
    expect(shown(first).rects).toMatchObject([{ width: 5, height: 5 }]);
    expect(shown(second).rects).toMatchObject([{ x: 1, y: 1 }]);
  });

  it("give a plot the panel the case asks for, and refuse one that is not on the page", () => {
    const page = new Window();
    const canvas = page.document.createElement("canvas") as unknown as HTMLCanvasElement;
    expect(() => drawPlotPanel(canvas, page, 400, 300)).toThrow("The plot is not on the page");
    expect(() => drawPlotPanel(null, page, 400, 300)).toThrow("The plot is not on the page");
    (page.document.body as unknown as HTMLElement).append(canvas);

    const shown = drawPlotPanel(canvas, page, 400, 300);

    expect(canvas.parentElement?.getBoundingClientRect()).toMatchObject({ x: 0, y: 0, width: 400, height: 300 });
    canvas.getContext("2d")?.fillRect(1, 2, 3, 4);
    expect(shown().rects).toMatchObject([{ x: 1, y: 2, width: 3, height: 4 }]);
  });
});
