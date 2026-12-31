// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — a real canvas and complete runs for the plot cases

/**
 * A canvas that really draws, for the cases that run without a browser.
 *
 * Skia, which draws a canvas in Chromium, draws here too and gives the picture
 * back as SVG. A case therefore reads what came out: a coordinate that is no
 * number has left nothing, a clip and a transform have had their effect, and a
 * colour is the one that was understood. The pixels are checked in Chromium
 * itself, in e2e/analysis-plot-live.spec.ts and e2e/trace-data-custody-live.spec.ts.
 */

import { createCanvas, SvgExportFlag, type SvgCanvas } from "@napi-rs/canvas";
import type { ICanvasAdapter, ICanvasRenderingContext2D, Window as PageWindow } from "happy-dom";

import type { SimulateResponse } from "../api/types";

/** A place on the canvas, in pixels from its top left corner. */
export type Point = readonly [x: number, y: number];

/** An upright rectangle. */
export interface Area {
  /** Left edge. */
  x: number;
  /** Top edge. */
  y: number;
  /** Width, never negative. */
  width: number;
  /** Height, never negative. */
  height: number;
}

/** What every mark on the canvas has. */
export interface Mark {
  /** Its colour, as `#rrggbb`. */
  colour: string;
  /** How much of what lies below it covers, from 0 to 1. */
  opacity: number;
  /** The part of the canvas it is cut to, or `null` for all of it. */
  clip: Area | null;
}

/** A piece of text. */
export interface DrawnText extends Mark {
  /** The characters. */
  text: string;
  /** Where the first one starts, on the baseline. */
  at: Point;
  /** Whether it reads from bottom to top. */
  upwards: boolean;
  /** Whether it is set in bold. */
  bold: boolean;
  /** How far it reaches in the direction it reads, however it was squeezed. */
  width: number;
}

/** A rectangle, filled or outlined. */
export interface DrawnRect extends Mark, Area {
  /** Whether only its outline is drawn. */
  outline: boolean;
}

/** A line, or a filled shape such as a dot; a broken line comes as the shape of its dashes. */
export interface DrawnPath extends Mark {
  /** Its parts, each a list of points; of a curve, the points it goes through. */
  parts: Point[][];
}

/** What a canvas shows, each kind in the order it was drawn. */
export interface Drawing {
  /** The texts. */
  texts: DrawnText[];
  /** The rectangles. */
  rects: DrawnRect[];
  /** The stroked lines. */
  lines: DrawnPath[];
  /** The filled shapes. */
  shapes: DrawnPath[];
}

/** An affine map in the order of SVG: x' = ax + cy + e, y' = bx + dy + f. */
type Matrix = readonly [a: number, b: number, c: number, d: number, e: number, f: number];

/**
 * Read a list of numbers.
 *
 * @param list - The numbers, parted by commas or blanks.
 * @returns Each of them.
 */
function numbers(list = ""): number[] {
  return list.split(/[ ,]+/).filter((part) => part !== "").map(Number);
}

/**
 * Read a `transform`.
 *
 * @param transform - The attribute; without one nothing moves.
 * @returns The map it stands for.
 * @throws {Error} When Skia wrote a kind the plots do not use.
 */
function matrixOf(transform = "translate(0 0)"): Matrix {
  const [, kind, list] = /^(\w+)\(([^)]*)\)$/.exec(transform) ?? [];
  const [a = 0, b = 0, c = 0, d = 0, e = 0, f = 0] = numbers(list);
  if (kind === "translate") return [1, 0, 0, 1, a, b];
  if (kind === "scale") return [a, 0, 0, b, 0, 0];
  if (kind === "matrix") return [a, b, c, d, e, f];
  throw new Error(`A drawing with the transform ${transform} cannot be read`);
}

/**
 * Bring a point to where the canvas shows it.
 *
 * @param matrix - The map in force.
 * @param x - Where the element puts the point.
 * @param y - Where the element puts the point.
 * @returns Its place on the canvas.
 */
function shown(matrix: Matrix, x: number, y: number): Point {
  const [a, b, c, d, e, f] = matrix;
  return [a * x + c * y + e, b * x + d * y + f];
}

/**
 * Give the smallest rectangle that holds every point.
 *
 * @param parts - Lists of points.
 * @returns The rectangle.
 */
export function extentOf(parts: readonly (readonly Point[])[]): Area {
  const points = parts.flat();
  const x = points.reduce((least, point) => Math.min(least, point[0]), Infinity);
  const y = points.reduce((least, point) => Math.min(least, point[1]), Infinity);
  return {
    x, y,
    width: points.reduce((most, point) => Math.max(most, point[0]), -Infinity) - x,
    height: points.reduce((most, point) => Math.max(most, point[1]), -Infinity) - y,
  };
}

const ruler = createCanvas(1, 1).getContext("2d");
const entities: Readonly<Record<string, string>> = { amp: "&", apos: "'", gt: ">", lt: "<", quot: '"' };

/**
 * Give a piece of text back its blanks.
 *
 * Of several blanks in a row Skia writes only one, but the characters keep
 * their places.
 *
 * @param characters - What Skia wrote.
 * @param places - Where each character starts, in the font of the ruler.
 * @returns The piece as it was drawn.
 */
function withBlanks(characters: string, places: readonly number[]): string {
  const each = Array.from(characters);
  if (each.length !== places.length) return characters;
  const blank = ruler.measureText(" ").width;
  const placed = each.flatMap((character, i) => places.slice(i, i + 1).map((place) => ({ character, place })));
  let piece = "";
  let end: number | null = null;
  for (const { character, place } of placed) {
    if (end !== null) piece += " ".repeat(Math.max(0, Math.round((place - end) / blank)));
    piece += character;
    end = place + ruler.measureText(character).width;
  }
  return piece;
}

/**
 * Read the SVG of a canvas.
 *
 * @param svg - What Skia wrote.
 * @returns The marks in it.
 * @throws {Error} When it holds something the plots never draw.
 */
export function readDrawing(svg: string): Drawing {
  const drawing: Drawing = { texts: [], rects: [], lines: [], shapes: [] };
  const clips = new Map<string, Area>();
  let defining: string | null = null;
  let clip: Area | null = null;
  // Skia writes a text in pieces, cut at its blanks and at signs such as `½`; the blanks themselves
  // are pieces without a place. A piece belongs to the text it starts right after.
  let line = "";
  let start = 0;
  let blank = false;
  for (const [, closing, kind = "", list = "", content = ""] of svg.matchAll(/<(\/?)(\w+)((?: [\w:-]+="[^"]*")*)\s*\/?>([^<]*)/g)) {
    if (closing === "/") {
      if (kind === "clipPath") defining = null;
      if (kind === "g") clip = null;
      continue;
    }
    if (kind === "svg") continue;
    const attributes = Object.fromEntries(Array.from(list.matchAll(/([\w:-]+)="([^"]*)"/g), ([, name = "", value = ""]) => [name, value]));
    if (kind === "clipPath") {
      if (attributes.id === undefined) throw new Error("A drawing with a clip that has no name cannot be read");
      defining = `url(#${attributes.id})`;
      continue;
    }
    if (kind === "g") {
      const own = clips.get(attributes["clip-path"] ?? "");
      if (own === undefined || clip !== null) throw new Error(`A drawing with the group${list} cannot be read`);
      clip = own;
      continue;
    }
    const matrix = matrixOf(attributes.transform);
    const place = (): Area => {
      const x = Number(attributes.x ?? 0), y = Number(attributes.y ?? 0);
      return extentOf([[shown(matrix, x, y), shown(matrix, x + Number(attributes.width), y + Number(attributes.height))]]);
    };
    if (defining !== null) {
      if (kind !== "rect") throw new Error(`A drawing cut to a ${kind} cannot be read`);
      clips.set(defining, place());
      continue;
    }
    const outline = attributes.fill === "none";
    const paint = outline ? "stroke" : "fill";
    const named = attributes[paint] ?? "black";
    if (!/^(#[0-9A-F]{6}|[a-z]+)$/.test(named)) throw new Error(`A drawing in the colour ${named} cannot be read`);
    ruler.fillStyle = named;
    const mark: Mark = { colour: ruler.fillStyle, opacity: Number(attributes[`${paint}-opacity`] ?? 1), clip };
    if (kind === "rect") drawing.rects.push({ ...mark, ...place(), outline });
    else if (kind === "path") {
      if (attributes.d === undefined) throw new Error("A drawing with a path that has no points cannot be read");
      const parts: Point[][] = [];
      for (const [, command = "", places] of attributes.d.matchAll(/([A-Z])([^A-Z]*)/g)) {
        if (command === "Z") continue;
        const [y = NaN, x = NaN] = numbers(places).reverse();
        if (command === "M") parts.push([]);
        parts.at(-1)?.push(shown(matrix, x, y));
      }
      (outline ? drawing.lines : drawing.shapes).push({ ...mark, parts });
    } else if (kind === "text") {
      const places = numbers(attributes.x), [x] = places, [y] = numbers(attributes.y);
      if (x === undefined || y === undefined) {
        blank = true;
        continue;
      }
      const { "font-size": size, "font-family": family, "font-weight": weight = "400" } = attributes;
      if (size === undefined || family === undefined) throw new Error(`A drawing with the text${list} cannot be read`);
      const font = `${weight} ${size}px "${family}"`;
      const here = [font, y, attributes.transform, named].join();
      const before = drawing.texts.at(-1);
      ruler.font = font;
      const text = withBlanks(content.replace(/&(\w+);/g, (written, name: string) => entities[name] ?? written), places);
      const blanks = (x - start - ruler.measureText(before?.text ?? "").width) / ruler.measureText(" ").width;
      const whole = Math.round(blanks);
      const scale = Math.hypot(matrix[0], matrix[1]);
      if (before !== undefined && here === line && Math.abs(blanks - whole) < 0.02 && (whole === 0 || (blank && whole > 0))) {
        before.text += " ".repeat(whole) + text;
        before.width = ruler.measureText(before.text).width * scale;
      } else {
        drawing.texts.push({
          ...mark, text, at: shown(matrix, x, y), upwards: matrix[1] < 0, bold: attributes["font-weight"] !== undefined,
          width: ruler.measureText(text).width * scale,
        });
        [line, start] = [here, x];
      }
      blank = false;
    } else throw new Error(`A drawing with a ${kind} cannot be read`);
  }
  return drawing;
}

/** A canvas to draw on, and to read. */
export interface PlotCanvas {
  /** Its context, for the code under test. */
  ctx: CanvasRenderingContext2D;
  /** Take what was drawn since it was last read; a transform that was in force ends with it. */
  drawn: () => Drawing;
}

/**
 * Take what a canvas shows, and leave it empty.
 *
 * @param canvas - The canvas.
 * @returns What was on it.
 */
function take(canvas: SvgCanvas): Drawing {
  return readDrawing(canvas.getContent().toString("utf8"));
}

/**
 * Make a canvas.
 *
 * @param width - Its width in pixels.
 * @param height - Its height in pixels.
 * @returns The canvas.
 */
export function plotCanvas(width: number, height: number): PlotCanvas {
  const canvas = createCanvas(width, height, SvgExportFlag.NoPrettyXML);
  // Its type lacks only drawFocusIfNeeded, which no plot calls.
  return { ctx: canvas.getContext("2d") as unknown as CanvasRenderingContext2D, drawn: () => take(canvas) };
}

/**
 * Give the canvases of a page without a browser something to draw with.
 *
 * @param page - The happy-dom window; its canvases have no context of their own.
 * @returns A reader that takes what an element shows.
 */
export function drawPageCanvases(page: PageWindow): (element: HTMLCanvasElement) => Drawing {
  const canvases = new WeakMap<object, SvgCanvas>();
  const adapter: Pick<ICanvasAdapter, "getContext"> = {
    getContext: ({ canvas }, kind) => {
      if (kind !== "2d") return null;
      const own = canvases.get(canvas) ?? createCanvas(canvas.width, canvas.height, SvgExportFlag.NoPrettyXML);
      canvases.set(canvas, own);
      // The plot sets the size of its element each time before it draws, which empties a canvas.
      own.width = canvas.width;
      own.height = canvas.height;
      // happy-dom's own type adds the PDF tags of node-canvas, which no plot draws.
      return own.getContext("2d") as unknown as ICanvasRenderingContext2D;
    },
  };
  page.happyDOM.settings.canvasAdapter = adapter as ICanvasAdapter;
  return (element) => {
    const own = canvases.get(element);
    if (own === undefined) throw new Error("Nothing asked this canvas for a context");
    return take(own);
  };
}

/**
 * Give a mounted plot a panel of this size and a canvas that draws.
 *
 * happy-dom lays nothing out, so the case says how large the panel is.
 *
 * @param canvas - The canvas of the plot.
 * @param page - The page.
 * @param width - The width of the panel in CSS pixels.
 * @param height - Its height.
 * @returns A reader that takes what the canvas shows.
 * @throws {Error} When the plot is not on the page.
 */
export function drawPlotPanel(
  canvas: HTMLCanvasElement | null | undefined, page: PageWindow, width: number, height: number,
): () => Drawing {
  const panel = canvas?.parentElement;
  if (!canvas || !panel) throw new Error("The plot is not on the page");
  panel.getBoundingClientRect = () => new page.DOMRect(0, 0, width, height);
  const read = drawPageCanvases(page);
  return () => read(canvas);
}

/**
 * Make a completed run with the states of a case, every field of the answer filled.
 *
 * @param states - Each state's samples; they are 0.1 ms apart.
 * @param changes - Fields the case sets itself.
 * @returns The run.
 */
export function completedRun(states: Record<string, number[]>, changes: Partial<SimulateResponse> = {}): SimulateResponse {
  const time = changes.time ?? (Object.values(states)[0] ?? []).map((_, i) => (i + 1) / 10);
  const spikes = changes.spikes ?? [];
  const run = { dt: 0.1, n_steps: time.length, spike_count: spikes.length };
  return {
    ...run, time, states, spikes, current_trace: time.map(() => 0), model_name: "LIF",
    stats: { rate_hz: 12, isi_mean_ms: null, isi_cv: null, isi_histogram: null },
    run_metadata: {
      ...run, sample_count: time.length, evidence_classification: "simulation", schema_version: "studio.simulation-run.v1",
      source: "model", status: "completed", state_variables: Object.keys(states),
      input_sha256: "1".repeat(64), result_sha256: "2".repeat(64),
    },
    ...changes,
  };
}
