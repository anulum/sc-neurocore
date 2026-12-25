// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio simulation export builders
import { stringifyStudioJson } from "./studioJson";

/**
 * Turning a run into something a reader can keep.
 *
 * Three formats, and a plan in front of each. The plan exists because two of
 * them can be unavailable — an SVG needs a trace with samples in it, and the
 * PNG path needs a canvas the browser will hand over — and a button that
 * silently does nothing is worse than one that says why it cannot.
 *
 * Filenames are built from the model's name, which is user text: it is
 * restricted to a safe set and falls back rather than being trusted, because
 * this string becomes a path on the reader's disk.
 */

import type { SimulateResponse } from "./api/client";
import type { ReplayPack } from "./api/types";
import { downloadBrowserArtefact } from "./browserArtefactDownload";
import { downloadCanvasPng } from "./browserCanvasExport";
import { fullDriveTrace, fullSampleTimes, fullStateNames, fullStateTrace, fullTraceUnavailableReason } from "./simulationRaw";
import { at } from "./arrayAt";
import { roomAround } from "./plots/plotFrame";
import { PLOT_AXIS } from "./simulationPlotCanvas";

/** The trace colours an exported SVG uses, in order. */
const SVG_COLORS = ["#4fc3f7", "#81c784", "#ffb74d", "#e57373", "#ce93d8"] as const;

/** How far a mark of a spike reaches down from the upper edge of the plot. */
const SVG_MARK_LENGTH = 8;

/** The side of the square that shows a trace of a single sample, which has no line. */
const SVG_SAMPLE_SIDE = 4;

/** The gridlines of an exported SVG divide its vertical axis into so many equal parts. */
const SVG_AXIS_PARTS = 4;

/** The most characters a number of the vertical axis has, so that it fits in front of it. */
const SVG_NUMBER_ROOM = 10;

/** Which format a run is being exported to. */
export type SimulationExportKind = "csv" | "json" | "svg";

/** How an exported file reaches the reader's disk. */
export type SimulationExportDownloader = (payload: Blob, filename: string) => void;

/** The PNG path, which the caller supplies because it needs a live canvas. */
export type SimulationExportCanvasFallback = () => boolean;

/** One export: its bytes and the filename to offer it under. */
export interface SimulationExportArtefact {
  blob: Blob;
  filename: string;
}

/** An export that can proceed. */
export interface SimulationExportReadyPlan {
  available: true;
  artefact: SimulationExportArtefact;
  writeArtefact: (downloader?: SimulationExportDownloader) => void;
}

/** An export that cannot, and why. */
export interface SimulationExportUnavailablePlan {
  available: false;
  reason?: string;
  runFallback: (fallback?: SimulationExportCanvasFallback) => boolean;
}

/** An export that can proceed, or a refusal that says why not. */
export type SimulationExportPlan = SimulationExportReadyPlan | SimulationExportUnavailablePlan;

/**
 * A filename stem from a model's name, safe to write to disk.
 *
 * This string becomes a path, and the model name is user text. Anything
 * outside a conservative set is replaced, and a name that reduces to
 * nothing falls back rather than producing a dotfile or an empty name.
 *
 * @param modelName - The model's name, if there is one.
 * @param fallback - The stem to use when the name yields none.
 * @returns A stem safe to use in a filename.
 */
function safeSimulationStem(modelName: string | undefined, fallback: string): string {
  // `||` and not `??`: a name that is only whitespace trims to the empty
  // string, which is not a filename.
  // eslint-disable-next-line @typescript-eslint/prefer-nullish-coalescing
  const rawName = modelName?.trim() || fallback;
  const safeName = rawName.replace(/[^A-Za-z0-9._-]+/g, "_").replace(/^_+|_+$/g, "");
  return safeName.length > 0 ? safeName : fallback;
}

/**
 * Escape text for an SVG text node.
 *
 * @param value - The text.
 * @returns The text with SVG's special characters escaped.
 */
export function escapeSvgText(value: string): string {
  return value
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");
}

/**
 * The filename a JSON export is offered under.
 *
 * @param result - The run.
 * @returns The filename.
 */
export function simulationJsonFilename(result: SimulateResponse): string {
  return `simulation_${safeSimulationStem(result.model_name, "custom")}.json`;
}

/**
 * The filename a CSV export is offered under.
 *
 * @param result - The run.
 * @returns The filename.
 */
export function simulationCsvFilename(result: SimulateResponse): string {
  return `simulation_${safeSimulationStem(result.model_name, "custom")}.csv`;
}

/**
 * The filename an SVG export is offered under.
 *
 * @param result - The run.
 * @returns The filename.
 */
export function simulationSvgFilename(result: SimulateResponse): string {
  return `sc_neurocore_${safeSimulationStem(result.model_name, "custom")}.svg`;
}

/**
 * A run as JSON bytes.
 *
 * @param result - The run.
 * @returns The blob.
 */
export function simulationJsonBlob(result: SimulateResponse): Blob {
  return new Blob([stringifyStudioJson(result, 2)], { type: "application/json" });
}

/**
 * A run as a named JSON file.
 *
 * @param result - The run.
 * @returns The artefact.
 */
export function simulationJsonExport(result: SimulateResponse): SimulationExportArtefact {
  return {
    blob: simulationJsonBlob(result),
    filename: simulationJsonFilename(result),
  };
}

/**
 * A run as CSV: one row per sample, one column per state variable.
 *
 * @param result - The run.
 * @returns The CSV text.
 */
export function simulationCsvText(result: SimulateResponse): string {
  const reason = fullTraceUnavailableReason(result);
  if (reason !== null) throw new Error(`CSV export requires full-resolution traces. ${reason}`);
  // Export the full-resolution raw traces (post-step sample times); a legacy
  // result without raw custody exports the arrays it carries.
  const variables = fullStateNames(result);
  const traces = variables.map((variable) => fullStateTrace(result, variable));
  const drive = fullDriveTrace(result);
  const times = fullSampleTimes(result);
  const stateHeaders = variables.map((name) => {
    // Keep the two reserved roles distinct from authored state names.
    const label = /^(?:time$|current$|state:)/i.test(name) ? `state:${name}` : name;
    return /[",\r\n]/.test(label) ? `"${label.replaceAll('"', '""')}"` : label;
  });
  const header = ["time", ...stateHeaders, "current"].join(",");
  const rows = times.map((time, index) => {
    const values = traces.map((trace) => trace?.[index] ?? "");
    return [
      time,
      ...values,
      drive[index] ?? "",
    ].join(",");
  });
  return [header, ...rows].join("\n");
}

/**
 * A run as CSV bytes.
 *
 * @param result - The run.
 * @returns The blob.
 */
export function simulationCsvBlob(result: SimulateResponse): Blob {
  return new Blob([simulationCsvText(result)], { type: "text/csv" });
}

/**
 * A run as a named CSV file.
 *
 * @param result - The run.
 * @returns The artefact.
 */
export function simulationCsvExport(result: SimulateResponse): SimulationExportArtefact {
  return {
    blob: simulationCsvBlob(result),
    filename: simulationCsvFilename(result),
  };
}

/**
 * Keep endpoints and the chronological extrema of 999 interior intervals.
 *
 * @param values - The displayed samples in time order.
 * @yields {number} Indices of at most 2,000 vertices.
 */
function* plotIndices(values: readonly number[]): Generator<number> {
  if (values.length <= 2000) {
    yield* values.keys();
    return;
  }
  yield 0;
  const interior = values.length - 2;
  let start = 1;
  for (let interval = 1; interval <= 999; interval++) {
    const end = 1 + Math.floor(interval * interior / 999);
    let low = start;
    let high = start;
    for (let i = start + 1; i < end; i++) {
      const sample = at(values, i);
      if (sample < at(values, low)) low = i;
      if (sample > at(values, high)) high = i;
    }
    yield Math.min(low, high);
    if (low !== high) yield Math.max(low, high);
    start = end;
  }
  yield values.length - 1;
}

/** An axis: what a value is multiplied by before two are subtracted, its lower end times that, and its length times that. */
interface SvgAxis { unit: number; low: number; span: number }

/**
 * Lay an axis between two values.
 *
 * Two finite numbers can be further apart than any number reaches; their halves cannot.
 *
 * @param low - The value at its beginning.
 * @param high - The value at its end.
 * @returns The axis; between two equal values it has the length one.
 */
function svgAxis(low: number, high: number): SvgAxis {
  const unit = Math.max(Math.abs(low), Math.abs(high)) > Number.MAX_VALUE / 2 ? 0.5 : 1;
  return { unit, low: low * unit, span: high * unit - low * unit || 1 };
}

/**
 * Find a value on an axis.
 *
 * @param axis - The axis.
 * @param value - The value.
 * @returns Its place, from 0 at the beginning to 1 at the end.
 */
function placeOn(axis: SvgAxis, value: number): number {
  return (value * axis.unit - axis.low) / axis.span;
}

/**
 * Number the gridlines of the vertical axis.
 *
 * Each number has the decimal places that tell it from its neighbours, as far as they fit in front of the axis. Very
 * large and very small ones are written with a power of ten.
 *
 * @param low - The value at the lower end.
 * @param high - The value at the upper end, above the lower one.
 * @returns The numbers, from the lower end to the upper one.
 */
function axisNumbers(low: number, high: number): string[] {
  const decade = (value: number): number => Number(value.toExponential(0).split("e")[1]);
  const axis = svgAxis(low, high);
  const step = axis.span / SVG_AXIS_PARTS / axis.unit;
  const values = Array.from({ length: SVG_AXIS_PARTS + 1 }, (_, i) => {
    // The end is given: a sum that is rounded up beside the greatest number would have no end.
    const value = i === SVG_AXIS_PARTS ? high : (axis.low + axis.span * (i / SVG_AXIS_PARTS)) / axis.unit;
    // What rounding leaves of a zero is not a number of its own.
    return Math.abs(value) < step * 1e-9 ? 0 : value;
  });
  const greatest = Math.max(Math.abs(low), Math.abs(high));
  const plain = greatest >= 1e-3 && greatest < 1e6;
  const write = (digits: number): string[] => values.map((value) => {
    if (!plain) return value === 0 ? "0" : value.toExponential(digits);
    const text = value.toFixed(digits);
    // A small negative number that is written as a zero has no sign.
    return Number(text) === 0 ? text.replace("-", "") : text;
  });
  const wanted = plain ? 1 - decade(step) : decade(greatest) - decade(step) + 1;
  let digits = Math.min(SVG_NUMBER_ROOM, Math.max(1, wanted));
  while (digits > 1 && write(digits).some((text) => text.length > SVG_NUMBER_ROOM)) digits -= 1;
  return write(digits);
}

/**
 * Mark the spikes of a run along the upper edge of the plot.
 *
 * Every spike is marked at its time. Those that fall into the same column of the picture share the mark of the first
 * of them, because more could not be told apart; the caption then says how many spikes and how many marks there are.
 *
 * @param places - Where they are in the picture, from its left edge, in the order of their times.
 * @param top - The upper edge of the plot.
 * @returns The marks and the caption.
 */
function svgSpikes(places: readonly number[], top: number): { marks: string; caption: string } {
  const columns = new Map<number, number>();
  for (const x of places) {
    if (!columns.has(Math.floor(x))) columns.set(Math.floor(x), x);
  }
  const marks = Array.from(columns.values(), (x) =>
    `<line x1="${x.toFixed(1)}" y1="${top}" x2="${x.toFixed(1)}" y2="${top + SVG_MARK_LENGTH}" stroke="#ff5252" stroke-width="1.5"/>\n`);
  const spikes = places.length === 0 ? "no spikes" : places.length === 1 ? "1 spike" : `${places.length} spikes`;
  const shown = marks.length === 1 ? "1 mark" : `${marks.length} marks`;
  return { marks: marks.join(""), caption: marks.length === places.length ? spikes : `${spikes}, ${shown}` };
}

/**
 * Label the common physical unit only when every displayed trace declares it.
 *
 * @param result - The recorded simulation and its state definitions.
 * @returns Escaped axis text.
 */
function axisUnit(result: SimulateResponse): string {
  const units = new Map(result.state_layout?.variables.map(v => [v.name, v.unit.trim()]));
  const labels = new Set(Object.keys(result.states).map(name => units.get(name)));
  const [label] = labels;
  return labels.size === 1 && label ? escapeSvgText(label) : "State value";
}

/**
 * A run as a standalone SVG plot.
 *
 * Self-contained: it carries its own axes, colours and labels, so it opens
 * in anything without the Studio's stylesheet. It shows every spike and says
 * how many there are, and it scales every finite value.
 *
 * @param result - The run.
 * @returns The SVG document.
 */
export function simulationSvgText(result: SimulateResponse): string {
  const width = 800;
  const height = 400;
  const series = Object.entries(result.states);
  if (series.length === 0 || result.time.length === 0) {
    return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}"><rect width="100%" height="100%" fill="#0d1117"/><text x="50%" y="50%" text-anchor="middle" fill="#8b949e">No data</text></svg>`;
  }
  const extra = 14 * Math.floor((series.length - 1) / 6);
  const padding = { top: 20, right: 20, bottom: 40, left: 60 };
  const plotWidth = width - padding.left - padding.right;
  const plotHeight = height - padding.top - padding.bottom;
  let yMin = Infinity;
  let yMax = -Infinity;
  for (const [, values] of series) {
    for (const sample of values) {
      yMin = Math.min(yMin, sample);
      yMax = Math.max(yMax, sample);
    }
  }
  // A trace that never changes would lie under the horizontal axis.
  if (yMin === yMax) [yMin, yMax] = roomAround(yMin, yMax, 0.05);
  const xMin = at(result.time, 0);
  const xMax = at(result.time, result.time.length - 1);
  const across = svgAxis(xMin, xMax);
  const upwards = svgAxis(yMin, yMax);
  const toX = (time: number): number => padding.left + placeOn(across, time) * plotWidth;
  const toY = (value: number): number => padding.top + (1 - placeOn(upwards, value)) * plotHeight;

  let svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 ${-extra} ${width} ${height + extra}">\n`;
  svg += `<rect y="${-extra}" width="${width}" height="${height + extra}" fill="#0d1117"/>\n`;
  for (let index = 0; index <= SVG_AXIS_PARTS; index++) {
    const y = padding.top + (plotHeight * index) / SVG_AXIS_PARTS;
    svg += `<line x1="${padding.left}" y1="${y}" x2="${padding.left + plotWidth}" y2="${y}" stroke="#1a1f2a" stroke-width="0.5"/>\n`;
  }
  for (const [variableIndex, [, variableValues]] of series.entries()) {
    const points: string[] = [];
    for (const index of plotIndices(variableValues)) {
      points.push(
        `${toX(at(result.time, index)).toFixed(1)},${toY(at(variableValues, index)).toFixed(1)}`,
      );
    }
    const colour = at(SVG_COLORS, variableIndex % SVG_COLORS.length);
    svg += `<polyline points="${points.join(" ")}" fill="none" stroke="${colour}" stroke-width="1.5"/>\n`;
    if (variableValues.length === 1) {
      const [x, y] = [toX(at(result.time, 0)), toY(at(variableValues, 0))].map((middle) => (middle - SVG_SAMPLE_SIDE / 2).toFixed(1));
      svg += `<rect x="${x}" y="${y}" width="${SVG_SAMPLE_SIDE}" height="${SVG_SAMPLE_SIDE}" fill="${colour}"/>\n`;
    }
  }
  // Current runs retain event times even when their full state arrays are omitted.
  // Older saved results carry the indices and times of their original series.
  const spikeTimes = result.raw?.spike_times_ms ?? result.spikes.map(index => result.time[index] ?? index * result.dt);
  const { marks, caption } = svgSpikes(spikeTimes.map(toX), padding.top);
  svg += marks;
  svg += `<line x1="${padding.left}" y1="${padding.top}" x2="${padding.left}" y2="${padding.top + plotHeight}" stroke="${PLOT_AXIS}"/>\n`;
  svg += `<line x1="${padding.left}" y1="${padding.top + plotHeight}" x2="${padding.left + plotWidth}" y2="${padding.top + plotHeight}" stroke="${PLOT_AXIS}"/>\n`;
  svg += `<text x="${padding.left + plotWidth / 2}" y="${height - 5}" text-anchor="middle" fill="#8b949e" font-size="11" font-family="sans-serif">time (ms)</text>\n`;
  svg += `<text x="${width - padding.right}" y="${height - 5}" text-anchor="end" fill="#8b949e" font-size="9" font-family="monospace">${caption}</text>\n`;
  svg += `<text x="12" y="${padding.top + plotHeight / 2}" text-anchor="middle" fill="#8b949e" font-size="11" font-family="sans-serif" transform="rotate(-90,12,${padding.top + plotHeight / 2})">${axisUnit(result)}</text>\n`;
  for (const [index, number] of axisNumbers(yMin, yMax).entries()) {
    const y = padding.top + plotHeight * (1 - index / SVG_AXIS_PARTS);
    svg += `<text x="${padding.left - 5}" y="${y + 3}" text-anchor="end" fill="#8b949e" font-size="9" font-family="monospace">${number}</text>\n`;
  }
  for (const [variableIndex, [variable]] of series.entries()) {
    const x = padding.left + (variableIndex % 6) * 90;
    const y = 10 - extra + Math.floor(variableIndex / 6) * 14;
    const stroke = at(SVG_COLORS as readonly string[], variableIndex % SVG_COLORS.length);
    svg += `<line x1="${x}" y1="${y}" x2="${x + 15}" y2="${y}" stroke="${stroke}" stroke-width="2"/><text x="${x + 18}" y="${y + 3}" fill="#8b949e" font-size="10">${escapeSvgText(variable)}</text>\n`;
  }
  if (result.model_name) {
    svg += `<text x="${width - padding.right}" y="13" text-anchor="end" fill="${PLOT_AXIS}" font-size="9" font-family="monospace">${escapeSvgText(result.model_name)}</text>\n`;
  }
  svg += `</svg>`;
  return svg;
}

/**
 * A run as SVG bytes.
 *
 * @param result - The run.
 * @returns The blob.
 */
export function simulationSvgBlob(result: SimulateResponse): Blob {
  return new Blob([simulationSvgText(result)], { type: "image/svg+xml" });
}

/**
 * A run as a named SVG file.
 *
 * @param result - The run.
 * @returns The artefact.
 */
export function simulationSvgExport(result: SimulateResponse): SimulationExportArtefact {
  return {
    blob: simulationSvgBlob(result),
    filename: simulationSvgFilename(result),
  };
}

/**
 * The filename a replay pack is offered under.
 *
 * Named with the experiment's identity digest, so two packs from the same
 * model but different experiments cannot overwrite one another.
 *
 * @param pack - The sealed pack.
 * @returns The filename.
 */
export function replayPackFilename(pack: ReplayPack): string {
  const name =
    typeof pack.request.name === "string"
      ? pack.request.name
      : pack.source === "ode"
        ? "equations"
        : "custom";
  return `replay_${safeSimulationStem(name, "custom")}_${pack.experiment_identity_sha256.slice(0, 12)}.json`;
}

/**
 * A sealed replay pack as bytes.
 *
 * @param pack - The pack.
 * @returns The blob.
 */
export function replayPackBlob(pack: ReplayPack): Blob {
  return new Blob([stringifyStudioJson(pack, 2)], { type: "application/json" });
}

/**
 * A saved replay pack: the experiment, its identity digest and the complete
 * expectation another installation compares against. The filename carries the
 * identity digest so two packs of the same model but different experiments do
 * not overwrite each other.
 *
 * @param pack - The sealed pack.
 * @returns The artefact.
 */
export function replayPackExport(pack: ReplayPack): SimulationExportArtefact {
  return { blob: replayPackBlob(pack), filename: replayPackFilename(pack) };
}

/**
 * The artefact for one export format.
 *
 * @param kind - The format.
 * @param result - The run.
 * @returns The artefact.
 */
export function simulationExportArtefact(
  kind: SimulationExportKind,
  result: SimulateResponse,
): SimulationExportArtefact {
  if (kind === "json") {
    return simulationJsonExport(result);
  }
  if (kind === "csv") {
    return simulationCsvExport(result);
  }
  return simulationSvgExport(result);
}

/**
 * Decide whether a run can be exported in one format.
 *
 * @param kind - The format.
 * @param result - The run, if there is one.
 * @returns A plan that can proceed, or a refusal that says why not.
 */
export function simulationExportPlan(
  kind: SimulationExportKind,
  result: SimulateResponse | null,
): SimulationExportPlan {
  if (result === null) {
    return {
      available: false,
      runFallback: (fallback = kind === "svg" ? downloadCanvasPng : undefined) =>
        fallback?.() ?? false,
    };
  }
  const reason = fullTraceUnavailableReason(result);
  if (kind === "csv" && reason !== null) {
    return {
      available: false,
      reason: `CSV export requires full-resolution traces. ${reason}`,
      runFallback: () => false,
    };
  }
  const artefact = simulationExportArtefact(kind, result);
  return {
    available: true,
    artefact,
    writeArtefact: (downloader = downloadBrowserArtefact) => {
      downloader(artefact.blob, artefact.filename);
    },
  };
}
