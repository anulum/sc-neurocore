// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Source/config provenance header

/**
 * The views that draw more than one run at once, or one run against itself.
 *
 * Precision compares a float64 reference with a fixed-point candidate and the
 * error between them; compare puts two runs above one another; multi overlays
 * as many as were asked for. Each was a branch of one component's `draw`
 * callback and is a function here, so its geometry can be checked without a
 * browser.
 */

import { at } from "../arrayAt";
import type { CompareResponse, PrecisionResponse, SimulateResponse } from "../api/client";
import {
  drawAxes,
  drawLine,
  PLOT_AXIS as AXIS,
  PLOT_COLORS as COLORS,
} from "../simulationPlotCanvas";
import { formatReading, multiModelDriveNote, OWN_DEFAULTS_NOTE, runName } from "../plotAccessibility";
import { roomAround, type PlotFrame } from "./plotFrame";
import { PLOT_ROW, textRows, writeLegend, writeRows, type PlotText } from "./plotText";

/** The height a panel keeps before a sentence about it is left out, in CSS pixels. */
const LEAST_PANEL = 40;

/**
 * Keep an absent legacy measurement distinct from a measured non-crossing.
 *
 * @param step - First raw step above half a least significant bit.
 * @returns The plot label and the corresponding table value.
 */
export function stateDivergence(step: number | null | undefined): { label: string; cell: string } {
  if (step === undefined) return { label: "state divergence step not reported", cell: "not reported" };
  if (step === null) return { label: "state error never exceeds ½ LSB", cell: "none" };
  return { label: `state error first exceeds ½ LSB at step ${String(step)}`, cell: String(step) };
}

/**
 * Keep small errors visible even when four decimal places would show zero.
 *
 * @param value - An absolute or root mean square error.
 * @returns A compact measurement for the legend.
 */
function errorReading(value: number): string {
  return value > 0 && value < 0.0001 ? formatReading(value) : value.toFixed(4);
}

/**
 * Draw the float64 reference, the fixed-point candidate, and their error.
 *
 * Two panels: the traces above, the absolute error below. Each result is drawn
 * on its own display sample times, because the two runs' projections are
 * chosen independently and plotting one on the other's clock would shift it.
 *
 * @param ctx - The context to draw into.
 * @param frame - Where the view may draw.
 * @param precResult - The comparison to draw.
 */
export function drawPrecisionView(ctx: CanvasRenderingContext2D, frame: PlotFrame, precResult: PrecisionResponse): void {
  const variable = precResult.error.variable;
  const float_v = precResult.float_result.states[variable] ?? [];
  const fixed_v = precResult.fixed_result.states[variable] ?? [];
  const time_f = precResult.float_result.time;
  const time_x = precResult.fixed_result.time;
  const tMin = time_f[0] ?? 0;
  const tMax = time_f[time_f.length - 1] ?? tMin + 1;
  let vMin = Math.min(...float_v, ...fixed_v);
  let vMax = Math.max(...float_v, ...fixed_v);
  [vMin, vMax] = roomAround(vMin, vMax, 0.05);
  const qLabel = precResult.arithmetic?.q_format ?? precResult.encoding?.q_format ?? "fixed-point";
  const arithmeticLabel = precResult.arithmetic
    ? `bit-true ${qLabel} kernel (${precResult.arithmetic.overflow}, ${precResult.arithmetic.rounding})`
    : qLabel;
  const { top } = writeLegend(ctx, frame, [{ text: "float64", colour: "#4fc3f7" }, { text: arithmeticLabel, colour: "#ff5252" }]);

  const paramError = precResult.comparison?.parameter_quantisation.variables[variable];
  const events = precResult.comparison?.bit_true.events;
  const said: PlotText[] = [{
    colour: "#ffb74d",
    text: `|float64 − bit-true| (max=${errorReading(precResult.error.max_error)}, rms=${errorReading(precResult.error.rms_error)}, `
      + `${stateDivergence(precResult.error.first_divergence_step).label})`,
  }];
  if (paramError) {
    said.push({
      colour: "#b39ddb",
      text: `|float64 − quantised-parameter float64| (max=${errorReading(paramError.max_abs_error)}, rms=${errorReading(paramError.rms_error)})`,
    });
  }
  if (events) {
    said.push({
      colour: AXIS,
      text: events.identical
        ? `spikes identical (${String(events.reference_count)})`
        : `spikes differ: float64 ${String(events.reference_count)}, bit-true ${String(events.candidate_count)}, first at #${String(events.first_divergence?.index ?? "?")}`,
    });
  }
  // Between the panels stand the numbers of the upper one and what is said about the error; each panel keeps a height.
  const room = frame.height - frame.bottom - top - 18;
  const rows = textRows(ctx, said, frame.plotWidth, room - 2 * LEAST_PANEL);
  const ph = (room - rows.length * PLOT_ROW) / 2;

  drawAxes(ctx, frame.left, top, frame.plotWidth, ph, tMin, tMax, vMin, vMax);
  drawLine(ctx, frame.left, top, frame.plotWidth, ph, time_f, float_v, tMin, tMax, vMin, vMax, "#4fc3f7", 1.2);
  // Each result is drawn on its own display sample times: the projections
  // of the two runs are chosen independently.
  drawLine(ctx, frame.left, top, frame.plotWidth, ph, time_x, fixed_v, tMin, tMax, vMin, vMax, "#ff5252", 1.2);

  // Error trace at the float result's display samples (the raw error stays in error.trace).
  const errorSeries = precResult.error.display ?? precResult.error.trace;
  const errY = writeRows(ctx, { ...frame, top: top + ph + 18 }, rows).top;
  const errMax = Math.max(...errorSeries, paramError?.max_abs_error ?? 0) || 0.001;
  drawAxes(ctx, frame.left, errY, frame.plotWidth, ph, tMin, tMax, 0, errMax * 1.1, { x: "time (ms)" });
  if (paramError?.display.length === time_f.length) {
    drawLine(ctx, frame.left, errY, frame.plotWidth, ph, time_f, paramError.display, tMin, tMax, 0, errMax * 1.1, "#b39ddb", 1.0);
  }
  if (errorSeries.length === time_f.length) {
    drawLine(ctx, frame.left, errY, frame.plotWidth, ph, time_f, errorSeries, tMin, tMax, 0, errMax * 1.1, "#ffb74d", 1.5);
  }
}

/**
 * Draw two runs in stacked panels, each on its own scale.
 *
 * Each panel is scaled to its own run rather than to a shared range, because
 * the comparison being made is of shape, and a shared scale would flatten
 * whichever run has the smaller excursion.
 *
 * @param ctx - The context to draw into.
 * @param frame - Where the view may draw.
 * @param compareResult - The two runs to draw.
 */
export function drawCompareView(ctx: CanvasRenderingContext2D, frame: PlotFrame, compareResult: CompareResponse): void {
  // Above each panel stands which run it is, and below the upper one its numbers: each run has its own time.
  const gap = 18;
  const ph = (frame.height - frame.top - frame.bottom - gap) / 2 - PLOT_ROW;
  for (const [idx, label, res] of [[0, "A", compareResult.a], [1, "B", compareResult.b]] as const) {
    const v0 = Object.keys(res.states)[0];
    const data = v0 === undefined ? [] : res.states[v0] ?? [];
    const tm = res.time;
    let yMin = Math.min(...data), yMax = Math.max(...data);
    [yMin, yMax] = roomAround(yMin, yMax, 0.05);
    const tStart = tm[0] ?? 0;
    const tEnd = tm[tm.length - 1] ?? tStart + 1;
    const colour = at(COLORS as readonly string[], idx);
    // A custom system has no model name, or an empty one.
    const name = res.model_name === undefined || res.model_name === "" ? "custom" : res.model_name;
    const { top: yOff } = writeRows(ctx, { ...frame, top: frame.top + idx * (PLOT_ROW + ph + gap) }, [{ text: `${label}: ${name} (${String(res.stats.rate_hz)} Hz)`, colour }]);
    drawAxes(ctx, frame.left, yOff, frame.plotWidth, ph, tStart, tEnd, yMin, yMax, idx === 1 ? { x: "time (ms)" } : {});
    drawLine(ctx, frame.left, yOff, frame.plotWidth, ph, tm, data, tStart, tEnd, yMin, yMax, colour, 1.2);
  }
}

/**
 * Overlay several runs on one shared scale, with a legend.
 *
 * Here the scale *is* shared, and deliberately: the point of the overlay is to
 * compare magnitudes across models, which per-run scaling would destroy. Each
 * legend entry names the state drawn, because the first state of one model
 * need not be the quantity another model calls first; notes under the legend
 * says which drive the runs had, since one current is a different stimulus in
 * each model's own units.
 *
 * @param ctx - The context to draw into.
 * @param frame - Where the view may draw.
 * @param multiResults - The runs to overlay, in the order to draw them.
 */
export function drawMultiModelView(ctx: CanvasRenderingContext2D, frame: PlotFrame, multiResults: SimulateResponse[]): void {
  if (multiResults.length === 0) return;
  const colourOf = (i: number): string => at(COLORS as readonly string[], i % COLORS.length);
  const legend = writeLegend(ctx, frame, multiResults.map((r, i) => {
    const variable = Object.keys(r.states)[0] ?? "no state";
    return { text: `${runName(r, i)} · ${variable} (${formatReading(r.stats.rate_hz)} Hz)`, colour: colourOf(i) };
  }));
  const drive = multiModelDriveNote(multiResults);
  const notes = drive === null ? [OWN_DEFAULTS_NOTE] : [drive, OWN_DEFAULTS_NOTE];
  const { top } = writeRows(ctx, legend, textRows(ctx, notes.map((text) => ({ text, colour: AXIS })), frame.plotWidth,
    frame.height - frame.bottom - legend.top - LEAST_PANEL));
  const ph = frame.height - top - frame.bottom;

  let tMin = Infinity, tMax = -Infinity, vMin = Infinity, vMax = -Infinity;
  for (const r of multiResults) {
    const start = r.time[0];
    const end = r.time[r.time.length - 1];
    if (start !== undefined && start < tMin) tMin = start;
    if (end !== undefined && end > tMax) tMax = end;
    const v0 = Object.keys(r.states)[0];
    for (const v of (v0 === undefined ? [] : r.states[v0] ?? [])) {
      if (isFinite(v)) { if (v < vMin) vMin = v; if (v > vMax) vMax = v; }
    }
  }
  [vMin, vMax] = roomAround(vMin, vMax, 0.06);
  drawAxes(ctx, frame.left, top, frame.plotWidth, ph, tMin, tMax, vMin, vMax, { x: "time (ms)" });
  multiResults.forEach((r, i) => {
    const v0 = Object.keys(r.states)[0];
    const trace = v0 === undefined ? [] : r.states[v0] ?? [];
    drawLine(ctx, frame.left, top, frame.plotWidth, ph, r.time, trace, tMin, tMax, vMin, vMax, colourOf(i), 1.5);
  });
}
