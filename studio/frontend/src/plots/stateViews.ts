// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — State-space, characterisation and network views

/**
 * The views that draw state space, a model's character, or a whole network.
 *
 * These three share nothing with each other beyond being the views that are
 * not a series against time. Each was a branch of one component's `draw`
 * callback and is a function here.
 */

import { countText } from "../countText";
import { at } from "../arrayAt";
import type {
  CharacterizeResponse,
  NetworkResult,
  NullclineResponse,
  SimulateResponse,
} from "../api/client";
import {
  characterisationCurrentUnit,
  characterisationDomain,
  characterisationRanking,
  characterisationSamples,
  characterisationSegments,
  characterisationSensitivity,
  characterisationThreshold,
} from "../characterisationPresentation";
import {
  drawAxes,
  drawLine,
  PLOT_AXIS as AXIS,
  PLOT_BORDER as BORDER,
  PLOT_PANEL_BG as PANEL_BG,
  VERTICAL_AXIS_WIDTH,
} from "../simulationPlotCanvas";
import { formatReading } from "../plotAccessibility";
import { PHASE_ROOM, roomAround, type PlotFrame } from "./plotFrame";
import { PLOT_ROW, textRows, writeLegend, writeRows, type PlotText } from "./plotText";

/**
 * Resolve paired samples in the coordinate order used by the field solver.
 *
 * @param result - Trace shown by the workbench.
 * @param field - Matching solver response, if available.
 * @returns Axes and aligned samples, or null for an incomplete pair.
 */
export function phaseAxes(result: SimulateResponse, field: NullclineResponse | null): {
  vars: string[]; xData: number[]; yData: number[];
} | null {
  const vars = field?.var_names ?? Object.keys(result.states);
  if (vars.length < 2) return null;
  const xData = result.states[at(vars, 0)];
  const yData = result.states[at(vars, 1)];
  if (!xData?.length || xData.length !== yData?.length) return null;
  return { vars, xData, yData };
}

/**
 * Explain gaps in both the visual and spoken contour legend.
 *
 * @param field - Solver response including the optional domain verdict.
 * @returns Domain warning or an empty string when no gaps are reported.
 */
function phaseDomainWarning(field: NullclineResponse): string {
  const domain = field.domain;
  if (!domain || domain.status === "complete") return "";
  const fractions = Object.entries(domain.invalid_fraction)
    .map(([name, fraction]) => `${name} ${(fraction * 100).toFixed(0)}%`)
    .join(", ");
  return domain.status === "empty"
    ? `field undefined on the whole grid (${fractions} invalid)`
    : `partial domain: ${fractions} of samples invalid, no contour there`;
}

/**
 * Say what the nullclines do not share with the run they are drawn over.
 *
 * The solver takes one current, zero under a drive that changes, and holds
 * every variable beyond the two drawn at one value. The run keeps to neither.
 *
 * @param result - The run.
 * @param field - Its nullclines, or `null` for none.
 * @returns The remarks; none when the nullclines are those of the whole run.
 */
export function phaseRemarks(result: SimulateResponse, field: NullclineResponse | null): string[] {
  if (field === null) return [];
  const remarks: string[] = [];
  const { current, held = {} } = field;
  const drive = result.current_trace;
  if (current !== undefined && drive.some((value) => value !== current)) {
    const [low, high] = [Math.min, Math.max].map((edge) => formatReading(drive.reduce((a, b) => edge(a, b))));
    remarks.push(`nullclines for a current of ${formatReading(current)}, the drive ran from ${low} to ${high}`);
  }
  const plane = Object.entries(held).map(([name, value]) => `${name} = ${formatReading(value)}`);
  if (plane.length > 0) remarks.push(`nullclines in the plane ${plane.join(", ")}`);
  // Invalid part of the field (domain errors, overflow, non-finite values): not zero.
  const gaps = phaseDomainWarning(field);
  if (gaps !== "") remarks.push(gaps);
  return remarks;
}

/**
 * Draw the trajectory in state space, over the nullclines if there are any.
 *
 * The trajectory fades from its start to its end, so a closed orbit can be
 * told from a spiral. The solver names a cell of its grid by the lowest corner
 * when a component changes its sign in it, and the nullcline passes somewhere
 * through that cell. The whole cell is filled: the grid looks as coarse as it
 * is, and nothing is drawn beside the place where it was found, or where the
 * component could not be evaluated.
 *
 * @param ctx - The context to draw into.
 * @param frame - Where the view may draw.
 * @param result - The run whose state to draw.
 * @param nullclineResult - The nullclines to overlay, or `null` for none.
 */
export function drawPhasePortraitView(ctx: CanvasRenderingContext2D,
  frame: PlotFrame,
  result: SimulateResponse,
  nullclineResult: NullclineResponse | null,): void {
  const axes = phaseAxes(result, nullclineResult);
  if (!axes) return;
  const { vars, xData, yData } = axes;
  const legend = writeLegend(ctx, frame, nullclineResult === null ? [] : [
    { text: `d${at(vars, 0)}/dt=0`, colour: "#ff5252" }, { text: `d${at(vars, 1)}/dt=0`, colour: "#81c784" },
  ]);
  const remarks = phaseRemarks(result, nullclineResult).map((text) => ({ text, colour: "#ffb74d" }));
  const { top } = writeRows(ctx, legend, textRows(ctx, remarks, frame.plotWidth));
  const ph = frame.height - top - frame.bottom;
  let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;
  for (const value of xData) {
    xMin = Math.min(xMin, value);
    xMax = Math.max(xMax, value);
  }
  for (const value of yData) {
    yMin = Math.min(yMin, value);
    yMax = Math.max(yMax, value);
  }
  [xMin, xMax] = roomAround(xMin, xMax, PHASE_ROOM);
  [yMin, yMax] = roomAround(yMin, yMax, PHASE_ROOM);

  drawAxes(ctx, frame.left, top, frame.plotWidth, ph, xMin, xMax, yMin, yMax, { x: at(vars, 0), y: at(vars, 1) });
  if (nullclineResult !== null) {
    const { grid } = nullclineResult;
    const [across, up] = grid === undefined ? [0, 0] : [at(grid.x, 1) - at(grid.x, 0), at(grid.y, 1) - at(grid.y, 0)];
    const toX = (value: number) => frame.left + ((value - xMin) / (xMax - xMin)) * frame.plotWidth;
    const toY = (value: number) => top + ph - ((value - yMin) / (yMax - yMin)) * ph;
    for (const [{ points }, colour] of [[nullclineResult.nullcline_0, "#ff5252"], [nullclineResult.nullcline_1, "#81c784"]] as const) {
      ctx.fillStyle = colour;
      for (const point of points) {
        const [left, right] = [toX(at(point, 0)), toX(at(point, 0) + across)], [bottom, above] = [toY(at(point, 1)), toY(at(point, 1) + up)];
        // Two pixels at least, so that a cell of a fine grid and an answer without its grid can be seen.
        const [halfWidth, halfHeight] = [Math.max(2, right - left) / 2, Math.max(2, bottom - above) / 2];
        const [x0, x1] = [Math.max(frame.left, (left + right) / 2 - halfWidth), Math.min(frame.left + frame.plotWidth, (left + right) / 2 + halfWidth)];
        const [y0, y1] = [Math.max(top, (above + bottom) / 2 - halfHeight), Math.min(top + ph, (above + bottom) / 2 + halfHeight)];
        if (x1 > x0 && y1 > y0) ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
      }
    }
  }
  // Draw trajectory with fading colour
  for (let i = 1; i < xData.length; i++) {
    const alpha = 0.15 + 0.85 * (i / xData.length);
    ctx.strokeStyle = `rgba(79, 195, 247, ${alpha})`;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(
      frame.left + ((at(xData, i - 1) - xMin) / (xMax - xMin)) * frame.plotWidth,
      top + ph - ((at(yData, i - 1) - yMin) / (yMax - yMin)) * ph
    );
    ctx.lineTo(
      frame.left + ((at(xData, i) - xMin) / (xMax - xMin)) * frame.plotWidth,
      top + ph - ((at(yData, i) - yMin) / (yMax - yMin)) * ph
    );
    ctx.stroke();
  }
  // Start and end markers
  const sx = frame.left + ((at(xData, 0) - xMin) / (xMax - xMin)) * frame.plotWidth;
  const sy = top + ph - ((at(yData, 0) - yMin) / (yMax - yMin)) * ph;
  ctx.fillStyle = "#81c784";
  ctx.beginPath(); ctx.arc(sx, sy, 4, 0, Math.PI * 2); ctx.fill();
}

/** How many parameters the picture of a characterisation names. */
const NAMED_PARAMETERS = 5;

/**
 * Draw a model's character: its state ranges and the parameters that change
 * its rate the most, beside its f-I curve.
 *
 * @param ctx - The context to draw into.
 * @param frame - Where the view may draw.
 * @param charResult - The characterisation to draw.
 */
export function drawCharacterizeView(ctx: CanvasRenderingContext2D, frame: PlotFrame, charResult: CharacterizeResponse): void {
  const samples = characterisationSamples(charResult);
  const [blue, light, grey] = ["#4fc3f7", "#e6edf3", "#8b949e"];
  const plain = (text: string, colour = light): PlotText => ({ text, colour });
  const heading = (text: string): PlotText => ({ text, colour: blue, heading: true });
  const { max_rate: maxRate, stats } = charResult;
  const tried = characterisationRanking(charResult.sensitivity ?? []), untried = charResult.sensitivity_untried ?? [];
  const texts = [
    heading("Model Characterisation"),
    plain(`Pattern: ${charResult.pattern.description}`),
    plain(`Sampled onset: ${characterisationThreshold(charResult)}`),
    plain(`Max recorded rate: ${maxRate === null ? "unavailable" : `${formatReading(maxRate)} Hz`}`),
    plain(`Spikes: ${String(charResult.spike_count)}`),
    ...(stats.isi_mean_ms !== null ? [plain(`ISI: ${formatReading(stats.isi_mean_ms)} ms (CV=${String(stats.isi_cv)})`)] : []),
    plain(""),
    heading("State Variable Ranges"),
    ...Object.entries(charResult.state_ranges).map(([name, { min, max, mean }]) =>
      plain(`${name}: [${String(min)}, ${String(max)}] mean=${String(mean)}`, grey)),
    plain(""),
    heading("Parameter sensitivity"),
    ...tried.slice(0, NAMED_PARAMETERS).map((row) => plain(`${row.param}: ${characterisationSensitivity(row)}`, grey)),
    ...(tried.length > NAMED_PARAMETERS
      ? [plain(`the first ${String(NAMED_PARAMETERS)} of ${String(tried.length)} tried; all are in the data table`, grey)] : []),
    ...(untried.length > 0 ? [plain(`not tried: ${countText(untried.length, "more parameter")}; the data table names them`, grey)] : []),
  ];
  // The text stands left of the curve and the numbers of its axis, or above them where the plot is too narrow for both.
  const beside = frame.plotWidth >= 560;
  const height = frame.height - frame.top - frame.bottom;
  const column = beside
    ? { ...frame, left: 12, plotWidth: frame.left + frame.plotWidth / 2 - VERTICAL_AXIS_WIDTH - 12 }
    : { ...frame, left: 12, plotWidth: frame.left + frame.plotWidth - 12 };
  const room = beside ? frame.height - frame.top : height / 2;
  const whole = textRows(ctx, texts, column.plotWidth);
  const text = writeRows(ctx, column, whole.length * PLOT_ROW <= room ? whole
    : [...textRows(ctx, texts, column.plotWidth, room - PLOT_ROW), plain("The rest is in the data table.", grey)]);

  // f-I curve
  const curve = beside
    ? { ...frame, left: frame.left + frame.plotWidth / 2, plotWidth: frame.plotWidth / 2 } : { ...frame, top: text.top + 4 };
  const title = [plain(`f-I curve, rate (Hz) · ${characterisationDomain(samples)}`, blue)];
  const { top: fiY } = writeRows(ctx, curve, textRows(ctx, title, curve.plotWidth));
  const { left: fiX, plotWidth: fiW } = curve;
  const fiH = frame.height - fiY - frame.bottom;
  const curs = charResult.fi_curve.currents;
  const rMax = Math.max(charResult.max_rate ?? 0, 1) * 1.1;
  const curMin = curs[0] ?? 0;
  const curMax = curs[curs.length - 1] ?? curMin + 1;
  drawAxes(ctx, fiX, fiY, fiW, fiH, curMin, curMax, 0, rMax, { x: `I (${characterisationCurrentUnit(charResult)})` });
  for (const segment of characterisationSegments(samples)) {
    // The loop below marks each measurement once, including isolated points.
    if (segment.length < 2) continue;
    drawLine(ctx, fiX, fiY, fiW, fiH, segment.map(([x]) => x), segment.map(([, rate]) => rate),
      curMin, curMax, 0, rMax, "#4fc3f7", 2);
  }
  for (const sample of samples) {
    const x = fiX + ((sample.current - curMin) / (curMax - curMin || 1)) * fiW;
    if (sample.status === "measured") {
      ctx.fillStyle = "#4fc3f7";
      ctx.fillRect(x - 2, fiY + fiH * (1 - sample.rate / rMax) - 2, 4, 4);
    } else if (sample.status === "refused") {
      ctx.fillStyle = "#ffb74d";
      ctx.fillRect(x - 1, fiY, 2, 5);
    } else if (sample.status === "failed") {
      ctx.fillStyle = "#ff7b72";
      ctx.fillRect(x - 1, fiY, 2, 7);
      ctx.fillRect(x - 3, fiY + 3, 6, 2);
    } else {
      ctx.fillStyle = "#8b949e";
      ctx.fillRect(x - 3, fiY + 2, 6, 2);
    }
  }
}

/**
 * Draw a network run: the spike raster above, the population rates below, on
 * one time axis. A rate holds for its whole bin, so it is drawn as a step.
 *
 * Excitatory and inhibitory spikes take different colours, and the split is by
 * neuron index against the excitatory count rather than by anything stored per
 * spike, because the raster carries one array of indices and not two.
 *
 * @param ctx - The context to draw into.
 * @param frame - Where the view may draw.
 * @param networkResult - The run to draw.
 */
export function drawNetworkView(ctx: CanvasRenderingContext2D, frame: PlotFrame, networkResult: NetworkResult): void {
  const legend = writeLegend(ctx, frame, [
    { text: `E (${String(networkResult.n_exc)})`, colour: "#4fc3f7" }, { text: `I (${String(networkResult.n_inh)})`, colour: "#ff5252" },
  ]);
  const { n_spikes: spikes, mean_exc_rate: exc, mean_inh_rate: inh } = networkResult;
  const { top } = writeRows(ctx, legend, textRows(ctx, [
    { text: `${countText(spikes, "spike")}, mean rates E ${String(exc)} Hz and I ${String(inh)} Hz`, colour: AXIS },
  ], frame.plotWidth));
  const rasterH = Math.floor((frame.height - top - frame.bottom) * 0.6);
  const rateH = frame.height - top - frame.bottom - rasterH - 10;

  // Raster plot
  ctx.fillStyle = PANEL_BG; ctx.fillRect(frame.left, top, frame.plotWidth, rasterH);
  ctx.strokeStyle = BORDER; ctx.strokeRect(frame.left, top, frame.plotWidth, rasterH);
  const dur = networkResult.duration;
  for (const [i, t] of networkResult.spike_times.entries()) {
    const n = at(networkResult.spike_neurons, i);
    const x = frame.left + (t / dur) * frame.plotWidth;
    const y = top + (n / networkResult.n_total) * rasterH;
    ctx.fillStyle = n < networkResult.n_exc ? "#4fc3f7" : "#ff5252";
    ctx.fillRect(x, y, 1.5, 1.5);
  }

  // Population rates
  const rateY = top + rasterH + 10;
  const rt = networkResult.rate_time;
  if (rt.length > 1) {
    const rMax = Math.max(...networkResult.exc_rates, ...networkResult.inh_rates, 1);
    const bin = at(rt, 1) - at(rt, 0);
    const edges = rt.flatMap((start) => [start, start + bin]);
    drawAxes(ctx, frame.left, rateY, frame.plotWidth, rateH, 0, dur, 0, rMax * 1.1, { x: "time (ms)", y: "rate (Hz)" });
    for (const [rates, colour] of [[networkResult.exc_rates, "#4fc3f7"], [networkResult.inh_rates, "#ff5252"]] as const) {
      drawLine(ctx, frame.left, rateY, frame.plotWidth, rateH, edges, rates.flatMap((rate) => [rate, rate]), 0, dur, 0, rMax * 1.1, colour, 1.5);
    }
  }
}
