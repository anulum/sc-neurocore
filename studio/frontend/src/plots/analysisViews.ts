// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Source/config provenance header

/**
 * The single-series analysis views, as functions rather than branches.
 *
 * Each takes a context, a frame and the one result it draws, and returns
 * nothing. That shape is the point: these were branches inside an 836-line
 * component's `draw` callback, reachable only by mounting the component,
 * choosing a tab and giving the store a result. As functions they are called
 * directly, which is why they now have cases.
 */

import { heatmapMeasurements, heatmapRate } from "../heatmapMeasurements";
import { fiDomain, formatReading } from "../plotAccessibility";
import { at } from "../arrayAt";
import { frequencyPhaseLabel, unmeasuredFrequencyExplanation } from "../frequencyResponsePresentation";
import type {
  BifurcationResponse,
  FICurveResponse,
  FreqResponse,
  HeatmapResponse,
  SensitivityResponse,
  SimulateResponse,
} from "../api/client";
import {
  drawAxes,
  drawLine,
  PLOT_AXIS as AXIS,
} from "../simulationPlotCanvas";
import type { PlotFrame } from "./plotFrame";
import { below, PLOT_ROW, textRows, writeRows, type AxisTick, type PlotText } from "./plotText";

/**
 * Write sentences in the colour of the axes from the top of a frame, on as many rows as they need.
 *
 * @param ctx - The context to draw into.
 * @param frame - Where the view may draw.
 * @param sentences - The sentences.
 * @returns What is left of the frame below them.
 */
function say(ctx: CanvasRenderingContext2D, frame: PlotFrame, ...sentences: string[]): PlotFrame {
  return writeRows(ctx, frame, textRows(ctx, sentences.map((text): PlotText => ({ text, colour: AXIS })), frame.plotWidth));
}

/** A spike-triggered average, as the store holds it. */
export interface SpikeTriggeredAverage {
  /** The recorded state whose samples were averaged. */
  variable: string;
  /** Times relative to the spike, in milliseconds. */
  time_ms: number[];
  /** The averaged trace at those times. */
  average: number[];
  /** How many spikes were averaged. */
  n_spikes: number;
}

/**
 * Draw firing rate against injected current.
 *
 * @param ctx - The context to draw into.
 * @param frame - Where the view may draw.
 * @param fiResult - The measured curve.
 */
export function drawFICurveView(ctx: CanvasRenderingContext2D, frame: PlotFrame, fiResult: FICurveResponse): void {
  const ph = frame.height - frame.top - frame.bottom;
  const domain = fiDomain(fiResult);
  if (typeof domain === "string") {
    say(ctx, frame, domain);
    return;
  }
  const { low, high, peak } = domain;
  const padding = low === high ? Math.max(1, Math.abs(low) * 0.05) : 0;
  const xMin = low - padding;
  const xMax = high + padding;
  const yMax = Math.max(at(fiResult.rates, peak), 1) * 1.1;
  drawAxes(ctx, frame.left, frame.top, frame.plotWidth, ph, xMin, xMax, 0, yMax, { x: "I (model units)", y: "f (Hz)" });
  if (low === high) {
    // A path with only a moveTo paints nothing. Keep each measured rate visible.
    ctx.fillStyle = "#4fc3f7";
    for (const rate of fiResult.rates) {
      ctx.fillRect(frame.left + frame.plotWidth / 2 - 2, frame.top + ph * (1 - rate / yMax) - 2, 4, 4);
    }
  } else {
    drawLine(ctx, frame.left, frame.top, frame.plotWidth, ph, fiResult.currents, fiResult.rates, xMin, xMax, 0, yMax, "#4fc3f7", 2);
  }
}

/**
 * Draw the inter-spike-interval histogram.
 *
 * Does nothing when the run carries no histogram, which is the case for a run
 * with too few spikes to form one.
 *
 * @param ctx - The context to draw into.
 * @param frame - Where the view may draw.
 * @param result - The run whose histogram to draw.
 */
export function drawIsiHistogramView(ctx: CanvasRenderingContext2D, frame: PlotFrame, result: SimulateResponse): void {
  if (!result.stats.isi_histogram) return;
  const ph = frame.height - frame.top - frame.bottom;
  const hist = result.stats.isi_histogram;
  const maxCount = Math.max(...hist.counts, 1);
  const xMin = hist.edges[0] ?? 0;
  const xMax = hist.edges[hist.edges.length - 1] ?? xMin + 1;

  drawAxes(ctx, frame.left, frame.top, frame.plotWidth, ph, xMin, xMax, 0, maxCount * 1.1, { x: "ISI (ms)", y: "count" });
  ctx.fillStyle = "rgba(79, 195, 247, 0.6)";
  const xRange = xMax - xMin || 1;
  for (const [i, count] of hist.counts.entries()) {
    const edge = at(hist.edges, i);
    const bx = frame.left + ((edge - xMin) / xRange) * frame.plotWidth;
    // The last bin has no right edge when the server sent one edge per
    // count instead of one more; falling back to the bin's own left edge
    // draws it with zero width rather than a NaN rectangle.
    const bw = (((hist.edges[i + 1] ?? edge) - edge) / xRange) * frame.plotWidth;
    const bh = (count / (maxCount * 1.1)) * ph;
    ctx.fillRect(bx, frame.top + ph - bh, Math.max(bw - 1, 1), bh);
  }
}

/**
 * Draw the attractor sweep.
 *
 * @param ctx - The context to draw into.
 * @param frame - Where the view may draw.
 * @param bifResult - The sweep to draw.
 */
export function drawBifurcationView(ctx: CanvasRenderingContext2D, frame: PlotFrame, bifResult: BifurcationResponse): void {
  const ph = frame.height - frame.top - frame.bottom;
  const { param_values, attractors } = bifResult;
  const xMin = param_values[0] ?? 0;
  const xMax = param_values[param_values.length - 1] ?? xMin + 1;
  let yMin = Infinity, yMax = -Infinity;
  for (const a of attractors) for (const v of a) { if (v < yMin) yMin = v; if (v > yMax) yMax = v; }
  if (!isFinite(yMin)) { yMin = -80; yMax = 40; }
  const yPad = (yMax - yMin) * 0.05 || 1;
  yMin -= yPad; yMax += yPad;
  drawAxes(ctx, frame.left, frame.top, frame.plotWidth, ph, xMin, xMax, yMin, yMax, { x: bifResult.param_name, y: "V attractor" });
  ctx.fillStyle = "rgba(79,195,247,0.5)";
  for (const [i, paramValue] of param_values.entries()) {
    const x = frame.left + ((paramValue - xMin) / (xMax - xMin || 1)) * frame.plotWidth;
    for (const v of attractors[i] ?? []) {
      const y = frame.top + ph - ((v - yMin) / (yMax - yMin)) * ph;
      ctx.fillRect(x - 1, y - 1, 2, 2);
    }
  }
}

/**
 * Say where on its frame the heatmap has its map: below a row for the range of the rates.
 *
 * @param frame - Where the view may draw.
 * @returns The rectangle its cells fill, in CSS pixels.
 */
export function heatmapArea(frame: PlotFrame): { left: number; top: number; width: number; height: number } {
  const { top } = below(frame, PLOT_ROW);
  return { left: frame.left, top, width: frame.plotWidth, height: frame.height - top - frame.bottom };
}

/**
 * Draw the two-parameter rate heatmap.
 *
 * @param ctx - The context to draw into.
 * @param frame - Where the view may draw.
 * @param heatmapResult - The grid to draw.
 */
export function drawHeatmapView(ctx: CanvasRenderingContext2D, frame: PlotFrame, heatmapResult: HeatmapResponse): void {
  const { left, top, width, height } = heatmapArea(frame);
  const { x_values, y_values } = heatmapResult;
  const summary = heatmapMeasurements(heatmapResult);
  if (!summary) {
    say(ctx, frame, "No measured firing rates");
    return;
  }
  const xMin = at(x_values, 0);
  const xMax = at(x_values, x_values.length - 1);
  const yMin = at(y_values, 0);
  const yMax = at(y_values, y_values.length - 1);
  const rRange = summary.peak.rate - summary.minimum || 1;

  drawAxes(ctx, left, top, width, height, xMin, xMax, yMin, yMax, { x: heatmapResult.param_x, y: heatmapResult.param_y });
  const cellW = width / x_values.length;
  const cellH = height / y_values.length;
  for (let j = 0; j < y_values.length; j++) {
    for (let i = 0; i < x_values.length; i++) {
      const rate = heatmapRate(heatmapResult, i, j);
      if (rate === null) continue;
      const norm = (rate - summary.minimum) / rRange;
      const r = Math.floor(norm * 200 + 20);
      const g = Math.floor(norm * 50);
      const b = Math.floor((1 - norm) * 200 + 55);
      ctx.fillStyle = `rgb(${r},${g},${b})`;
      const cx = left + (i / x_values.length) * width;
      const cy = top + height - ((j + 1) / y_values.length) * height;
      ctx.fillRect(cx, cy, cellW + 1, cellH + 1);
    }
  }
  // One row, however long: a click finds the map right below it.
  const range = `${formatReading(summary.minimum)}–${formatReading(summary.peak.rate)} Hz${summary.unavailable}`;
  writeRows(ctx, frame, [{ text: `firing rate ${range}`, colour: AXIS }]);
}

/**
 * Draw parameter elasticities as bars, at most fifteen of them.
 *
 * A parameter whose elasticity is undefined gets its reason written where its
 * bar would be, rather than a zero-length bar that would read as insensitive.
 *
 * @param ctx - The context to draw into.
 * @param frame - Where the view may draw.
 * @param sensResult - The elasticities to draw.
 */
export function drawSensitivityView(ctx: CanvasRenderingContext2D, frame: PlotFrame, sensResult: SensitivityResponse): void {
  const all = sensResult.sensitivities;
  if (all.length === 0) return;
  // No vertical axis stands here, so the names begin at the edge of the canvas.
  const right = frame.left + frame.plotWidth;
  const area = say(ctx, { ...frame, left: 4, plotWidth: right - 4 },
    `base rate: ${String(sensResult.base_rate)} Hz (elasticity |Δrate/Δp|·|p|/rate)`);
  const height = frame.height - area.top - frame.bottom;
  const sens = all.slice(0, Math.min(15, Math.max(1, Math.floor(height / PLOT_ROW))));
  if (sens.length < all.length) {
    // One row, however long: there is no room for another below the bars.
    writeRows(ctx, below(area, height + 8), [
      { text: `the first ${String(sens.length)} of ${String(all.length)} parameters; all are in the data table`, colour: AXIS },
    ]);
  }
  const maxS = Math.max(...sens.map(({ sensitivity }) => sensitivity ?? 0), 0.01);
  const widest = (texts: string[]): number => Math.max(...texts.map((text) => ctx.measureText(text).width));
  const values = sens.map(({ sensitivity }) => sensitivity?.toFixed(3) ?? "");
  const names = Math.min(widest(sens.map(({ param }) => param)), area.plotWidth * 0.4);
  const bars = area.left + names + 6;
  const longest = right - bars - widest(values) - 5;
  const rowHeight = Math.min(22, height / sens.length);
  sens.forEach((s, i) => {
    const y = area.top + i * rowHeight;
    const baseline = y + rowHeight / 2 + 3;
    ctx.fillStyle = AXIS; ctx.textAlign = "right";
    ctx.fillText(s.param, bars - 6, baseline, names);
    ctx.textAlign = "left";
    if (s.sensitivity === null) {
      // Undefined elasticity (zero base rate or zero parameter): no bar, the reason instead of a zero.
      ctx.fillStyle = "#ffb74d";
      ctx.fillText(`undefined: ${s.reason ?? "no reason given"}`, bars, baseline, right - bars);
      return;
    }
    const bw = (s.sensitivity / maxS) * longest;
    ctx.fillStyle = "rgba(79,195,247,0.6)";
    ctx.fillRect(bars, y + 1, bw, rowHeight - 2);
    ctx.fillStyle = AXIS;
    ctx.fillText(at(values, i), bars + bw + 5, baseline);
  });
}

/**
 * The frequencies at which a value was measured, as log10 of the frequency.
 *
 * @param freqs - The drive frequencies.
 * @param values - One value per frequency, `null` where none was measured.
 * @returns The measured points.
 */
function measuredLogPoints(freqs: number[], values: (number | null)[]): { x: number[]; y: number[] } {
  const x: number[] = [];
  const y: number[] = [];
  freqs.forEach((freq, index) => {
    const value = values[index];
    if (value !== null && value !== undefined && Number.isFinite(value) && freq > 0) {
      x.push(Math.log10(freq));
      y.push(value);
    }
  });
  return { x, y };
}

/**
 * Give a logarithmic frequency axis its gridlines, at 1, 2 and 5 times each power of ten.
 *
 * @param logMin - log10 of the lowest frequency.
 * @param logMax - log10 of the highest frequency.
 * @returns The gridlines, each at the log10 of its frequency and bearing the frequency.
 */
function logFrequencyTicks(logMin: number, logMax: number): AxisTick[] {
  const ticks: AxisTick[] = [];
  for (let decade = Math.floor(logMin); decade <= Math.ceil(logMax); decade += 1) {
    for (const mantissa of [1, 2, 5]) {
      const frequency = mantissa * 10 ** decade;
      const value = Math.log10(frequency);
      if (value < logMin - 1e-9 || value > logMax + 1e-9) continue;
      ticks.push({ value, text: String(frequency) });
    }
  }
  return ticks;
}

/**
 * Draw the frequency response as a Bode plot: gain above, phase lag below,
 * on a logarithmic frequency axis (the sweep is log-spaced).
 *
 * Draw only the measured gain and phase points. Explain a sweep outside
 * the sampling or observation window and label the actual phase reference.
 *
 * @param ctx - The context to draw into.
 * @param frame - Where the view may draw.
 * @param freqResult - The sweep to draw.
 */
export function drawFrequencyResponseView(ctx: CanvasRenderingContext2D, frame: PlotFrame, freqResult: FreqResponse): void {
  const freqs = freqResult.frequencies_hz;
  const gain = measuredLogPoints(freqs, freqResult.gain);
  const phase = measuredLogPoints(freqs, freqResult.phase_lag_deg);
  const header = `bias ${String(freqResult.bias)}, depth ${String(freqResult.depth)}: ` +
    `I = bias · (1 + depth · sin 2πft)`;
  if (gain.x.length === 0) {
    say(ctx, frame, header, unmeasuredFrequencyExplanation(freqResult));
    return;
  }
  const logFirst = Math.log10(freqs[0] ?? 1);
  const logLast = Math.log10(freqs[freqs.length - 1] ?? 10);
  const logMin = logFirst === logLast ? logFirst - 0.1 : logFirst;
  const logMax = logFirst === logLast ? logLast + 0.1 : logLast;
  const { top } = say(ctx, frame, `gain (Hz per unit) · ${header}`);
  // Each panel has what it shows written above it.
  const phaseText = textRows(ctx, [{ text: `phase lag (°) · ${frequencyPhaseLabel(freqResult)}`, colour: AXIS }], frame.plotWidth);
  const gap = 6 + phaseText.length * PLOT_ROW;
  const total = frame.height - top - frame.bottom;
  const gainHeight = Math.round((total - gap) * 0.6);
  const phaseTop = top + gainHeight + gap;
  const phaseHeight = total - gainHeight - gap;
  const gainMax = Math.max(...gain.y, 1e-9) * 1.1;
  const ticks = logFrequencyTicks(logMin, logMax);

  drawAxes(ctx, frame.left, top, frame.plotWidth, gainHeight, logMin, logMax, 0, gainMax, { ticks, numbered: false });
  drawLine(ctx, frame.left, top, frame.plotWidth, gainHeight, gain.x, gain.y, logMin, logMax, 0, gainMax, "#4fc3f7", 2);
  drawAxes(ctx, frame.left, phaseTop, frame.plotWidth, phaseHeight, logMin, logMax, -180, 180, { ticks, x: "frequency (Hz, log)" });
  drawLine(ctx, frame.left, phaseTop, frame.plotWidth, phaseHeight, phase.x, phase.y, logMin, logMax, -180, 180, "#ce93d8", 2);
  writeRows(ctx, { ...frame, top: phaseTop - phaseText.length * PLOT_ROW }, phaseText);
  if (phase.x.length === 0) {
    say(ctx, { ...frame, left: frame.left + 4, plotWidth: frame.plotWidth - 8, top: phaseTop + 6 }, "No phase estimate in this sweep.");
  }
}

/**
 * Draw the spike-triggered average, with a rule at the spike itself.
 *
 * Does nothing for an empty average, which is what an analysis of too few
 * spikes produces.
 *
 * @param ctx - The context to draw into.
 * @param frame - Where the view may draw.
 * @param staResult - The average to draw.
 */
export function drawSpikeTriggeredAverageView(ctx: CanvasRenderingContext2D, frame: PlotFrame, staResult: SpikeTriggeredAverage): void {
  if (staResult.time_ms.length === 0) return;
  const area = say(ctx, frame, `STA (n=${String(staResult.n_spikes)} spikes)`);
  const ph = frame.height - area.top - frame.bottom;
  const xMin = at(staResult.time_ms, 0);
  const xMax = at(staResult.time_ms, staResult.time_ms.length - 1);
  let yMin = Math.min(...staResult.average), yMax = Math.max(...staResult.average);
  const yPad = (yMax - yMin) * 0.05 || 1;
  yMin -= yPad; yMax += yPad;
  drawAxes(ctx, frame.left, area.top, frame.plotWidth, ph, xMin, xMax, yMin, yMax, { x: "time from the spike (ms)", y: staResult.variable });
  drawLine(ctx, frame.left, area.top, frame.plotWidth, ph, staResult.time_ms, staResult.average, xMin, xMax, yMin, yMax, "#4fc3f7", 2);
  // Vertical line at t=0
  const x0 = frame.left + ((0 - xMin) / (xMax - xMin)) * frame.plotWidth;
  ctx.strokeStyle = "#ff5252"; ctx.lineWidth = 1; ctx.setLineDash([3, 3]);
  ctx.beginPath(); ctx.moveTo(x0, area.top); ctx.lineTo(x0, area.top + ph); ctx.stroke();
  ctx.setLineDash([]);
}
