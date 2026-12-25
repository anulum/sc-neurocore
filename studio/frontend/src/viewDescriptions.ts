// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — every analysis view in words and as a table

/**
 * What each analysis view says to a reader who cannot see the canvas.
 *
 * A canvas is pixels. The trace view was the only one described in numbers;
 * every other view named itself and pointed at exports that hold only the
 * trace. Each view here gets one sentence and one table, both read from the
 * result the view draws, so a screen reader gets what the eye gets. A
 * sentence states only what the result carries: a point that failed, an
 * elasticity that is undefined, a sweep that is not a continuation are said
 * as such, never smoothed over.
 */

import type { DecodedSimulateResponse } from "./analysisResponseReader";
import {
  frequencyPhaseLabel,
  frequencyPointLabel,
  unmeasuredFrequencyExplanation,
} from "./frequencyResponsePresentation";
import { stateDivergence } from "./plots/comparisonViews";
import { phaseAxes, phaseRemarks } from "./plots/stateViews";
import type {
  BifurcationResponse,
  CharacterizeResponse,
  CompareResponse,
  FICurveResponse,
  FreqResponse,
  HeatmapResponse,
  NetworkResult,
  NullclineResponse,
  PrecisionResponse,
  SensitivityResponse,
  SimulateResponse,
} from "./api/types";
import {
  characterisationCurrentUnit,
  characterisationDomain,
  characterisationNumber,
  characterisationSamples,
  characterisationSensitivity,
  characterisationThreshold,
} from "./characterisationPresentation";
import { saturatedPopulations, saturationWarning } from "./networkSaturation";
import { at } from "./arrayAt";
import { heatmapMeasurements, heatmapRate } from "./heatmapMeasurements";
import { fiDomain, formatReading, multiModelDescription, runName, traceDataRows, traceDescription } from "./plotAccessibility";
import type { SpikeTriggeredAverage } from "./plots/analysisViews";
import { averagedSpikesText, windowText } from "./spikeTriggeredAverage";

/** A view's numbers, as the Data table shows them. */
export interface ViewTable {
  caption: string;
  columns: string[];
  rows: string[][];
}

/** A view in words and as a table. */
export interface ViewDescription {
  sentence: string;
  table: ViewTable;
}

/** Most rows a view's table lists before it says how many it left out. */
export const VIEW_TABLE_ROW_LIMIT = 200;

/**
 * Add to a description that its result is outdated.
 *
 * @param description - The view in words and as a table.
 * @param remark - What is to be said of both.
 * @returns The description with the remark after its sentence and its caption.
 */
export function remarkedDescription({ sentence, table }: ViewDescription, remark: string): ViewDescription {
  return { sentence: `${sentence} ${remark}`, table: { ...table, caption: `${table.caption}. ${remark}` } };
}

const r = formatReading;

/**
 * Cap a table's rows, saying how many were left out.
 *
 * @param rows - Every row.
 * @param width - How many columns a row has.
 * @returns At most {@link VIEW_TABLE_ROW_LIMIT} rows, plus one that counts the rest.
 */
function capped(rows: string[][], width: number): string[][] {
  if (rows.length <= VIEW_TABLE_ROW_LIMIT) return rows;
  const rest = rows.length - VIEW_TABLE_ROW_LIMIT;
  return [...rows.slice(0, VIEW_TABLE_ROW_LIMIT), [`${rest} more rows in the JSON export of this analysis`, ...Array<string>(width - 1).fill("")]];
}

/**
 * Minimum and maximum of the finite values.
 *
 * @param values - The values.
 * @returns The extremes, or `null` when there is no finite value.
 */
function extent(values: readonly number[]): { min: number; max: number } | null {
  const finite = values.filter((v) => Number.isFinite(v));
  if (finite.length === 0) return null;
  return { min: Math.min(...finite), max: Math.max(...finite) };
}

/**
 * "1 spike", "3 spikes".
 *
 * @param n - The count.
 * @param noun - The singular noun.
 * @returns The phrase.
 */
function count(n: number, noun: string): string {
  return `${String(n)} ${n === 1 ? noun : `${noun}s`}`;
}

/**
 * The trace view.
 *
 * @param result - The run.
 * @returns The description.
 */
export function describeTrace(result: SimulateResponse): ViewDescription {
  return {
    sentence: traceDescription(result),
    table: {
      caption: `Trace data: ${String(result.n_steps)} steps of ${r(result.dt)} ms, ${count(result.spike_count, "spike")}`,
      columns: ["Variable", "Samples shown", "Minimum", "Maximum", "Final"],
      rows: traceDataRows(result).map((row) => [
        row.variable, String(row.samples), r(row.minimum), r(row.maximum), r(row.final),
      ]),
    },
  };
}

/**
 * The f-I curve.
 *
 * Report sampled values in acquisition order without inferring a threshold.
 *
 * @param fi - The sweep.
 * @returns The description.
 */
export function describeFICurve(fi: FICurveResponse): ViewDescription {
  const domain = fiDomain(fi);
  const caption = "f-I curve: firing rate at each constant current";
  const columns = ["Current", "Rate (Hz)"];
  if (typeof domain === "string") {
    return { sentence: "f-I curve: " + domain + ".", table: { caption, columns, rows: [] } };
  }
  const { low, high, peak } = domain;
  const rows = fi.currents.map((current, index) => [r(current), r(at(fi.rates, index))]);
  const range = `I from ${r(low)} to ${r(high)} in ${count(rows.length, "point")}`;
  const firing = fi.rates.findIndex((rate) => rate > 0);
  let finding = "no spikes at the sampled currents";
  if (firing >= 0) {
    const before = firing > 0 ? `last silent sample before firing at I = ${r(at(fi.currents, firing - 1))}; ` : "";
    finding = `${before}first firing measured at I = ${r(at(fi.currents, firing))} (${r(at(fi.rates, firing))} Hz); ` +
      `highest rate ${r(at(fi.rates, peak))} Hz at I = ${r(at(fi.currents, peak))}`;
  }
  return {
    sentence: `f-I curve over ${range}: ${finding}. Currents are in the model's own units.`,
    table: { caption, columns, rows: capped(rows, 2) },
  };
}

/**
 * The bifurcation (extrema) sweep.
 *
 * @param bif - The sweep.
 * @returns The description.
 */
export function describeBifurcation(bif: BifurcationResponse): ViewDescription {
  const kinds = bif.attractor_kinds ?? [];
  const points = bif.param_values.length;
  const tally = { fixed: 0, oscillating: 0, insufficient: 0 };
  const rows = bif.param_values.map((value, i) => {
    const extrema = bif.attractors[i] ?? [];
    // The server classifies each point; a point it did not classify is not
    // guessed at from the number of extrema.
    const kind = kinds[i];
    if (kind === "fixed_point") tally.fixed += 1;
    else if (kind === "insufficient_samples") tally.insufficient += 1;
    else if (kind === "extrema") tally.oscillating += 1;
    const span = extent(extrema);
    const label = kind === "fixed_point" ? "fixed point" : kind === "insufficient_samples" ? "too few samples"
      : kind === "extrema" ? "extrema" : "not classified";
    return [r(value), label, String(extrema.length), r(span?.min ?? null), r(span?.max ?? null)];
  });
  const span = extent(bif.param_values);
  const variable = bif.variable ?? "the first state";
  const parts = [
    tally.fixed > 0 ? `${count(tally.fixed, "point")} ${tally.fixed === 1 ? "settles" : "settle"} to a fixed point` : "",
    tally.oscillating > 0
      ? `${count(tally.oscillating, "point")} ${tally.oscillating === 1 ? "shows" : "show"} oscillation extrema`
      : "",
    tally.insufficient > 0 ? `${count(tally.insufficient, "point")} had too few samples to tell` : "",
  ].filter((part) => part !== "");
  return {
    sentence: `Extrema of ${variable} swept over ${bif.param_name}` +
      (span === null ? "" : ` from ${r(span.min)} to ${r(span.max)}`) +
      ` in ${count(points, "point")}${bif.protocol ? ` under a ${bif.protocol} drive` : ""}: ` +
      `${parts.length > 0 ? parts.join("; ") : "no point was classified"}. ` +
      "This is a sampled sweep, not a numerical continuation.",
    table: {
      caption: `Extrema of ${variable} at each value of ${bif.param_name}`,
      columns: [bif.param_name, "Kind", "Extrema", "Lowest", "Highest"],
      rows: capped(rows, 5),
    },
  };
}

/**
 * The 2-D sweep.
 *
 * @param map - The sweep.
 * @returns The description.
 */
export function describeHeatmap(map: HeatmapResponse): ViewDescription {
  const summary = heatmapMeasurements(map);
  const rows = map.y_values.map((y, j) => [r(y), ...map.x_values.map((_, i) => r(heatmapRate(map, i, j)))]);
  const detail = summary
    ? `from ${r(summary.minimum)} to ${r(summary.peak.rate)} Hz, highest at ${map.param_x} = ${r(summary.peak.x)}, ` +
      `${map.param_y} = ${r(summary.peak.y)}; ${count(summary.silent, "point")} of ${String(summary.measured)} silent${summary.unavailable}`
    : "no measured rates";
  return {
    sentence: `Firing rate over ${map.param_x} × ${map.param_y}, ${String(map.x_values.length)} × ` +
      `${String(map.y_values.length)} points: ${detail}.`,
    table: {
      caption: `Firing rate (Hz): rows ${map.param_y}, columns ${map.param_x}`,
      columns: [`${map.param_y} \\ ${map.param_x}`, ...map.x_values.map((x) => r(x))],
      rows: capped(rows, map.x_values.length + 1),
    },
  };
}

/** A parameter whose rate elasticity the server could define. */
type DefinedSensitivity = SensitivityResponse["sensitivities"][number] & { sensitivity: number };

/**
 * The sensitivity ranking.
 *
 * @param sens - The analysis.
 * @returns The description.
 */
export function describeSensitivity(sens: SensitivityResponse): ViewDescription {
  const defined = sens.sensitivities.filter((row): row is DefinedSensitivity => row.sensitivity !== null);
  const undefinedCount = sens.sensitivities.length - defined.length;
  const top = [...defined]
    .sort((a, b) => Math.abs(b.sensitivity) - Math.abs(a.sensitivity))
    .slice(0, 3)
    .map((row) => `${row.param} (${r(row.sensitivity)})`);
  return {
    sentence: `Rate elasticity of ${count(sens.sensitivities.length, "parameter")} around a base rate of ` +
      `${r(sens.base_rate)} Hz: ${top.length > 0 ? `largest ${top.join(", ")}` : "none is defined"}` +
      `${undefinedCount > 0 ? `; ${String(undefinedCount)} undefined` : ""}.`,
    table: {
      caption: "Rate elasticity per parameter; an undefined one says why",
      columns: ["Parameter", "Elasticity", "Rate − (Hz)", "Rate + (Hz)", "Why undefined"],
      rows: capped(sens.sensitivities.map((row) => [
        row.param, r(row.sensitivity), r(row.rate_minus ?? null), r(row.rate_plus ?? null), row.reason ?? "",
      ]), 5),
    },
  };
}

/**
 * The spike-aligned average.
 *
 * It averages the run's first state around each spike, not the injected
 * drive; the sentence says which.
 *
 * @param sta - The average.
 * @returns The description.
 */
export function describeSta(sta: SpikeTriggeredAverage): ViewDescription {
  // The range and its highest point are those of the finite values, should an average hold any other.
  const { variable } = sta;
  const span = extent(sta.average);
  const first = sta.time_ms[0];
  const last = sta.time_ms.at(-1);
  return {
    sentence: `Average of ${variable} around ${averagedSpikesText(sta)}, window ${windowText(sta.half_window_ms)}, from ${r(first ?? null)} to ` +
      `${r(last ?? null)} ms relative to the spike: ${span === null ? "no finite value" :
        `from ${r(span.min)} to ${r(span.max)}, highest at ${r(sta.time_ms[sta.average.indexOf(span.max)] ?? null)} ms`}.`,
    table: {
      caption: `Average of ${variable} by time relative to the spike`,
      columns: ["Time (ms)", `Mean ${variable}`],
      rows: capped(sta.time_ms.map((t, i) => [r(t), r(sta.average[i] ?? null)]), 2),
    },
  };
}

/**
 * The frequency response.
 *
 * @param freq - The sweep.
 * @returns The description.
 */
export function describeFrequency(freq: FreqResponse): ViewDescription {
  const n = freq.frequencies_hz.length;
  const measured: { index: number; gain: number }[] = [];
  for (let i = 0; i < n; i += 1) {
    const gain = freq.gain[i];
    if (gain !== null && gain !== undefined) measured.push({ index: i, gain });
  }
  const span = extent(freq.frequencies_hz);
  const drive = `Frequency response to I = ${r(freq.bias)} · (1 + ${r(freq.depth)} · sin 2πft)` +
    (span === null ? "" : ` from ${r(span.min)} to ${r(span.max)} Hz`) +
    ` in ${count(n, "point")}, ${String(measured.length)} measured`;
  let sentence: string;
  if (measured.length === 0) {
    sentence = `${drive}. ${unmeasuredFrequencyExplanation(freq)}`;
  } else {
    const hi = measured.reduce((best, point) => (point.gain > best.gain ? point : best));
    const lo = measured.reduce((best, point) => (point.gain < best.gain ? point : best));
    const lags = extent(measured.map(({ index }) => freq.phase_lag_deg[index])
      .filter((v): v is number => v !== null && v !== undefined));
    const rates = extent(measured.map(({ index }) => freq.rates[index])
      .filter((v): v is number => v !== null && v !== undefined));
    sentence = `${drive}. Gain highest ${r(hi.gain)} Hz per unit at ${r(at(freq.frequencies_hz, hi.index))} Hz, ` +
      `lowest ${r(lo.gain)} at ${r(at(freq.frequencies_hz, lo.index))} Hz` +
      (lags === null ? "" : `. Phase lag relative to the ${frequencyPhaseLabel(freq)} is ${r(lags.min)}° to ${r(lags.max)}°`) +
      (rates === null ? "" : `. Mean rate ${r(rates.min)} to ${r(rates.max)} Hz`) + ".";
  }
  const cell = (value: number | null | undefined) => (value === null || value === undefined ? "—" : r(value));
  return {
    sentence,
    table: {
      caption: `Response at each drive frequency. Phase reference is the ${frequencyPhaseLabel(freq)}.`,
      columns: ["Drive frequency (Hz)", "Whole cycles", "Mean rate (Hz)", "Modulation (Hz)",
        "Gain (Hz per unit)", "Phase lag (°)", "Vector strength", "Samples per period",
        "Phase half-step (°)", "Status"],
      rows: capped(Array.from({ length: n }, (_, i) => [
        r(at(freq.frequencies_hz, i)), String(freq.cycles[i] ?? 0), cell(freq.rates[i]),
        cell(freq.modulation_hz[i]), cell(freq.gain[i]), cell(freq.phase_lag_deg[i]), cell(freq.vector_strength[i]),
        cell(freq.samples_per_period?.[i]), cell(freq.phase_quantization_deg?.[i]),
        frequencyPointLabel(freq.point_status?.[i]),
      ]), 10),
    },
  };
}

/**
 * The characterisation summary.
 *
 * @param char - The characterisation.
 * @returns The description.
 */
export function describeCharacterization(char: CharacterizeResponse): ViewDescription {
  const threshold = characterisationThreshold(char);
  const samples = characterisationSamples(char);
  const domain = characterisationDomain(samples);
  const maxRate = char.max_rate === null ? "unavailable" : `${characterisationNumber(char.max_rate)} Hz`;
  const driveUnit = characterisationCurrentUnit(char);
  const seed = char.randomness?.seed, untried = char.sensitivity_untried ?? [];
  const rows: string[][] = [
    ["Firing pattern", char.pattern.description],
    ["Sampled onset", threshold],
    ["Sweep coverage", domain],
    ["Highest recorded rate", maxRate],
    ["Spikes in the base run", String(char.spike_count)],
    ...(char.stats.isi_mean_ms === null ? [] : [
      ["Mean interval between spikes", `${r(char.stats.isi_mean_ms)} ms (CV ${r(char.stats.isi_cv)})`],
    ]),
    ...(seed == null ? [] : [["Replay seed", String(seed)]]),
    ...samples.map((sample) => [
      `Current ${characterisationNumber(sample.current)} ${driveUnit}`,
      sample.status === "measured"
        ? `${characterisationNumber(sample.rate)} Hz · measured`
        : [sample.status, sample.reason].filter(Boolean).join(" · "),
    ]),
    ...Object.entries(char.state_ranges).map(([name, range]) => [
      `${name} range`, `${r(range.min)} to ${r(range.max)} (mean ${r(range.mean)})`,
    ]),
    ...(char.sensitivity ?? []).map((row) => [`Rate change for ${row.param}`, characterisationSensitivity(row)]),
    ...untried.map((name) => [`Rate change for ${name}`, "not tried"]),
  ];
  return {
    sentence: `${char.pattern.description}; sampled onset: ${threshold}; ${domain}; ` +
      `highest recorded rate ${maxRate}; ${count(char.spike_count, "spike")} in the base run` +
      `${untried.length === 0 ? "" : `; the rate change for ${count(untried.length, "parameter")} was not tried`}.`,
    table: { caption: "Characterisation", columns: ["Quantity", "Value"], rows },
  };
}

/**
 * One run of a comparison, in a phrase.
 *
 * @param label - "A" or "B".
 * @param run - The run.
 * @param index - Its position.
 * @returns The phrase and its table row.
 */
function comparedRun(label: string, run: SimulateResponse, index: number): { phrase: string; row: string[] } {
  const first = traceDataRows(run)[0];
  const name = runName(run, index);
  const range = first ? `${first.variable} from ${r(first.minimum)} to ${r(first.maximum)}` : "no recorded state";
  return {
    phrase: `${label}: ${name}, ${count(run.spike_count, "spike")} (${r(run.stats.rate_hz)} Hz), ${range}`,
    row: [label, name, String(run.spike_count), r(run.stats.rate_hz), first?.variable ?? "", r(first?.minimum ?? null), r(first?.maximum ?? null)],
  };
}

/**
 * The A/B comparison.
 *
 * @param cmp - The comparison.
 * @returns The description.
 */
export function describeCompare(cmp: CompareResponse): ViewDescription {
  const a = comparedRun("A", cmp.a, 0);
  const b = comparedRun("B", cmp.b, 1);
  return {
    sentence: `A/B comparison. ${a.phrase}; ${b.phrase}.`,
    table: {
      caption: "A/B comparison",
      columns: ["Run", "Model", "Spikes", "Rate (Hz)", "State", "Lowest", "Highest"],
      rows: [a.row, b.row],
    },
  };
}

/**
 * The E-I network.
 *
 * @param net - The run.
 * @returns The description.
 */
export function describeNetwork(net: NetworkResult): ViewDescription {
  const populations = [
    { label: "excitatory", mean_rate_hz: net.mean_exc_rate, neurons: net.n_exc },
    { label: "inhibitory", mean_rate_hz: net.mean_inh_rate, neurons: net.n_inh },
  ];
  const warning = saturationWarning(saturatedPopulations(populations, net.dt));
  return {
    sentence: `E-I network of ${String(net.n_exc)} excitatory and ${String(net.n_inh)} inhibitory neurons over ` +
      `${r(net.duration)} ms at dt ${r(net.dt)} ms: ${count(net.n_spikes, "spike")}; mean rate ` +
      `${r(net.mean_exc_rate)} Hz excitatory, ${r(net.mean_inh_rate)} Hz inhibitory.${warning === null ? "" : ` ${warning}`}`,
    table: {
      caption: "E-I network: mean rate per population",
      columns: ["Population", "Neurons", "Mean rate (Hz)"],
      rows: populations.map((p) => [p.label, String(p.neurons), r(p.mean_rate_hz)]),
    },
  };
}

/**
 * The interspike-interval histogram.
 *
 * The mean and the coefficient of variation are named only when they are
 * there. The reader of simulation answers refuses a histogram without them;
 * this description does not rely on it.
 *
 * @param result - The run whose intervals it bins.
 * @returns The description, or `null` without a histogram.
 */
export function describeIsi(result: DecodedSimulateResponse): ViewDescription | null {
  const { isi_mean_ms: mean, isi_cv: cv, isi_histogram: histogram } = result.stats;
  if (histogram === null) return null;
  const total = histogram.counts.reduce((a, b) => a + b, 0);
  let mode = 0;
  histogram.counts.forEach((c, i) => { if (c > at(histogram.counts, mode)) mode = i; });
  return {
    sentence: `Interspike-interval histogram of ${count(total, "interval")}` +
      (mean === null ? "" : `: mean ${r(mean)} ms`) +
      (cv === null ? "" : `, CV ${r(cv)}`) +
      (total === 0 ? "." : `; most intervals (${String(at(histogram.counts, mode))}) between ` +
        `${r(histogram.edges[mode] ?? null)} and ${r(histogram.edges[mode + 1] ?? null)} ms.`),
    table: {
      caption: "Interspike intervals per bin",
      columns: ["From (ms)", "To (ms)", "Intervals"],
      rows: capped(histogram.counts.map((c, i) => [r(histogram.edges[i] ?? null), r(histogram.edges[i + 1] ?? null), String(c)]), 3),
    },
  };
}

/**
 * The phase portrait.
 *
 * @param result - The run it draws.
 * @param nullclines - The nullclines, when computed.
 * @returns The description, or `null` with fewer than two states.
 */
export function describePhase(result: SimulateResponse, nullclines: NullclineResponse | null): ViewDescription | null {
  const axes = phaseAxes(result, nullclines);
  if (!axes) return null;
  const rows = traceDataRows(result);
  const x = at(rows, rows.findIndex(row => row.variable === axes.vars[0]));
  const y = at(rows, rows.findIndex(row => row.variable === axes.vars[1]));
  const nullclineText = nullclines === null
    ? "nullclines not computed"
    : `${nullclines.nullcline_0.variable}-nullcline ${count(nullclines.nullcline_0.points.length, "point")}, ` +
      `${nullclines.nullcline_1.variable}-nullcline ${count(nullclines.nullcline_1.points.length, "point")}`;
  return {
    sentence: `Phase portrait of ${y.variable} against ${x.variable}: ${x.variable} from ${r(x.minimum)} to ` +
      `${r(x.maximum)}, ${y.variable} from ${r(y.minimum)} to ${r(y.maximum)}, ending at ` +
      `(${r(x.final)}, ${r(y.final)}); ${[nullclineText, ...phaseRemarks(result, nullclines)].join("; ")}.`,
    table: {
      caption: "Phase portrait: the two states drawn",
      columns: ["State", "Minimum", "Maximum", "Final"],
      rows: [x, y].map((row) => [row.variable, r(row.minimum), r(row.maximum), r(row.final)]),
    },
  };
}

/**
 * The float-against-fixed-point comparison.
 *
 * @param prec - The comparison.
 * @returns The description.
 */
export function describePrecision(prec: PrecisionResponse): ViewDescription {
  const format = prec.arithmetic?.q_format ?? prec.encoding?.q_format ?? "fixed-point";
  const divergence = stateDivergence(prec.error.first_divergence_step);
  const events = prec.comparison?.bit_true.events;
  const agreement = events ? (events.identical ? "identical" : "different") : "not compared";
  const timing = events ? `spike trains are ${agreement}` : "spike timing not compared";
  return {
    sentence: `Float64 reference against the ${format} candidate for ${prec.error.variable}: largest error ` +
      `${r(prec.error.max_error)}, mean ${r(prec.error.mean_error)}, RMS ${r(prec.error.rms_error)}; ${divergence.label}; ${timing}; ` +
      `${count(prec.float_result.spike_count, "spike")} in float, ${count(prec.fixed_result.spike_count, "spike")} in ${format}.`,
    table: {
      caption: `Error of ${prec.error.variable}, ${format} against float64`,
      columns: ["Measure", "Value"],
      rows: [
        ["Largest error", r(prec.error.max_error)],
        ["Mean error", r(prec.error.mean_error)],
        ["RMS error", r(prec.error.rms_error)],
        ["First state error above ½ LSB (step)", divergence.cell],
        ["Spike trains", agreement],
        ["Spikes, float64", String(prec.float_result.spike_count)],
        [`Spikes, ${format}`, String(prec.fixed_result.spike_count)],
      ],
    },
  };
}

/**
 * The multi-model overlay.
 *
 * @param runs - The overlaid runs.
 * @returns The description.
 */
export function describeMulti(runs: readonly SimulateResponse[]): ViewDescription {
  return {
    sentence: multiModelDescription(runs),
    table: {
      caption: "Overlaid runs",
      columns: ["Model", "State", "Lowest", "Highest", "Spikes", "Rate (Hz)", "Step (ms)"],
      rows: runs.map((run, i) => {
        const first = traceDataRows(run)[0];
        return [runName(run, i), first?.variable ?? "", r(first?.minimum ?? null), r(first?.maximum ?? null),
          String(run.spike_count), r(run.stats.rate_hz), r(run.dt)];
      }),
    },
  };
}

/** The results a view can be described from. */
export interface ViewResults {
  result: SimulateResponse | null;
  fiResult: FICurveResponse | null;
  bifResult: BifurcationResponse | null;
  heatmapResult: HeatmapResponse | null;
  sensResult: SensitivityResponse | null;
  staResult: SpikeTriggeredAverage | null;
  freqResult: FreqResponse | null;
  charResult: CharacterizeResponse | null;
  compareResult: CompareResponse | null;
  networkResult: NetworkResult | null;
  nullclineResult: NullclineResponse | null;
  precResult: PrecisionResponse | null;
  multiResults: SimulateResponse[] | null;
}

/**
 * Describe whatever the active view draws.
 *
 * @param tab - The active view.
 * @param results - Every result the Studio holds.
 * @param showsTrace - Whether the canvas fell back to drawing the trace.
 * @returns The description, or `null` when the view has nothing to describe.
 */
export function describeView(tab: string, results: ViewResults, showsTrace: boolean): ViewDescription | null {
  const { result } = results;
  if (showsTrace) return result === null ? null : describeTrace(result);
  switch (tab) {
    case "fi-curve": return results.fiResult === null ? null : describeFICurve(results.fiResult);
    case "bifurcation": return results.bifResult === null ? null : describeBifurcation(results.bifResult);
    case "heatmap": return results.heatmapResult === null ? null : describeHeatmap(results.heatmapResult);
    case "sensitivity": return results.sensResult === null ? null : describeSensitivity(results.sensResult);
    case "sta":
      return results.staResult === null || result === null
        ? null
        : describeSta(results.staResult);
    case "freq": return results.freqResult === null ? null : describeFrequency(results.freqResult);
    case "characterize": return results.charResult === null ? null : describeCharacterization(results.charResult);
    case "compare": return results.compareResult === null ? null : describeCompare(results.compareResult);
    case "network": return results.networkResult === null ? null : describeNetwork(results.networkResult);
    case "isi": return result === null ? null : describeIsi(result);
    case "phase": return result === null ? null : describePhase(result, results.nullclineResult);
    case "precision": return results.precResult === null ? null : describePrecision(results.precResult);
    case "multi":
      return results.multiResults === null || results.multiResults.length === 0 ? null : describeMulti(results.multiResults);
    default: return result === null ? null : describeTrace(result);
  }
}
