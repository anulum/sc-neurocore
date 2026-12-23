// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Live analysis answers pass the validating readers; malformed copies of them do not
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, describe, expect, it } from "vitest";

import {
  AnalysisResponseRefusal, readCompareResponse, readFreqResponse, readSimulateResponse,
  type DecodedCompareResponse, type DecodedSimulateResponse, type DecodedSpikeStats,
} from "./analysisResponseReader";
import { fetchFreqResponse } from "./api/client";
import type { FreqResponse, SimulateResponse } from "./api/types";
import { startCandidateTestServer, type CandidateTestServer } from "./candidateTestServer";
import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "./studioAutoSimulation";
import { useStudioStore } from "./stores/studio";
import { describeCompare, describeMulti } from "./viewDescriptions";

// The service cannot send a malformed answer, so the refusals are shown on malformed copies of answers it really sent
// (ruling R1(b)); the live answers themselves reach the store through the same readers.

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
/** A catalogue model whose state is a vector, so its run records no scalar state. */
const VECTOR_STATE_MODEL = "LeakyCompeteFireNeuron";
let server: CandidateTestServer | undefined;
let gone: CandidateTestServer | undefined;
/** The body of the last frequency-response request the page sent, as it left. */
let lastFrequencyRequest: Record<string, unknown> | null = null;

beforeAll(async () => {
  server = await startCandidateTestServer();
  gone = await startCandidateTestServer();
  await gone.stop();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: async ({ request }) => {
      if (request.method !== "POST" || new URL(request.url).pathname !== "/api/freq-response") return;
      const body: unknown = JSON.parse(await request.clone().text());
      if (typeof body === "object" && body !== null) lastFrequencyRequest = { ...body };
    },
  };
}, 120_000);

afterEach(async () => {
  dom.happyDOM.setURL(server?.origin ?? "");
  await settle();
  await dom.happyDOM.waitUntilComplete();
  useStudioStore.setState(initial, true);
}, 90_000);

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server?.stop();
});

/** Let a run that a change scheduled start, then wait until the Studio is idle again. */
async function settle(): Promise<void> {
  await new Promise((resolve) => { setTimeout(resolve, STUDIO_AUTO_SIMULATE_DELAY_MS); });
  await expect.poll(() => get().isSimulating || get().simulationQueued, { timeout: 120_000, interval: 50 }).toBe(false);
}

/**
 * The code a reader refuses with.
 *
 * @param read - The reading to attempt.
 * @returns The refusal's code, or "accepted".
 */
function refusal(read: () => unknown): string {
  try {
    read();
    return "accepted";
  } catch (error: unknown) {
    if (error instanceof AnalysisResponseRefusal) return error.code;
    throw error;
  }
}

/** A live ODE run with spikes, taken from the store it reached. */
async function liveSpikingRun(): Promise<SimulateResponse> {
  get().setSourceMode("ode");
  await settle();
  const result = get().result;
  if (result === null) throw new Error(`No live run: ${String(get().error)}`);
  return result;
}

describe("live answers reach the store through the readers", () => {
  it("takes a run with interval statistics and a run without spikes", async () => {
    const spiking = await liveSpikingRun();
    expect(spiking.stats.isi_histogram?.edges).toHaveLength((spiking.stats.isi_histogram?.counts.length ?? 0) + 1);
    get().setCurrent(0);
    await settle();
    expect(get().result?.stats).toMatchObject({ isi_mean_ms: null, isi_cv: null, isi_histogram: null });
    expect(get().error).toBeNull();
  }, 120_000);

  it("takes a run with exactly two spikes, whose histogram bins its one interval", async () => {
    // At the default drive the ODE fires twice in 70 ms (twice from 60 to 80 ms): the smallest run with intervals.
    get().setSourceMode("ode");
    get().setDuration(70);
    await settle();
    const run = get().result;
    expect(run?.spike_count).toBe(2);
    expect(run?.stats.isi_histogram?.counts.reduce((sum, count) => sum + count, 0)).toBe(1);
    expect(get().error).toBeNull();
  }, 120_000);

  it("takes a frequency response, and one whose bounds are equal", async () => {
    await liveSpikingRun();
    await get().runFreqResponse();
    const measured = get().freqResult;
    if (measured === null) throw new Error(`No live frequency response: ${String(get().error)}`);
    expect(measured.frequencies_hz.length).toBeGreaterThanOrEqual(3);
    // The page's own request again, with equal bounds: the service repeats the one frequency.
    if (lastFrequencyRequest === null) throw new Error("The page sent no frequency-response request.");
    const equal = await fetchFreqResponse({ ...lastFrequencyRequest, freq_min: 20, freq_max: 20, n_freqs: 3 });
    expect(equal.frequencies_hz).toStrictEqual([20, 20, 20]);
  }, 180_000);

  it("takes a comparison whose second run records no scalar state", async () => {
    await liveSpikingRun();
    await get().runCompare({ model_name: VECTOR_STATE_MODEL, params: {}, duration: 50 });
    const compared = get().compareResult;
    if (compared === null) throw new Error(`No live comparison: ${String(get().error)}`);
    expect(compared.b.states).toStrictEqual({});
    expect(get().error).toBeNull();
    // A run with no scalar state is described as such, not with an invented range.
    const description = describeCompare(compared);
    expect(description.sentence).toContain("no recorded state");
    expect(description.table.rows[1]?.slice(4)).toStrictEqual(["", "none", "none"]);
  }, 180_000);

  it("describes a multi-model run whose model records no scalar state", async () => {
    await get().runMultiSimulate([VECTOR_STATE_MODEL]);
    const runs = get().multiResults;
    if (runs === null || runs.length === 0) throw new Error(`No live multi-model run: ${String(get().error)}`);
    expect(runs[0]?.states).toStrictEqual({});
    expect(describeMulti(runs).table.rows[0]?.slice(1, 4)).toStrictEqual(["", "none", "none"]);
  }, 180_000);

  it("keeps the previous result when a run fails", async () => {
    const previous = await liveSpikingRun();
    dom.happyDOM.setURL(gone?.origin ?? "");
    await get().runSimulation();
    expect(get().error).toContain("ECONNREFUSED");
    expect(get().result).toBe(previous);
  }, 120_000);
});

describe("malformed copies of live answers are refused, each naming the broken contract", () => {
  it("refuses interval statistics that do not fit together", async () => {
    const live = await liveSpikingRun();
    const histogram = live.stats.isi_histogram;
    if (histogram === null) throw new Error("The live run has no interval histogram.");
    const copy = (stats: Partial<DecodedSpikeStats>): DecodedSimulateResponse => ({ ...live, stats: { ...live.stats, ...stats } });
    const code = "simulation_interval_statistics_malformed";
    expect(refusal(() => readSimulateResponse(copy({ isi_histogram: { ...histogram, edges: histogram.edges.slice(1) } })))).toBe(code);
    expect(refusal(() => readSimulateResponse(copy({ isi_histogram: null })))).toBe(code);
    expect(refusal(() => readSimulateResponse(copy({ isi_mean_ms: null, isi_cv: null })))).toBe(code);
    expect(refusal(() => readSimulateResponse(copy({ isi_cv: -1 })))).toBe(code);
    expect(refusal(() => readSimulateResponse(copy({ isi_mean_ms: Number.NaN })))).toBe(code);
    expect(refusal(() => readSimulateResponse(copy({ isi_mean_ms: Number.POSITIVE_INFINITY })))).toBe(code);
    expect(refusal(() => readSimulateResponse(copy({ isi_histogram: { ...histogram, edges: [...histogram.edges, 0] } }))))
      .toBe(code);
    // The histogram bins every interval of the run, one fewer than it has spikes, each a whole number of times.
    const counts = (change: (count: number, bin: number) => number) => copy({ isi_histogram: { ...histogram, counts: histogram.counts.map(change) } });
    expect(refusal(() => readSimulateResponse(counts((count) => count * 2)))).toBe(code);
    // The same number of intervals in all, but one is split between two bins, or taken from a bin that has none.
    expect(refusal(() => readSimulateResponse(counts((count, bin) => bin < 2 ? count + (bin === 0 ? 0.5 : -0.5) : count)))).toBe(code);
    const second = histogram.counts[1] ?? 0;
    expect(refusal(() => readSimulateResponse(counts((count, bin) => bin === 1 ? -1 : count + (bin === 0 ? second + 1 : 0))))).toBe(code);
    expect(refusal(() => readSimulateResponse({ ...live, spike_count: live.spike_count + 1 }))).toBe(code);
    // A run with intervals has all three fields, and a run without them has none.
    const none = { isi_mean_ms: null, isi_cv: null, isi_histogram: null };
    expect(refusal(() => readSimulateResponse(copy(none)))).toBe(code);
    expect(refusal(() => readSimulateResponse({ ...copy(none), spike_count: 1 }))).toBe("accepted");
    expect(refusal(() => readSimulateResponse({ ...copy(none), spike_count: 2 }))).toBe(code);
    expect(refusal(() => readSimulateResponse({ ...counts(() => 0), spike_count: 1 }))).toBe(code);
    // A field that is not there is refused in words, not met with an error of the page's own.
    const { edges, counts: binned } = histogram;
    expect(refusal(() => readSimulateResponse({ ...live, stats: { ...live.stats, isi_histogram: { edges } } }))).toBe(code);
    expect(refusal(() => readSimulateResponse({ ...live, stats: { ...live.stats, isi_histogram: { edges: edges.slice(0, 1) } } }))).toBe(code);
    expect(refusal(() => readSimulateResponse({ ...live, stats: { ...live.stats, isi_histogram: { counts: binned } } }))).toBe(code);
    const bare: Parameters<typeof readSimulateResponse>[0] = { ...live };
    delete bare.stats;
    expect(refusal(() => readSimulateResponse(bare))).toBe(code);
    // Two spikes make at least one interval, so a histogram that bins none does not fit the mean beside it.
    expect(refusal(() => readSimulateResponse(copy({ isi_histogram: { ...histogram, counts: histogram.counts.map(() => 0) } }))))
      .toBe(code);
    expect(refusal(() => readSimulateResponse(copy({ isi_mean_ms: 0 })))).toBe("accepted");
    await get().runCompare({ model_name: VECTOR_STATE_MODEL, params: {}, duration: 50 });
    const compared = get().compareResult;
    if (compared === null) throw new Error(`No live comparison: ${String(get().error)}`);
    // Each side is read on its own: a broken first run and a broken second run are each refused.
    const brokenA: DecodedCompareResponse = { ...structuredClone(compared), a: copy({ isi_histogram: null }) };
    const brokenB: DecodedCompareResponse = { ...structuredClone(compared), b: copy({ isi_histogram: null }) };
    expect(refusal(() => readCompareResponse(brokenA))).toBe(code);
    expect(refusal(() => readCompareResponse(brokenB))).toBe(code);
    expect(refusal(() => readCompareResponse(compared))).toBe("accepted");
  }, 120_000);

  it("refuses frequencies and per-frequency lists that break the contract", async () => {
    await liveSpikingRun();
    await get().runFreqResponse();
    const live = get().freqResult;
    if (live === null) throw new Error(`No live frequency response: ${String(get().error)}`);
    const copy = (change: Partial<FreqResponse>): FreqResponse => ({ ...structuredClone(live), ...change });
    const frequencies = live.frequencies_hz;
    expect(refusal(() => readFreqResponse(copy({ frequencies_hz: frequencies.slice(0, 2) }))))
      .toBe("frequency_response_frequencies_malformed");
    expect(refusal(() => readFreqResponse(copy({ frequencies_hz: [...frequencies].reverse() }))))
      .toBe("frequency_response_frequencies_malformed");
    expect(refusal(() => readFreqResponse(copy({ frequencies_hz: [Number.NaN, ...frequencies.slice(1)] }))))
      .toBe("frequency_response_frequencies_malformed");
    expect(refusal(() => readFreqResponse(copy({ frequencies_hz: [0, ...frequencies.slice(1)] }))))
      .toBe("frequency_response_frequencies_malformed");
    expect(refusal(() => readFreqResponse(copy({ frequencies_hz: [...frequencies.slice(0, -1), Number.POSITIVE_INFINITY] }))))
      .toBe("frequency_response_frequencies_malformed");
    // Every per-frequency list is checked: each one a value short, or a value too long, is refused, naming that list.
    const lists = ["rates", "modulation_hz", "gain", "phase_lag_deg", "phase_quantization_deg", "samples_per_period",
      "point_status", "vector_strength", "cycles"] as const;
    for (const list of lists) {
      const short = copy({});
      const values: readonly unknown[] | undefined = short[list];
      if (values === undefined) throw new Error(`The live answer has no ${list} list.`);
      Object.assign(short, { [list]: values.slice(1) });
      expect(refusal(() => readFreqResponse(short)), list).toBe(`frequency_response_${list}_length`);
      const long = copy({});
      Object.assign(long, { [list]: [...values, values[0]] });
      expect(refusal(() => readFreqResponse(long)), list).toBe(`frequency_response_${list}_length`);
    }
    const withoutStatus = copy({});
    delete withoutStatus.point_status;
    expect(refusal(() => readFreqResponse(withoutStatus))).toBe("frequency_response_point_status_length");
    expect(refusal(() => readFreqResponse(copy({})))).toBe("accepted");
  }, 180_000);
});
