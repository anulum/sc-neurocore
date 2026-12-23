// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The domains a phase plane is asked for, from runs of the live service

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "./candidateTestServer";
import { useStudioStore } from "./stores/studio";
import { studioNullclineRanges } from "./studioNullclineRanges";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = settings.requestHeaders;
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;

beforeAll(async () => {
  server = await startCandidateTestServer();
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  dom.happyDOM.setURL(server.origin);
}, 90_000);

beforeEach(() => {
  useStudioStore.setState({
    sourceMode: "ode", equations: ["dv/dt = -v + w + I", "dw/dt = -w"], odeInit: { v: 0, w: 1 }, odeParams: {},
    current: 5, duration: 20, dt: 0.5,
  });
});

afterEach(() => { useStudioStore.setState(initial, true); });

afterAll(async () => {
  settings.requestHeaders = original;
  await server?.stop();
});

/** Run the equations on the page to their end. */
async function run(): Promise<void> {
  await get().runSimulation();
  expect(get().error).toBeNull();
}

it("takes the range of the run on the page, with a margin on either side", async () => {
  await run();
  const { v = [], w = [] } = get().result?.states ?? {};
  expect([v.length, w.length]).toEqual([40, 40]);
  const ranges = studioNullclineRanges(get(), "v", "w");
  expect(ranges.v).toEqual([Math.min(...v) - 10, Math.max(...v) + 10]);
  expect(ranges.w).toEqual([Math.min(...w) - 0.5, Math.max(...w) + 0.5]);
}, 60_000);

it("takes fixed domains without a run of these settings", async () => {
  const fixed = { v: [-80, 40], w: [-2, 2] };
  expect(studioNullclineRanges(get(), "v", "w")).toEqual(fixed);
  await run();
  expect(studioNullclineRanges(get(), "v", "w")).not.toEqual(fixed);
  useStudioStore.setState({ current: 6 });
  expect(studioNullclineRanges(get(), "v", "w")).toEqual(fixed);
}, 60_000);

it("refuses a run that never leaves a value too large for the margin", async () => {
  // No spike, or its reset would bring v back.
  useStudioStore.setState({ equations: ["dv/dt = 0*v", "dw/dt = -w"], odeInit: { v: 1e20, w: 1 }, threshold: "w > 9", reset: "" });
  await run();
  expect(new Set(get().result?.states.v)).toEqual(new Set([1e20]));
  expect(() => studioNullclineRanges(get(), "v", "w")).toThrow("Current simulation cannot define a finite domain for v");
}, 60_000);

it("refuses a run without samples of a variable, or with one that is no number", async () => {
  await run();
  const { result } = get();
  if (result === null) throw new Error("The run left no result.");
  expect(() => studioNullclineRanges(get(), "v", "u")).toThrow("Current simulation has no samples for u");
  // No answer of the service holds such a sample; a trace held in the store is checked all the same.
  const states = { ...result.states, w: (result.states.w ?? []).map((value, index) => index === 7 ? Number.NaN : value) };
  expect(() => studioNullclineRanges({ ...get(), result: { ...result, states } }, "v", "w"))
    .toThrow("Current simulation has non-finite samples for w");
}, 60_000);
