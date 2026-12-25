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
import { PHASE_ROOM, roomAround } from "./plots/plotFrame";
import { useStudioStore } from "./stores/studio";
import { finiteDomain, studioNullclineRanges } from "./studioNullclineRanges";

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
    // No spike, or its reset would bring v back.
    threshold: "w > 9", reset: "",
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

it("takes the area that the phase portrait of the run on the page shows", async () => {
  await run();
  const { v = [], w = [] } = get().result?.states ?? {};
  expect([v.length, w.length]).toEqual([40, 40]);
  const ranges = studioNullclineRanges(get(), "v", "w");
  // The portrait leaves a twentieth of the range free on each side.
  for (const [range, values] of [[ranges.v, v], [ranges.w, w]] as const) {
    const [least, most] = [Math.min(...values), Math.max(...values)], room = (most - least) / 20;
    expect(range?.[0]).toBeCloseTo(least - room, 12);
    expect(range?.[1]).toBeCloseTo(most + room, 12);
  }
}, 60_000);

it("finds a nullcline in nearly every column of the grid when the voltage has no unit", async () => {
  // The oscillator of FitzHugh and Nagumo, whose voltage stays between -2 and 2.
  useStudioStore.setState({
    equations: ["dv/dt = v - v**3/3 - w + I", "dw/dt = 0.08*(v + 0.7 - 0.8*w)"], odeInit: { v: -1, w: -0.5 }, current: 0.5, duration: 200, dt: 0.1,
  });
  await run();
  await get().runNullclines();
  expect(get().error).toBeNull();
  const { grid, nullcline_0 } = get().nullclineResult ?? {};
  expect(grid?.x).toHaveLength(60);
  // The cubic leaves the portrait only near its two ends.
  expect(new Set(nullcline_0?.points.map(([v]) => v)).size).toBeGreaterThan(50);
}, 90_000);

it("takes fixed domains without a run of these settings", async () => {
  const fixed = { v: [-80, 40], w: [-2, 2] };
  expect(studioNullclineRanges(get(), "v", "w")).toEqual(fixed);
  await run();
  expect(studioNullclineRanges(get(), "v", "w")).not.toEqual(fixed);
  useStudioStore.setState({ current: 6 });
  expect(studioNullclineRanges(get(), "v", "w")).toEqual(fixed);
}, 60_000);

it("surrounds a value that a run never leaves, however large it is", async () => {
  useStudioStore.setState({ equations: ["dv/dt = 0*v", "dw/dt = -w"], odeInit: { v: 1e20, w: 1 } });
  await run();
  expect(new Set(get().result?.states.v)).toEqual(new Set([1e20]));
  expect(studioNullclineRanges(get(), "v", "w").v).toEqual([0.95e20, 1.05e20]);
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

it.each<[string, [number, number]]>([
  ["a lower end that is no number", [Number.NaN, 1]], ["an upper end that is no number", [0, Number.NaN]],
  ["a lower end without a bound", [-Infinity, 1]], ["an upper end without a bound", [0, Infinity]],
  ["no width", [3, 3]], ["its ends the wrong way round", [4, 3]],
])("refuses an axis with %s", (_name, axis) => {
  expect(() => finiteDomain("v", axis)).toThrow("Current simulation cannot define a finite domain for v");
});

it("has nothing to refuse in the area around any finite trace", () => {
  // Why no run reaches that refusal: also the least, the greatest and two neighbouring numbers get an axis with a width.
  const values = [0, 5e-324, 1e-300, 1, 1 + Number.EPSILON, 1e17, 1e17 + 16, 1e300, Number.MAX_VALUE];
  const signed = [...values.map((value) => -value), ...values];
  for (const least of signed) {
    for (const most of signed.filter((value) => value >= least)) {
      const axis = roomAround(least, most, PHASE_ROOM);
      expect(finiteDomain("v", axis)).toBe(axis);
      expect([axis[0] <= least, axis[1] >= most]).toEqual([true, true]);
    }
  }
});
