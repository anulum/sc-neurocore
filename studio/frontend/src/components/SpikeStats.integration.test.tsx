// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The spike statistics of runs of the live service

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import SpikeStats from "./SpikeStats";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = settings.requestHeaders;
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;
let host: HTMLElement;
let root: Root;

beforeAll(async () => {
  Reflect.set(globalThis, "IS_REACT_ACT_ENVIRONMENT", true);
  server = await startCandidateTestServer();
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  dom.happyDOM.setURL(server.origin);
}, 90_000);

beforeEach(() => {
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  // A leaky integrator that fires as long as its drive is above the threshold.
  useStudioStore.setState({
    sourceMode: "ode", equations: ["dv/dt = (-v + I)/10"], threshold: "v > 1", reset: "v = 0", odeInit: { v: 0 }, odeParams: {},
    duration: 200, dt: 0.5,
  });
  act(() => { root.render(<SpikeStats />); });
});

afterEach(() => {
  act(() => { root.unmount(); });
  host.remove();
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  settings.requestHeaders = original;
  Reflect.deleteProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT");
  await server?.stop();
});

/** Each number of the panel with its label. */
const numbers = () => Array.from(host.querySelectorAll(".info-item"), ({ textContent }) => textContent);

it("shows the service's numbers of a firing neuron, and opens its interval histogram", async () => {
  useStudioStore.setState({ current: 2 });
  await act(async () => { await get().runSimulation(); });
  expect(get().error).toBeNull();
  const { result } = get();
  const { rate_hz, isi_mean_ms, isi_cv } = result?.stats ?? {};
  expect(result?.spike_count).toBeGreaterThan(5);
  expect(numbers()).toEqual([
    `spikes:${String(result?.spike_count)}`, `rate:${String(rate_hz)} Hz`, `ISI:${String(isi_mean_ms)} ms`, `CV:${String(isi_cv)}`,
  ]);
  const histogram = host.querySelector("button");
  expect(histogram?.textContent).toBe("View ISI histogram →");
  act(() => { histogram?.click(); });
  expect(get().activeTab).toBe("isi");
}, 60_000);

it("has no interval to speak of in a silent neuron, and no histogram to open", async () => {
  useStudioStore.setState({ current: 0.5 });
  await act(async () => { await get().runSimulation(); });
  expect(get().error).toBeNull();
  expect(numbers()).toEqual(["spikes:0", "rate:0 Hz"]);
  expect(host.querySelector("button")).toBeNull();
}, 60_000);
