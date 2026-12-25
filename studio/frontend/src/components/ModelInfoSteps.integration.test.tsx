// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the panel's step count beside the steps that the service made

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "../studioAutoSimulation";
import ModelInfo from "./ModelInfo";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = settings.requestHeaders;
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;
let host: HTMLElement;
let root: Root;

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
}, 90_000);

beforeEach(() => {
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  root.render(<ModelInfo />);
});

/** Wait until nothing runs any more, and nothing is about to. */
async function idle(): Promise<void> {
  await new Promise((resolve) => { setTimeout(resolve, STUDIO_AUTO_SIMULATE_DELAY_MS + 50); });
  await expect.poll(() => get().isSimulating || get().simulationQueued, { timeout: 60_000, interval: 25 }).toBe(false);
}

afterEach(async () => {
  await idle();
  await dom.happyDOM.waitUntilComplete();
  root.unmount();
  host.remove();
  useStudioStore.setState(initial, true);
}, 90_000);

afterAll(async () => {
  settings.requestHeaders = original;
  await server?.stop();
});

/** What stands beside "steps:". */
const steps = () => [...host.querySelectorAll(".info-item")]
  .find((item) => item.querySelector(".info-label")?.textContent === "steps:")?.querySelector(".info-value")?.textContent;

describe("the step count of the panel", () => {
  it.each([
    ["LapicqueNeuron", 0.01, 2.3, 230],
    ["HodgkinHuxleyNeuron", 0.01, 100, 100],
    ["JansenRitUnit", 0.0001, 100, 1000],
    ["AstrocyteModel", 0.0041, 82, 20],
    ["AiharaMapNeuron", 0.1, 100, 1000],
  ])("is what the service makes of %s with a step of %d in %d ms", async (name, dt, duration, count) => {
    await get().selectModel(name);
    await idle();
    useStudioStore.setState({ dt, duration });
    await get().runSimulation();
    const { error, result } = get();
    expect([error, result?.n_steps]).toEqual([null, count]);
    await expect.poll(steps).toBe(count.toLocaleString());
  }, 120_000);

  it("is what the service makes of typed equations, and goes on where the service refuses the run", async () => {
    useStudioStore.setState({
      sourceMode: "ode", equations: ["dv/dt = -v / 10 + I"], threshold: "v > 1", reset: "v = 0", odeParams: {}, odeInit: { v: 0 },
      dt: 0.01, duration: 2.3, current: 0.5,
    });
    await get().runSimulation();
    expect([get().error, get().result?.n_steps]).toEqual([null, 230]);
    await expect.poll(steps).toBe("230");

    useStudioStore.setState({ duration: 1000.01 });
    await get().runSimulation();
    expect(get().error).toContain("100001 steps exceed the synchronous limit of 100000");
    await expect.poll(steps).toBe(`${(100_001).toLocaleString()} · a run may take ${(100_000).toLocaleString()}`);
  }, 120_000);
});
