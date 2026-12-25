// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — a model whose step is in seconds beside everything of the page that counts milliseconds

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { exportNIR } from "../api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { networkNirExport } from "../networkNirExport";
import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "../studioAutoSimulation";
import { studioGraphRequest } from "../studioGraphRequests";
import { parseStudioJson } from "../studioJson";
import { useStudioStore } from "./studio";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;
/** The body of each request of the page, with its path, as it leaves. */
const asked: { path: string; body: unknown }[] = [];

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: async ({ request }) => {
      if (request.method === "POST") asked.push({ path: new URL(request.url).pathname, body: parseStudioJson(await request.clone().text()) });
      return undefined;
    },
  };
}, 90_000);

/** Wait until nothing runs any more, and nothing is about to. */
async function idle(): Promise<void> {
  await new Promise((resolve) => { setTimeout(resolve, STUDIO_AUTO_SIMULATE_DELAY_MS + 50); });
  await expect.poll(() => get().isSimulating || get().simulationQueued, { timeout: 60_000, interval: 25 }).toBe(false);
}

/** Open a model whose step of 0.0005 s lasts half a millisecond. */
beforeEach(async () => {
  await get().selectModel("JansenRitUnit");
  await idle();
  expect(get().modelDetail?.clock?.unit).toBe("s");
  useStudioStore.setState({ dt: 0.0005, duration: 20, current: 1 });
  asked.length = 0;
}, 90_000);

afterEach(async () => {
  await idle();
  await dom.happyDOM.waitUntilComplete();
  useStudioStore.setState(initial, true);
}, 90_000);

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server?.stop();
});

/** The last request to a path. */
const last = (path: string) => asked.filter((request) => request.path === path).at(-1)?.body;

describe("with a model whose step is in seconds", () => {
  it("a network runs, is checked and is exported with the same step in milliseconds", async () => {
    await get().addPopulation("excitatory");
    await get().simulateGraphAction();
    expect(get().error).toBeNull();
    expect(get().graphSimResult).toMatchObject({ dt: 0.5, n_steps: 40 });
    expect(last("/api/graph/simulate")).toMatchObject({ dt: 0.5, duration: 20 });

    await get().validateGraphAction();
    expect(last("/api/graph/validate")).toMatchObject({ dt: 0.5, duration: 20 });
    expect(get().graphErrors).toEqual([]);
  }, 90_000);

  it("a new connection gets the weight that suits the step of the network", async () => {
    await get().addPopulation("excitatory");
    await get().addPopulation("excitatory");
    const [first = "", second = ""] = get().graphPopulations.map(({ id }) => id);
    await get().addProjection(first, second);
    const inSeconds = get().graphProjections[0]?.weight;
    useStudioStore.setState({ sourceMode: "ode", dt: 0.5 });
    await get().addProjection(second, first);
    expect(inSeconds).toBeGreaterThan(0);
    expect(get().graphProjections[1]?.weight).toBe(inSeconds);
  }, 90_000);

  it("a file of a network sets its own step, and Undo gives back the one before, whatever is open by then", async () => {
    await get().addPopulation("excitatory");
    const { blob, filename } = networkNirExport(await exportNIR(studioGraphRequest(get().graphPopulations, [], 50, 0.25, 42)));
    await get().importGraphNIR(new File([await blob.arrayBuffer()], filename));
    expect(get()).toMatchObject({ dt: 0.00025, duration: 50, seed: 42 });
    await get().validateGraphAction();
    expect(last("/api/graph/validate")).toMatchObject({ dt: 0.25, duration: 50, seed: 42 });

    get().undoGraphEdit();
    expect(get()).toMatchObject({ dt: 0.0005, duration: 20 });
    get().redoGraphEdit();
    expect(get().dt).toBe(0.00025);

    useStudioStore.setState({ sourceMode: "ode" });
    get().undoGraphEdit();
    expect(get().dt).toBe(0.5);
  }, 90_000);

  it("a result of a network goes when its step becomes another time, though its number stays", async () => {
    await get().addPopulation("excitatory");
    await get().simulateGraphAction();
    expect(get().graphSimResult).not.toBeNull();
    useStudioStore.setState({ sourceMode: "ode" });
    expect(get().graphSimResult).toBeNull();
  }, 90_000);

  it("samples without a time are as far apart as those of the run beside them", async () => {
    await get().runSimulation();
    expect(get().result?.dt).toBe(0.5);
    await get().importCSV(Array.from({ length: 12 }, (_, i) => i - 60).join("\n"));
    expect(get().importedTrace?.time.slice(0, 3)).toEqual([0, 0.5, 1]);
  }, 90_000);
});

it("samples without a time follow a model that makes many small steps in one", async () => {
  await get().selectModel("HodgkinHuxleyNeuron");
  await idle();
  expect(get()).toMatchObject({ dt: 0.01, result: { dt: 1 } });
  await get().importCSV(Array.from({ length: 12 }, (_, i) => i - 60).join("\n"));
  expect(get().importedTrace?.time.slice(0, 3)).toEqual([0, 1, 2]);
}, 90_000);
