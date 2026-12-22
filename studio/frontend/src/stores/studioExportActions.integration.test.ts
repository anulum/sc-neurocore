// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio experiment exports against the live service: what each sends, saves, and when it waits
// @vitest-environment happy-dom

import { resolveObjectURL } from "node:buffer";
import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "../studioAutoSimulation";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "./studio";
import type { StudioState } from "./studioTypes";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const navigation = dom.happyDOM.settings.navigation;
const original = {
  headers: settings.requestHeaders, interceptor: settings.interceptor,
  navigation: { main: navigation.disableMainFrameNavigation, fallback: navigation.disableFallbackToSetURL },
};
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;

/** Every request the page starts, as method and path, with the body of each POST; recorded as it leaves. */
const requests: { line: string; body: string | null }[] = [];
/** A reply the test holds back until it says so; the reply itself is not changed. */
let hold: { path: string; arrived: () => void; gate: Promise<void>; release: () => void } | null = null;

/** One file the page saved, with its bytes read while its URL was live. */
interface Saved { name: string; type: string; bytes: Promise<string> | null }
const saved: Saved[] = [];
const watch = (event: Event) => {
  const anchor = event.target;
  if (!(anchor instanceof HTMLAnchorElement) || anchor.download === "") return;
  const payload = resolveObjectURL(anchor.href);
  saved.push({ name: anchor.download, type: payload?.type ?? "", bytes: payload === undefined ? null : payload.text() });
};

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: async ({ request }) => {
      const line = `${request.method} ${new URL(request.url).pathname}`;
      requests.push({ line, body: request.method === "POST" ? await request.clone().text() : null });
    },
    afterAsyncResponse: async ({ request }) => {
      const held = hold;
      if (held !== null && new URL(request.url).pathname === held.path) { held.arrived(); await held.gate; }
    },
  };
  // A download link saves a file and leaves the page where it is; this DOM would otherwise follow it.
  navigation.disableMainFrameNavigation = true;
  navigation.disableFallbackToSetURL = true;
  document.addEventListener("click", watch, true);
}, 90_000);

beforeEach(() => { requests.length = 0; saved.length = 0; });
afterEach(async () => {
  hold?.release();
  hold = null;
  // An edit near the end of the case may have scheduled its own run; let it start before waiting for the Studio.
  await new Promise((resolve) => { setTimeout(resolve, STUDIO_AUTO_SIMULATE_DELAY_MS); });
  // A simulation queued during the case would otherwise run in the next one.
  await expect.poll(() => get().isSimulating || get().simulationQueued, { timeout: 30_000, interval: 50 }).toBe(false);
  useStudioStore.setState(initial, true);
}, 60_000);

afterAll(async () => {
  document.removeEventListener("click", watch, true);
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  navigation.disableMainFrameNavigation = original.navigation.main;
  navigation.disableFallbackToSetURL = original.navigation.fallback;
  await server?.stop();
});

/**
 * Choose a catalogue model through the store and wait for its details and first run.
 *
 * @param name - The model.
 */
async function chooseModel(name: string): Promise<void> {
  await get().selectModel(name);
  await expect.poll(() => get().result?.model_name ?? null, { timeout: 30_000, interval: 50 }).toBe(name);
  await expect.poll(() => get().isSimulating, { timeout: 30_000, interval: 50 }).toBe(false);
}

/**
 * Change the run's duration as the duration control does, and wait for the run it starts.
 *
 * @param ms - The new duration.
 */
async function runFor(ms: number): Promise<void> {
  get().setDuration(ms);
  await expect.poll(() => get().result?.experiment?.steps.duration_requested_ms ?? null, { timeout: 30_000, interval: 50 }).toBe(ms);
  await expect.poll(() => get().isSimulating, { timeout: 30_000, interval: 50 }).toBe(false);
}

/**
 * The page's own POST of a body to a route, answered by the service.
 *
 * @param path - The route.
 * @param body - The JSON text the store sent.
 * @returns The service's answer.
 */
async function serviceAnswer(path: string, body: string): Promise<unknown> {
  const response = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body });
  expect(response.ok).toBe(true);
  return response.json() as Promise<unknown>;
}

/** The three server exports: how each starts and the route it posts to. */
const SERVER_EXPORTS = [
  ["the Python script", (s: StudioState) => s.runCodegen(), "/api/codegen"],
  ["the replay pack", (s: StudioState) => s.exportReplayPack(), "/api/export/replay-pack"],
  ["the replay notebook", (s: StudioState) => s.exportReplayNotebook(), "/api/export/replay-notebook"],
] as const;

describe("exports that go to the server", () => {
  it.each(SERVER_EXPORTS)("%s waits until the chosen model's details have arrived", async (_, start, route) => {
    await chooseModel("AdExNeuron");
    let arrived!: () => void;
    const reached = new Promise<void>((resolve) => { arrived = resolve; });
    let release!: () => void;
    const gate = new Promise<void>((resolve) => { release = resolve; });
    hold = { path: "/api/models/Izhikevich2007Neuron", arrived, gate, release };
    const choosing = get().selectModel("Izhikevich2007Neuron");
    await reached;
    expect(get().selectedModelName).toBe("Izhikevich2007Neuron");
    await start(get());
    expect(get().error).toBe("Selected model is still loading");
    expect(requests.filter((request) => request.line === `POST ${route}`)).toStrictEqual([]);
    expect(saved).toStrictEqual([]);
    release();
    await choosing;
  }, 120_000);

  it.each(SERVER_EXPORTS)("%s names the refusal of a service that is gone", async (_, start, route) => {
    const running = await startCandidateTestServer();
    const origin = window.location.href;
    await running.stop();
    dom.happyDOM.setURL(running.origin);
    try {
      let refusal = "";
      try {
        await fetch(route, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
      } catch (error: unknown) {
        if (error instanceof Error) refusal = error.message;
      }
      expect(refusal).not.toBe("");
      useStudioStore.setState({ sourceMode: "ode" });
      await start(get());
      expect(get().error).toBe(refusal);
      expect(saved).toStrictEqual([]);
    } finally {
      dom.happyDOM.setURL(origin);
    }
  }, 120_000);
});

describe("the Python script", () => {
  it("sends the chosen experiment and shows the script, one-liner, replay script and digest the service wrote for it", async () => {
    await chooseModel("AdExNeuron");
    await runFor(250);
    await get().runCodegen();
    expect(get().error).toBeNull();
    const sent = requests.filter((request) => request.line === "POST /api/codegen");
    expect(sent).toHaveLength(1);
    const body = sent[0]?.body ?? "";
    expect(JSON.parse(body)).toMatchObject({ mode: "model", model_name: "AdExNeuron", duration: 250 });
    const answer = await serviceAnswer("/api/codegen", body);
    expect(answer).toMatchObject({
      script: get().codeScript, oneliner: get().codeOneliner, replay_script: get().codeReplayScript,
      experiment_sha256: get().codeExperimentSha256,
    });
    expect(get().activeTab).toBe("code");
  }, 120_000);

  it("drops the script of an equation that can no longer be identified when it arrives", async () => {
    useStudioStore.setState({ sourceMode: "ode" });
    let arrived!: () => void;
    const reached = new Promise<void>((resolve) => { arrived = resolve; });
    let release!: () => void;
    const gate = new Promise<void>((resolve) => { release = resolve; });
    hold = { path: "/api/codegen", arrived, gate, release };
    const writing = get().runCodegen();
    await reached;
    get().setEquations([`dv/dt = -v ${String.fromCharCode(0xd800)}`]);
    release();
    await expect(writing).resolves.toBeUndefined();
    expect(get().codeExperimentKey).toBeNull();
    expect(requests.filter((request) => request.line === "POST /api/codegen")).toHaveLength(1);
  }, 120_000);
});

describe("the replay pack and notebook", () => {
  it("saves the replay pack the service sealed for the chosen experiment, named by its identity", async () => {
    await chooseModel("AdExNeuron");
    await runFor(250);
    await get().exportReplayPack();
    expect(get().error).toBeNull();
    expect(saved).toHaveLength(1);
    const [file] = saved;
    const text = await file?.bytes;
    if (file === undefined || text === undefined || text === null) throw new Error("No replay pack was saved.");
    const pack: unknown = JSON.parse(text);
    if (typeof pack !== "object" || pack === null || !("experiment_identity_sha256" in pack)
      || typeof pack.experiment_identity_sha256 !== "string" || !("request" in pack)) {
      throw new Error("The saved file is not a replay pack.");
    }
    expect(pack.request).toMatchObject({ name: "AdExNeuron", duration: 250 });
    expect(file.name).toBe(`replay_AdExNeuron_${pack.experiment_identity_sha256.slice(0, 12)}.json`);
    const body = requests.find((request) => request.line === "POST /api/export/replay-pack")?.body ?? "";
    expect(await serviceAnswer("/api/export/replay-pack", body)).toMatchObject({
      experiment_identity_sha256: pack.experiment_identity_sha256,
    });
  }, 120_000);

  it.each([
    ["a catalogue model", async () => { await chooseModel("AdExNeuron"); }, "AdExNeuron-replay.ipynb"],
    ["ODE equations", () => { useStudioStore.setState({ sourceMode: "ode" }); return Promise.resolve(); }, "equations-replay.ipynb"],
  ] as const)("saves the replay notebook of %s under its own name, as notebook JSON", async (_, choose, filename) => {
    await choose();
    await get().exportReplayNotebook();
    expect(get().error).toBeNull();
    expect(saved.map((file) => [file.name, file.type])).toStrictEqual([[filename, "application/x-ipynb+json"]]);
    const text = await saved[0]?.bytes;
    if (text === undefined || text === null) throw new Error("No notebook was saved.");
    const notebook: unknown = JSON.parse(text);
    expect(notebook).toMatchObject({ nbformat: 4 });
    const body = requests.find((request) => request.line === "POST /api/export/replay-notebook")?.body ?? "";
    const answer = await serviceAnswer("/api/export/replay-notebook", body);
    expect(answer).toMatchObject({ nbformat: 4 });
    expect(notebook).toMatchObject({ cells: expect.any(Array) as unknown });
  }, 120_000);
});

describe("the trace", () => {
  it.each([
    ["JSON", (s: StudioState) => { s.exportData(); }, ".json", "application/json"],
    ["CSV", (s: StudioState) => { s.exportCSV(); }, ".csv", "text/csv"],
    ["SVG", (s: StudioState) => { s.exportSVG(); }, ".svg", "image/svg+xml"],
  ] as const)("of the chosen model's run is saved as %s", async (_, start, extension, type) => {
    await chooseModel("AdExNeuron");
    start(get());
    expect(saved).toHaveLength(1);
    const [file] = saved;
    if (file === undefined) throw new Error("No trace was saved.");
    expect(file.name.endsWith(extension)).toBe(true);
    expect(file.name).toContain("AdExNeuron");
    expect(file.type.startsWith(type)).toBe(true);
    expect((await file.bytes)?.length ?? 0).toBeGreaterThan(0);
  }, 120_000);
});
