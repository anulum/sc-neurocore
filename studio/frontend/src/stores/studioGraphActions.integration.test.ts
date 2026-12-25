// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The network's editing actions on the live service

// @vitest-environment happy-dom

import { resolveObjectURL } from "node:buffer";
import { once } from "node:events";
import { createServer } from "node:net";
import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { exportNIR, fetchGraphModels } from "../api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { networkNirExport } from "../networkNirExport";
import { STUDIO_BUSY_REFUSAL } from "../studioAnalysisState";
import { studioGraphRequest } from "../studioGraphRequests";
import { useStudioStore } from "./studio";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const navigation = dom.happyDOM.settings.navigation;
const original = {
  headers: settings.requestHeaders, interceptor: settings.interceptor,
  main: navigation.disableMainFrameNavigation, fallback: navigation.disableFallbackToSetURL,
};
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
/** The id of the session that the page shows under a name. */
const sessionId = (name: string) => get().savedSessions.find((session) => session.name === name)?.id ?? "not on view";

let server: CandidateTestServer | undefined;
/** An address nobody listens on: every connection to it is refused. */
let gone = "";
/** The files the page has saved, each read while its address was live. */
const saved: { name: string; bytes: Promise<Buffer> }[] = [];
const noteSaved = (event: Event) => {
  const link = event.target;
  if (!(link instanceof HTMLAnchorElement) || link.download === "") return;
  const payload = resolveObjectURL(link.href);
  if (payload === undefined) throw new Error("The link's address was gone before the click.");
  saved.push({ name: link.download, bytes: payload.arrayBuffer().then((bytes) => Buffer.from(bytes)) });
};
/** What the page has asked the hardware pipeline to run. */
const pipelineRequests: unknown[] = [];
/** The requests the page has sent, by method and address. */
const requests: string[] = [];
/** The answers to keep from the page, by request. */
const holds = new Map<string, { arrived: () => void; gate: Promise<void> }>();
/** Lets every kept answer through; called again after each case, so a failed one leaves none behind. */
const releases: (() => void)[] = [];

const PROJECTION = "POST /api/graph/projection";
const SIMULATE = "POST /api/graph/simulate";
const PIPELINE = "POST /api/pipeline/run";
const asked = (line: string) => requests.filter((one) => one === line).length;

beforeAll(async () => {
  const listener = createServer().listen(0, "127.0.0.1");
  await once(listener, "listening");
  const address = listener.address();
  if (address === null || typeof address === "string") throw new Error("No port was given out.");
  gone = `http://127.0.0.1:${String(address.port)}`;
  listener.close();
  await once(listener, "close");
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  // A download link saves a file and leaves the page where it is; this DOM would otherwise follow it.
  navigation.disableMainFrameNavigation = true;
  navigation.disableFallbackToSetURL = true;
  document.addEventListener("click", noteSaved, true);
  const lineOf = (request: { method: string; url: string }) => `${request.method} ${new URL(request.url).pathname}`;
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: async ({ request }) => {
      requests.push(lineOf(request));
      if (lineOf(request) === PIPELINE) pipelineRequests.push(JSON.parse(await request.clone().text()));
      return undefined;
    },
    afterAsyncResponse: async ({ request }) => {
      const held = holds.get(lineOf(request));
      if (held === undefined) return;
      holds.delete(lineOf(request));
      held.arrived();
      await held.gate;
    },
  };
}, 90_000);

beforeEach(() => { requests.length = 0; pipelineRequests.length = 0; saved.length = 0; });
afterEach(async () => {
  for (const release of releases.splice(0)) release();
  dom.happyDOM.setURL(server?.origin ?? "");
  await dom.happyDOM.waitUntilComplete();
  useStudioStore.setState(initial, true);
});
afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  navigation.disableMainFrameNavigation = original.main;
  navigation.disableFallbackToSetURL = original.fallback;
  document.removeEventListener("click", noteSaved, true);
  await server?.stop();
});

/**
 * Keep the next answer to a request from the page.
 *
 * @param line - The request's method and address.
 * @returns How to wait until the service has answered, and how to let the answer through.
 */
function holdAnswer(line: string): { answered: Promise<void>; release: () => void } {
  let release!: () => void;
  const gate = new Promise<void>((resolve) => { release = resolve; });
  releases.push(release);
  const answered = new Promise<void>((resolve) => { holds.set(line, { arrived: resolve, gate }); });
  return { answered, release };
}

/**
 * Add one population of each given model.
 *
 * @param models - Names from the catalogue, or any other.
 * @returns The populations' identities, in the same order.
 */
async function populationsOf(...models: string[]): Promise<string[]> {
  for (const model of models) {
    await get().addPopulation("excitatory");
    const id = get().graphPopulations.at(-1)?.id;
    if (id === undefined) throw new Error(`No population: ${String(get().error)}`);
    get().updatePopulation(id, { model });
  }
  return get().graphPopulations.map((population) => population.id);
}

/**
 * Take the service away and read the reason the page is given for it.
 *
 * @param route - The network route the page is about to ask.
 * @returns The reason.
 */
async function loseTheService(route: string): Promise<string> {
  dom.happyDOM.setURL(gone);
  const failure = await fetchGraphModels().then(() => null, (error: unknown) => error);
  if (!(failure instanceof Error) || failure.message === "") throw new Error("The lost service gave no reason.");
  return failure.message.replace("/api/graph/models", `/api/graph/${route}`);
}

const contractOf = (model: string) => `GET /api/graph/models/${model}`;
const shown = () => get().populationModelContract?.model ?? null;
/**
 * Wait until the editor holds a model's contract.
 *
 * @param model - The model.
 */
const shows = (model: string) => expect.poll(shown, { timeout: 30_000, interval: 10 }).toBe(model);

describe("the contract of the selected population's model", () => {
  const [SLOW, FAST, UNKNOWN] = ["AdExNeuron", "AdaptiveThresholdIFNeuron", "NoSuchNeuron"] as const;

  it("stays with the population selected last when an earlier answer arrives after it", async () => {
    const [slow = "", fast = ""] = await populationsOf(SLOW, FAST);
    const answer = holdAnswer(contractOf(SLOW));
    get().selectPopulation(slow);
    await answer.answered;
    get().selectPopulation(fast);
    await shows(FAST);
    answer.release();
    await dom.happyDOM.waitUntilComplete();
    expect(shown()).toBe(FAST);
  }, 60_000);

  it("stays when the reader has gone back to the model already shown", async () => {
    const [slow = "", fast = ""] = await populationsOf(SLOW, FAST);
    get().selectPopulation(fast);
    await shows(FAST);
    const answer = holdAnswer(contractOf(SLOW));
    get().selectPopulation(slow);
    await answer.answered;
    get().selectPopulation(fast);
    answer.release();
    await dom.happyDOM.waitUntilComplete();
    expect(shown()).toBe(FAST);
    expect(requests.filter((line) => line === contractOf(FAST))).toHaveLength(1);
  }, 60_000);

  it("does not report an earlier model's refusal over the one shown", async () => {
    const [unknown = "", fast = ""] = await populationsOf(UNKNOWN, FAST);
    const answer = holdAnswer(contractOf(UNKNOWN));
    get().selectPopulation(unknown);
    await answer.answered;
    get().selectPopulation(fast);
    await shows(FAST);
    answer.release();
    await dom.happyDOM.waitUntilComplete();
    expect(shown()).toBe(FAST);
    expect(get().error).toBeNull();
  }, 60_000);

  it("follows a model chosen in the editor, and only for the population it shows", async () => {
    const [edited = "", other = ""] = await populationsOf(SLOW, SLOW);
    get().selectPopulation(edited);
    await shows(SLOW);
    get().updatePopulation(edited, { model: FAST });
    await shows(FAST);
    requests.length = 0;
    get().updatePopulation(edited, { count: 12 });
    get().updatePopulation(other, { model: "AlphaMotorNeuron" });
    await dom.happyDOM.waitUntilComplete();
    expect(requests).toEqual([]);
    expect(shown()).toBe(FAST);
  }, 60_000);

  it("is not asked for when no population, or one the network does not hold, is selected", async () => {
    const [first = ""] = await populationsOf("AdExNeuron");
    get().selectProjection("projection");
    get().selectPopulation(null);
    expect(get()).toMatchObject({ selectedPopulationId: null, selectedProjectionId: null });
    get().selectPopulation(`${first}-gone`);
    expect(get().selectedPopulationId).toBe(`${first}-gone`);
    await dom.happyDOM.waitUntilComplete();
    expect(requests.filter((line) => line.startsWith("GET "))).toEqual([]);
  }, 60_000);

  it("offers no parameters, and says why, when the service knows no such model", async () => {
    const [known = "", unknown = ""] = await populationsOf(FAST, UNKNOWN);
    get().selectPopulation(known);
    await shows(FAST);
    get().selectPopulation(unknown);
    await expect.poll(() => get().error, { timeout: 30_000, interval: 10 }).toMatch(/NoSuchNeuron/);
    expect(shown()).toBeNull();
  }, 60_000);
});

describe("what the service refuses about the network", () => {
  const CHECK = "POST /api/graph/validate";
  const refused = () => get().graphIssues.map(({ id, attribute }) => `${String(id)}.${attribute}`);
  const refuses = (...issues: string[]) => expect.poll(refused, { timeout: 30_000, interval: 10 }).toEqual(issues);

  /**
   * Add two populations and have the first one's neuron count refused.
   *
   * @returns The refused population's identity and the other one's.
   */
  async function refusedPopulation(): Promise<[string, string]> {
    const [first = "", second = ""] = (await populationsOf("AdExNeuron", "AdExNeuron")).slice(-2);
    get().updatePopulation(first, { count: 0 });
    await get().validateGraphAction();
    expect(refused()).toEqual([`${first}.count`]);
    return [first, second];
  }

  it("is the answer about the last edit when an earlier one arrives after it", async () => {
    const [first = ""] = await populationsOf("AdExNeuron");
    const answer = holdAnswer(CHECK);
    get().updatePopulation(first, { count: 0 });
    const earlier = get().validateGraphAction();
    await answer.answered;
    get().updatePopulation(first, { count: 5 });
    await get().validateGraphAction();
    answer.release();
    await earlier;
    expect(refused()).toEqual([]);
    expect(get().graphErrors).toEqual([]);
    expect(asked(CHECK)).toBe(2);
  }, 60_000);

  it("is asked about again when the network changed while the service was answering", async () => {
    const [first = "", second = ""] = await populationsOf("AdExNeuron", "AdExNeuron");
    get().updatePopulation(second, { count: 0 });
    get().updatePopulation(first, { count: 0 });
    const answer = holdAnswer(CHECK);
    const check = get().validateGraphAction();
    await answer.answered;
    get().undoGraphEdit();
    answer.release();
    await check;
    expect(refused()).toEqual([`${second}.count`]);
  }, 60_000);

  it.each([
    ["the edit is undone", () => { get().undoGraphEdit(); }],
    ["the population is removed", (id: string) => { get().removePopulation(id); }],
  ])("goes once %s", async (_, change) => {
    const [first] = await refusedPopulation();
    change(first);
    await refuses();
    expect(get().graphErrors).toEqual([]);
  }, 60_000);

  it.each([
    ["duration", "its control has", () => { get().setDuration(0); }, () => { get().setDuration(5); }],
    ["dt", "its control has", () => { get().setDt(0); }, () => { get().setDt(0.1); }],
    // The model brings a time step of its own.
    ["dt", "a chosen model has", () => { get().setDt(0); }, () => { void get().selectModel("AdExNeuron"); }],
  ] as const)("about the run's %s goes once %s changed it", async (setting, _, spoil, change) => {
    await populationsOf("AdExNeuron");
    spoil();
    await get().validateGraphAction();
    expect(get().graphErrors).toEqual([expect.stringContaining(`Graph ${setting} must be`)]);
    change();
    await expect.poll(() => get().graphErrors, { timeout: 30_000, interval: 10 }).toEqual([]);
    expect(get().graphIssues).toEqual([]);
  }, 60_000);

  it("is not asked about again for a population that only moves on the canvas", async () => {
    const [first] = await refusedPopulation();
    requests.length = 0;
    get().updatePopulation(first, { position: { x: 40, y: 80 } });
    await dom.happyDOM.waitUntilComplete();
    expect(requests).toEqual([]);
    expect(refused()).toEqual([`${first}.count`]);
  }, 60_000);

  it("goes with the projection it was about", async () => {
    const [first = "", second = ""] = await populationsOf("AdExNeuron", "AdExNeuron");
    await get().addProjection(first, second);
    const projection = get().graphProjections[0]?.id ?? "";
    get().updateProjection(projection, { delay: -1 });
    await get().validateGraphAction();
    expect(refused()).toEqual([`${projection}.delay`]);
    get().removeProjection(projection);
    await refuses();
  }, 60_000);

  it("goes with the network an imported file replaces", async () => {
    await get().addPopulation("excitatory");
    const { graphPopulations, graphProjections, duration, dt, seed } = get();
    const exported = await exportNIR(studioGraphRequest(graphPopulations, graphProjections, duration, dt, seed));
    const { blob, filename } = networkNirExport(exported);
    const [first] = await refusedPopulation();
    await get().importGraphNIR(new File([await blob.arrayBuffer()], filename));
    expect(get().graphPopulations.some(({ id }) => id === first)).toBe(false);
    expect(get().graphPopulations).toHaveLength(1);
    await refuses();
    expect(get().graphErrors).toEqual([]);
  }, 60_000);

  it("comes back with the edit that is redone", async () => {
    const [first, second] = await refusedPopulation();
    get().updatePopulation(second, { count: 0 });
    await get().validateGraphAction();
    get().undoGraphEdit();
    await refuses(`${first}.count`);
    get().redoGraphEdit();
    await refuses(`${first}.count`, `${second}.count`);
  }, 60_000);

  it("stays on view, with the reason, when the service cannot be asked again", async () => {
    const [first] = await refusedPopulation();
    get().updatePopulation(first, { count: 5 });
    const reason = await loseTheService("validate");
    await get().validateGraphAction();
    expect(get().error).toBe(reason);
    expect(refused()).toEqual([`${first}.count`]);
  }, 60_000);

  it("leaves nothing behind on a network that is empty again", async () => {
    const [first, second] = await refusedPopulation();
    get().removePopulation(second);
    get().removePopulation(first);
    await dom.happyDOM.waitUntilComplete();
    expect(get().graphErrors).toEqual([]);
  }, 60_000);

  it("is dropped, not asked about again, when a saved session is opened", async () => {
    const [first = ""] = await populationsOf("AdExNeuron");
    get().saveSession("sound network");
    get().updatePopulation(first, { count: 0 });
    await get().validateGraphAction();
    expect(refused()).toEqual([`${first}.count`]);
    requests.length = 0;
    get().loadSession(sessionId("sound network"));
    await dom.happyDOM.waitUntilComplete();
    expect(asked(CHECK)).toBe(0);
    expect(get().graphErrors).toEqual([]);
    get().deleteSession(sessionId("sound network"));
  }, 60_000);

  it("stays with the workspace it was about when another one is opened", async () => {
    await populationsOf("AdExNeuron");
    get().saveSession("sound network");
    get().loadSession(sessionId("sound network"));
    const [first = ""] = get().graphPopulations.map((population) => population.id);
    get().updatePopulation(first, { count: 0 });
    await get().validateGraphAction();
    expect(refused()).toEqual([`${first}.count`]);
    const answer = holdAnswer(CHECK);
    const check = get().validateGraphAction();
    await answer.answered;
    get().loadSession(sessionId("sound network"));
    expect(get().graphErrors).toEqual([]);
    answer.release();
    await check;
    expect(get().graphErrors).toEqual([]);
    expect(refused()).toEqual([]);
    get().deleteSession(sessionId("sound network"));
  }, 60_000);
});

describe("the models a population may use", () => {
  it("are those the service offers", async () => {
    await get().loadGraphModels();
    expect(get().error).toBeNull();
    expect(get().graphModels).toContain("AdExNeuron");
    expect(get().graphModels).toEqual(await fetchGraphModels());
  }, 60_000);

  it("stay as they were, and the reader is told, when the list cannot be loaded", async () => {
    await get().loadGraphModels();
    const before = get().graphModels;
    const reason = await loseTheService("models");
    await get().loadGraphModels();
    expect(get()).toMatchObject({ graphModelsError: reason, error: null });
    expect(get().graphModels).toBe(before);
  }, 60_000);
});

describe("projections", () => {
  it("are not asked for from a population the network does not hold", async () => {
    const [target = ""] = await populationsOf("AdExNeuron");
    await get().addProjection("missing", target);
    expect(get().error).toBe("Source population missing not found");
    expect(asked(PROJECTION)).toBe(0);
  }, 60_000);

  it("join the two populations with the sign of the source, and go with an undo", async () => {
    await get().addPopulation("excitatory");
    await get().addPopulation("inhibitory");
    const [excitatory = "", inhibitory = ""] = get().graphPopulations.map(({ id }) => id);
    await get().addProjection(excitatory, inhibitory);
    await get().addProjection(inhibitory, excitatory);
    const [out, back] = get().graphProjections;
    expect(out).toMatchObject({ source: excitatory, target: inhibitory });
    expect(back).toMatchObject({ source: inhibitory, target: excitatory });
    expect(out?.weight).toBeGreaterThan(0);
    expect(back?.weight).toBeLessThan(0);
    get().undoGraphEdit();
    expect(get().graphProjections).toEqual([out]);
  }, 60_000);

  it("are not drawn, and the reason is given, when the service does not create them", async () => {
    const [source = "", target = ""] = await populationsOf("AdExNeuron", "AdExNeuron");
    const reason = await loseTheService("projection");
    await get().addProjection(source, target);
    expect(get().error).toBe(reason);
    expect(get().graphProjections).toEqual([]);
  }, 60_000);

  it("stay selected when a population that is not one of their ends is removed", async () => {
    const [source = "", target = "", other = ""] = await populationsOf("AdExNeuron", "AdExNeuron", "AdExNeuron");
    await get().addProjection(source, target);
    const projection = get().graphProjections[0]?.id ?? "";
    get().selectProjection(projection);
    get().removePopulation(other);
    expect(get().graphPopulations.map(({ id }) => id)).toEqual([source, target]);
    expect(get().selectedProjectionId).toBe(projection);
    get().removePopulation(target);
    expect(get()).toMatchObject({ graphProjections: [], selectedProjectionId: null });
  }, 60_000);

  it("keep their seed and their autapses in a copy, which the route that creates them does not carry", async () => {
    const [source = "", target = ""] = await populationsOf("AdExNeuron", "AdExNeuron");
    await get().addProjection(source, target);
    const projection = get().graphProjections[0]?.id ?? "";
    get().updateProjection(projection, { seed: 7, autapses: true });
    get().selectPopulations([source, target]);
    await get().duplicateSelection();
    const copy = get().graphProjections.find(({ id }) => id !== projection);
    expect(copy).toMatchObject({ seed: 7, autapses: true });
    expect([copy?.source, copy?.target]).toEqual(get().selectedPopulationIds);
    expect(get().graphPopulations).toHaveLength(4);
  }, 60_000);
});

describe("a deletion of several objects at once", () => {
  it("is one edit: one undo returns all of them, one redo takes them again", async () => {
    const [first = "", second = "", third = ""] = await populationsOf("AdExNeuron", "AdExNeuron", "AdExNeuron");
    for (const [source, target] of [[first, second], [second, third], [third, first], [first, third]] as const) {
      await get().addProjection(source, target);
    }
    const { graphPopulations, graphProjections } = get();
    const [, , closing, direct] = graphProjections.map(({ id }) => id);
    const steps = get().graphHistory.past.length;
    // The second population takes two projections with it, and one that has nothing to do with it is named as well.
    get().removeFromNetwork([second], [closing ?? ""]);
    const removed = () => {
      expect(get().graphPopulations.map(({ id }) => id)).toEqual([first, third]);
      expect(get().graphProjections.map(({ id }) => id)).toEqual([direct]);
    };
    removed();
    expect(get().graphHistory.past).toHaveLength(steps + 1);
    get().undoGraphEdit();
    expect(get()).toMatchObject({ graphPopulations, graphProjections });
    get().redoGraphEdit();
    removed();
  }, 60_000);

  it("leaves the choice of whatever stays, and drops the choice of whatever goes", async () => {
    const [first = "", second = "", third = ""] = await populationsOf("AdExNeuron", "AdExNeuron", "AdExNeuron");
    await get().addProjection(first, third);
    get().selectPopulations([first, second]);
    get().selectPopulation(first);
    get().removeFromNetwork([second], []);
    expect(get()).toMatchObject({ selectedPopulationIds: [first], selectedPopulationId: first });
    get().removeFromNetwork([first], []);
    expect(get()).toMatchObject({ selectedPopulationIds: [], selectedPopulationId: null, graphProjections: [] });
  }, 60_000);

  it("is no edit when the network holds none of them", async () => {
    await populationsOf("AdExNeuron");
    const { graphPopulations, graphHistory } = get();
    get().removeFromNetwork(["gone"], ["gone as well"]);
    get().removeFromNetwork([], []);
    expect(get().graphPopulations).toBe(graphPopulations);
    expect(get().graphHistory).toBe(graphHistory);
  }, 60_000);
});

describe("running the network", () => {
  it("keeps the result of the run, and starts neither a second run nor the pipeline meanwhile", async () => {
    await get().addPopulation("excitatory");
    const answer = holdAnswer(SIMULATE);
    const run = get().simulateGraphAction();
    await answer.answered;
    expect(get()).toMatchObject({ isSimulating: true, busyWith: "Network simulation" });
    await get().simulateGraphAction();
    expect(get().error).toBe(STUDIO_BUSY_REFUSAL);
    useStudioStore.setState({ error: null });
    await get().runPipelineAction();
    expect(get()).toMatchObject({ error: STUDIO_BUSY_REFUSAL, pipelineRunning: false });
    answer.release();
    await run;
    expect(asked(SIMULATE)).toBe(1);
    expect(asked(PIPELINE)).toBe(0);
    const [population] = get().graphPopulations;
    expect(get()).toMatchObject({ isSimulating: false, graphSimResult: { success: true, n_total: population?.count } });
  }, 60_000);

  it("does not run a network the service refuses, and places the refusal", async () => {
    await get().simulateGraphAction();
    expect(get()).toMatchObject({ graphErrors: ["Network has no populations"], isSimulating: false });
    const [first = ""] = await populationsOf("AdExNeuron");
    get().updatePopulation(first, { count: 0 });
    await get().simulateGraphAction();
    expect(get().graphIssues).toMatchObject([{ kind: "population", id: first, attribute: "count" }]);
    expect(get().isSimulating).toBe(false);
    expect(asked(SIMULATE)).toBe(0);
  }, 60_000);

  it("says why a run failed, and is free for the next one", async () => {
    const [first = ""] = await populationsOf("AlphaMotorNeuron");
    useStudioStore.setState({ duration: 2 });
    get().updatePopulation(first, { drive: { kind: "constant", current: 1e300 } });
    await get().simulateGraphAction();
    expect(get().error).toMatch(/could not produce a finite result/);
    expect(get()).toMatchObject({ isSimulating: false, graphSimResult: null });
    get().updatePopulation(first, { drive: { kind: "constant", current: 1 } });
    await get().simulateGraphAction();
    expect(get()).toMatchObject({ error: null, isSimulating: false, graphSimResult: { success: true } });
  }, 60_000);
});

describe("the network's files", () => {
  it("saves the NIR file the service writes, says what it does not carry, and reads it back", async () => {
    await get().addPopulation("excitatory");
    const [population] = get().graphPopulations;
    await get().exportGraphNIR();
    expect(get().error).toBeNull();
    expect(get().graphNotice).toMatch(/^Exported network\.nir \(NIR .+\)\. Not carried exactly: .+\.$/);
    expect(saved.map(({ name }) => name)).toEqual(["network.nir"]);
    const bytes = await saved[0]?.bytes;
    if (bytes === undefined) throw new Error("No file was saved.");
    expect(bytes.subarray(1, 4).toString("latin1")).toBe("HDF");
    get().removePopulation(population?.id ?? "");
    await get().importGraphNIR(new File([new Uint8Array(bytes)], "network.nir"));
    expect(get().graphPopulations).toMatchObject([{ model: population?.model, count: population?.count }]);
    expect(get().graphNotice).toMatch(/^Imported a NIR file this Studio wrote/);
  }, 60_000);

  it("saves the notebook the service writes", async () => {
    await get().addPopulation("excitatory");
    await get().exportGraphNotebook();
    expect(get().error).toBeNull();
    expect(saved.map(({ name }) => name)).toEqual(["network-tutorial.ipynb"]);
    const notebook: unknown = JSON.parse(String(await saved[0]?.bytes));
    expect(notebook).toMatchObject({ nbformat: 4 });
    expect(get().graphNotice).toMatch(/^Notebook written/);
  }, 60_000);

  it("saves nothing, and says why, when the service refuses to write one", async () => {
    const [first = ""] = await populationsOf("AdExNeuron");
    get().updatePopulation(first, { count: 0 });
    await get().exportGraphNIR();
    expect(get().error).toMatch(/count/);
    get().updatePopulation(first, { count: 0, model: "NoSuchNeuron" });
    await get().validateGraphAction();
    useStudioStore.setState({ error: null });
    await get().exportGraphNotebook();
    const reasons = get().graphIssues.map(({ message }) => message);
    expect(reasons.length).toBeGreaterThan(1);
    expect(get().error).toBe(reasons.join("; "));
    expect(saved).toEqual([]);
    expect(get().graphNotice).toBeNull();
  }, 60_000);

  it("keeps the network, and says why, when a file cannot be read", async () => {
    await populationsOf("AdExNeuron");
    const before = get().graphPopulations;
    await get().importGraphNIR(new File(["x"], "bad.nir"));
    expect(get().error).toMatch(/\S/);
    expect(get().graphPopulations).toBe(before);
  }, 60_000);
});

describe("running the network through the hardware pipeline", () => {
  it("starts nothing for an empty network", async () => {
    await get().runPipelineAction();
    expect(get().error).toBe("The network has no populations yet; add one before running the pipeline.");
    expect(get().pipelineRunning).toBe(false);
    expect(asked(PIPELINE)).toBe(0);
  });

  it("sends the network with the run settings to the chosen target, and shows the result", async () => {
    await get().addPopulation("excitatory");
    get().updatePopulation(get().graphPopulations[0]?.id ?? "", { count: 1 });
    // Set without the settings' own actions, which would also plan an automatic run of the model.
    useStudioStore.setState({ duration: 20, dt: 0.1, seed: 11, synthTarget: "ecp5" });
    const answer = holdAnswer(PIPELINE);
    const run = get().runPipelineAction();
    expect(get()).toMatchObject({ pipelineRunning: true, isSimulating: true, busyWith: "Network pipeline" });
    await answer.answered;
    answer.release();
    await run;
    const { graphPopulations, graphProjections } = get();
    expect(pipelineRequests).toEqual([
      { graph: studioGraphRequest(graphPopulations, graphProjections, 20, 0.1, 11), target: "ecp5" },
    ]);
    expect(get()).toMatchObject({ error: null, pipelineResult: { target: "ecp5" }, pipelineRunning: false, isSimulating: false });
  }, 120_000);

  it("says why the service refused the run, and is free for the next one", async () => {
    await get().addPopulation("excitatory");
    useStudioStore.setState({ synthTarget: "unsupported" });
    await get().runPipelineAction();
    expect(get().error).toMatch(/^unknown synthesis target; supported targets: .*ice40/);
    expect(get()).toMatchObject({ pipelineResult: null, pipelineRunning: false, isSimulating: false });
  }, 60_000);
});
