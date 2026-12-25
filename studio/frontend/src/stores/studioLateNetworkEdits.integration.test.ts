// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Edits of a network that the service answers after the network has changed, against the live service
// @vitest-environment happy-dom

import { resolveObjectURL } from "node:buffer";
import { once } from "node:events";
import { createServer } from "node:net";
import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { exportNIR } from "../api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { networkNirExport } from "../networkNirExport";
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
const password = crypto.randomUUID();

const POPULATION = "POST /api/graph/population";
const PROJECTION = "POST /api/graph/projection";
const IMPORT = "POST /api/graph/import-nir";

let server: CandidateTestServer | undefined;
/** An address nobody listens on: every connection to it is refused. */
let gone = "";
/** A network of one population that inhibits, with a run of its own, as a file this Studio wrote. */
let file = new File([], "");
/** The requests the page has sent, by method and address, each noted as it leaves. */
const requests: string[] = [];
const asked = (line: string) => requests.filter((one) => one === line).length;
/** The files the page has saved, each read while its address was live. */
const saved: { name: string; bytes: Promise<Buffer> }[] = [];
const noteSaved = (event: Event) => {
  const link = event.target;
  if (!(link instanceof HTMLAnchorElement) || link.download === "") return;
  const payload = resolveObjectURL(link.href);
  if (payload === undefined) throw new Error("The link's address was gone before the click.");
  saved.push({ name: link.download, bytes: payload.arrayBuffer().then((bytes) => Buffer.from(bytes)) });
};

/** A request that waits: before it leaves for the lost address, or once the service has answered it. */
interface Hold { line: string; reached: () => void; gate: Promise<void> }
const departures: Hold[] = [];
const answers: Hold[] = [];
/** Lets every waiting request go; called again after each case, so a failed one leaves none behind. */
const releases: (() => void)[] = [];

/** Take the first wait for this request, if there is one, and stay in it until the case ends it. */
async function wait(holds: Hold[], line: string): Promise<void> {
  const at = holds.findIndex((hold) => hold.line === line);
  const [hold] = at < 0 ? [] : holds.splice(at, 1);
  hold?.reached();
  await hold?.gate;
}

/**
 * Make the next request of a kind wait. Nothing in it or in its answer is read or changed.
 *
 * @param holds - Whether it waits before it leaves or before its answer is given to the page.
 * @param line - The request's method and address.
 * @returns How to wait until it is there, and how to let it go on.
 */
function hold(holds: Hold[], line: string): { reached: Promise<void>; release: () => void } {
  let release!: () => void;
  const gate = new Promise<void>((resolve) => { release = resolve; });
  releases.push(release);
  const reached = new Promise<void>((resolve) => { holds.push({ line, reached: resolve, gate }); });
  return { reached, release };
}

/** The network on the canvas. */
const network = () => ({ populations: get().graphPopulations, projections: get().graphProjections });
const ids = () => get().graphPopulations.map(({ id }) => id);

/** Add populations one after another, and give back who they are. */
async function addPopulations(...types: ("excitatory" | "inhibitory")[]): Promise<string[]> {
  for (const type of types) await get().addPopulation(type);
  expect(get().error).toBeNull();
  return ids();
}

beforeAll(async () => {
  const listener = createServer().listen(0, "127.0.0.1");
  await once(listener, "listening");
  const address = listener.address();
  if (address === null || typeof address === "string") throw new Error("No port was given out.");
  gone = `http://127.0.0.1:${String(address.port)}`;
  listener.close();
  await once(listener, "close");
  server = await startCandidateTestServer(password, ["studio.admin"]);
  dom.happyDOM.setURL(server.origin);
  // A download link saves a file and leaves the page where it is; this DOM would otherwise follow it.
  navigation.disableMainFrameNavigation = true;
  navigation.disableFallbackToSetURL = true;
  document.addEventListener("click", noteSaved, true);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: async ({ request }) => {
      const url = new URL(request.url), line = `${request.method} ${url.pathname}`;
      requests.push(line);
      if (url.origin === gone) await wait(departures, line);
      return undefined;
    },
    afterAsyncResponse: async ({ request }) => { await wait(answers, `${request.method} ${new URL(request.url).pathname}`); },
  };
  await get().loginBrowserUser("alice", password);
  const [first = ""] = await addPopulations("inhibitory");
  get().updatePopulation(first, { label: "from the file" });
  const { graphPopulations, graphProjections } = get();
  const { blob, filename } = networkNirExport(await exportNIR(studioGraphRequest(graphPopulations, graphProjections, 50, 0.5, 42)));
  file = new File([await blob.arrayBuffer()], filename);
  get().updatePopulation(first, { label: "from the destination" });
  get().saveSession("destination");
  await get().saveProjectToServer("destination");
  expect(get()).toMatchObject({ error: null, projectSaveNotice: null });
}, 120_000);

beforeEach(async () => {
  const { savedSessions } = get();
  useStudioStore.setState({ ...initial, savedSessions }, true);
  await get().loginBrowserUser("alice", password);
  requests.length = 0;
  saved.length = 0;
}, 30_000);

afterEach(async () => {
  for (const release of releases.splice(0)) release();
  departures.length = 0;
  answers.length = 0;
  dom.happyDOM.setURL(server?.origin ?? "");
  await dom.happyDOM.waitUntilComplete();
}, 60_000);

afterAll(async () => {
  get().deleteSession(sessionId("destination"));
  useStudioStore.setState(initial, true);
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  navigation.disableMainFrameNavigation = original.main;
  navigation.disableFallbackToSetURL = original.fallback;
  document.removeEventListener("click", noteSaved, true);
  await server?.stop();
}, 60_000);

/** What a reader can ask for on a network of two populations, and the request it waits for. */
const EDITS: Record<string, { line: string; ask: () => Promise<void> }> = {
  "a population": { line: POPULATION, ask: () => get().addPopulation("excitatory") },
  "a projection": { line: PROJECTION, ask: () => { const [a = "", b = ""] = ids(); return get().addProjection(a, b); } },
  "a copy": { line: POPULATION, ask: () => { get().selectPopulations(ids()); return get().duplicateSelection(); } },
  "a file": { line: IMPORT, ask: () => get().importGraphNIR(file) },
};
/** What can put another network, or another person, before the reader meanwhile. */
const CHANGES: Record<string, () => Promise<void>> = {
  "another session is opened": () => { get().loadSession(sessionId("destination")); return Promise.resolve(); },
  "a project is opened": () => get().loadProjectFromServer("destination"),
  "the person signs out": () => get().logoutBrowserUser(),
  "another person has signed in": async () => { await get().logoutBrowserUser(); await get().loginBrowserUser("bob", password); },
};
const pairs = Object.keys(EDITS).flatMap((edit) => Object.keys(CHANGES).map((change) => [edit, change] as const));

/** Look up a named entry of one of the two tables. */
function named<T>(table: Record<string, T>, name: string): T {
  const entry = table[name];
  if (entry === undefined) throw new Error(`No entry ${name}`);
  return entry;
}

describe("an answer that arrives in another network", () => {
  it.each(pairs)("does not write %s into it once %s", async (edit, change) => {
    const [first] = await addPopulations("excitatory", "excitatory");
    const { line, ask } = named(EDITS, edit);
    const answer = hold(answers, line);
    const late = ask();
    await answer.reached;
    await named(CHANGES, change)();
    const before = network(), { graphHistory, graphNotice } = get();
    expect(before.populations.some(({ id }) => id === first)).toBe(change.includes("sign"));

    answer.release();
    await late;

    expect(network()).toEqual(before);
    expect(get()).toMatchObject({ error: null, graphHistory, graphNotice });
  }, 60_000);

  it.each(pairs)("does not say there why %s was refused once %s", async (edit, change) => {
    await addPopulations("excitatory", "excitatory");
    const { line, ask } = named(EDITS, edit);
    const departure = hold(departures, line);
    dom.happyDOM.setURL(gone);
    const late = ask();
    await departure.reached;
    dom.happyDOM.setURL(server?.origin ?? "");
    await named(CHANGES, change)();
    const before = network();

    departure.release();
    await late;

    expect(network()).toEqual(before);
    expect(get().error).toBeNull();
  }, 60_000);

  it.each(["a population", "a projection"])("leaves %s out of the project that is saved from there", async (edit) => {
    await addPopulations("excitatory", "excitatory");
    const { line, ask } = named(EDITS, edit);
    const answer = hold(answers, line);
    const late = ask();
    await answer.reached;
    await get().loadProjectFromServer("destination");
    answer.release();
    await late;
    const copy = `copy after ${edit}`;
    await get().saveProjectToServer(copy);
    expect(get()).toMatchObject({ error: null, projectSaveNotice: null });
    get().loadSession(sessionId("destination"));
    get().removePopulation(ids()[0] ?? "");
    await get().loadProjectFromServer(copy);

    expect(get().graphPopulations.map(({ label }) => label)).toEqual(["from the destination"]);
    expect(get().graphProjections).toEqual([]);
  }, 60_000);

  it("is not even asked for when the edit was still waiting for the one before it", async () => {
    await addPopulations("excitatory", "excitatory");
    requests.length = 0;
    const answer = hold(answers, POPULATION);
    const first = get().addPopulation("excitatory"), second = get().addPopulation("inhibitory");
    await answer.reached;
    get().loadSession(sessionId("destination"));
    const opened = network();

    answer.release();
    await Promise.all([first, second]);

    expect(asked(POPULATION)).toBe(1);
    expect(network()).toEqual(opened);
    // The network that is open now goes on with its own edits.
    await get().addPopulation("excitatory");
    expect(get().graphPopulations.map(({ label }) => label)).toEqual(["from the destination", "Exc 1"]);
  }, 60_000);

  it.each(["a population", "a projection"])("does not write %s into the network of a file read meanwhile", async (edit) => {
    await addPopulations("excitatory", "excitatory");
    const { line, ask } = named(EDITS, edit);
    const answer = hold(answers, line);
    const late = ask();
    await answer.reached;
    await get().importGraphNIR(file);
    const imported = network();
    expect(imported.populations.map(({ label }) => label)).toEqual(["from the file"]);

    answer.release();
    await late;

    expect(network()).toEqual(imported);
    expect(get()).toMatchObject({ error: null, graphNotice: expect.stringMatching(/^Imported a NIR file/) as string });
  }, 60_000);
});

/** The files that are made of a network, the request each waits for, and how the page speaks of it. */
const FILES: Record<string, { line: string; ask: () => Promise<void>; name: string; said: string }> = {
  "NIR file": { line: "POST /api/graph/export-nir", ask: () => get().exportGraphNIR(), name: "network.nir", said: "Exported network.nir" },
  "notebook": { line: "POST /api/graph/notebook", ask: () => get().exportGraphNotebook(), name: "network-tutorial.ipynb", said: "Notebook written" },
};
/** What else can put another network before the same person. */
const NETWORKS: Record<string, () => Promise<void>> = {
  "another session is opened": named(CHANGES, "another session is opened"),
  "a project is opened": named(CHANGES, "a project is opened"),
  "a file is read": () => get().importGraphNIR(file),
};
/** What takes the page from the person who asked, from the moment they ask to sign out. */
const PEOPLE: Record<string, () => Promise<void>> = {
  "the person has asked to sign out": async () => {
    const answer = hold(answers, "POST /api/studio/auth/logout");
    void get().logoutBrowserUser();
    await answer.reached;
  },
  "the person signs out": named(CHANGES, "the person signs out"),
  "another person has signed in": named(CHANGES, "another person has signed in"),
};
const LEFT = "About the network you left: ";
const across = (changes: string[]) => Object.keys(FILES).flatMap((made) => changes.map((change) => [made, change] as const));

describe("a file made of the network", () => {
  it.each(across(Object.keys(NETWORKS)))("is saved, and the page says of which network the %s is, once %s", async (made, change) => {
    await addPopulations("excitatory", "excitatory");
    const { line, ask, name, said } = named(FILES, made);
    const answer = hold(answers, line);
    const late = ask();
    await answer.reached;
    await named(NETWORKS, change)();
    const before = network();

    answer.release();
    await late;

    expect(saved.map((one) => one.name)).toEqual([name]);
    expect(get().graphNotice?.slice(0, LEFT.length + said.length)).toBe(`${LEFT}${said}`);
    expect(get().error).toBeNull();
    expect(network()).toEqual(before);
    if (made === "NIR file") {
      // It holds the network it was asked of, not the one on the canvas now.
      await get().importGraphNIR(new File([new Uint8Array(await saved[0]?.bytes ?? [])], name));
      expect(get().graphPopulations.map(({ label }) => label)).toEqual(["Exc 0", "Exc 1"]);
    }
  }, 60_000);

  it.each(across(Object.keys(NETWORKS)))("is missed there with the reason, when the %s could not be made and %s", async (made, change) => {
    await addPopulations("excitatory", "excitatory");
    const { line, ask } = named(FILES, made);
    const departure = hold(departures, line);
    dom.happyDOM.setURL(gone);
    const late = ask();
    await departure.reached;
    dom.happyDOM.setURL(server?.origin ?? "");
    await named(NETWORKS, change)();

    departure.release();
    await late;

    // The network that is open now has no error of its own.
    expect(get().error).toBeNull();
    expect(get().graphNotice?.startsWith(LEFT)).toBe(true);
    expect(get().graphNotice?.length).toBeGreaterThan(LEFT.length);
    expect(saved).toEqual([]);
  }, 60_000);

  it.each(across(Object.keys(PEOPLE)))("reaches nobody else: no %s is saved, and nothing is said, once %s", async (made, change) => {
    await addPopulations("excitatory", "excitatory");
    const { line, ask } = named(FILES, made);
    const answer = hold(answers, line);
    const late = ask();
    await answer.reached;
    await named(PEOPLE, change)();
    const { graphNotice } = get();
    answer.release();
    await late;

    expect(saved).toEqual([]);
    expect(get()).toMatchObject({ error: null, graphNotice });
  }, 60_000);

  it.each(across(Object.keys(PEOPLE)))("reaches nobody else: no refusal of the %s is shown once %s", async (made, change) => {
    await addPopulations("excitatory", "excitatory");
    const { line, ask } = named(FILES, made);
    const departure = hold(departures, line);
    dom.happyDOM.setURL(gone);
    const late = ask();
    await departure.reached;
    dom.happyDOM.setURL(server?.origin ?? "");
    await named(PEOPLE, change)();
    const { graphNotice } = get();
    departure.release();
    await late;

    expect(get()).toMatchObject({ error: null, graphNotice });
  }, 60_000);

  it.each(["another session is opened", "a project is opened"])("is not spoken of any more on the network that follows, once %s", async (change) => {
    await addPopulations("excitatory");
    await get().exportGraphNIR();
    expect(get().graphNotice).toMatch(/^Exported network\.nir/);
    await named(CHANGES, change)();

    expect(get().graphNotice).toBeNull();
  }, 60_000);

  it("is spoken of as this network's while its reader goes on editing it", async () => {
    const [first = ""] = await addPopulations("excitatory");
    const { line, ask, said } = named(FILES, "NIR file");
    const answer = hold(answers, line);
    const late = ask();
    await answer.reached;
    get().updatePopulation(first, { count: 7 });
    answer.release();
    await late;

    expect(get().graphNotice?.startsWith(said)).toBe(true);
  }, 60_000);
});

describe("a network edited while the service answers", () => {
  it("gets the population asked for, after the edits made meanwhile, and each can be undone", async () => {
    const [first = "", second = ""] = await addPopulations("excitatory", "excitatory");
    const count = get().graphPopulations[0]?.count;
    const answer = hold(answers, POPULATION);
    const late = get().addPopulation("inhibitory");
    await answer.reached;
    get().updatePopulation(first, { count: 7 });
    answer.release();
    await late;

    const counts = () => get().graphPopulations.map((population) => [population.id, population.count]);
    const added = ids()[2] ?? "";
    expect(counts()).toEqual([[first, 7], [second, count], [added, get().graphPopulations[2]?.count]]);
    get().undoGraphEdit();
    expect(counts()).toEqual([[first, 7], [second, count]]);
    get().undoGraphEdit();
    expect(counts()).toEqual([[first, count], [second, count]]);
  }, 60_000);

  it("gets the projection asked for when a population it does not join has left", async () => {
    const [first = "", second = "", third = ""] = await addPopulations("excitatory", "excitatory", "excitatory");
    const answer = hold(answers, PROJECTION);
    const late = get().addProjection(first, third);
    await answer.reached;
    get().removePopulation(second);
    answer.release();
    await late;

    expect(get().graphProjections).toMatchObject([{ source: first, target: third }]);
    expect(get()).toMatchObject({ error: null, graphNotice: null });
  }, 60_000);

  it.each([
    ["its source was removed", (source: string) => { get().removePopulation(source); }],
    ["its target was removed", (_: string, target: string) => { get().removePopulation(target); }],
    ["the edit that brought its target was undone", () => { get().undoGraphEdit(); }],
  ])("gets no projection, and the reader is told, once %s", async (_, change) => {
    const [source = "", target = ""] = await addPopulations("excitatory", "excitatory");
    const answer = hold(answers, PROJECTION);
    const late = get().addProjection(source, target);
    await answer.reached;
    change(source, target);
    const left = network(), { graphHistory } = get();
    expect(left.populations).toHaveLength(1);
    answer.release();
    await late;

    expect(network()).toEqual(left);
    expect(get()).toMatchObject({
      error: null, graphHistory, graphNotice: "The projection was not added: a population it was to join has left the network.",
    });
  }, 60_000);

  it("asks for no projection to a population it does not hold", async () => {
    const [source = ""] = await addPopulations("excitatory");
    await get().addProjection(source, "missing");
    expect(get().error).toBe("Target population missing not found");
    expect(asked(PROJECTION)).toBe(0);
  }, 60_000);

  it.each([
    ["was edited", (id: string) => { get().updatePopulation(id, { count: 7 }); }],
    ["had an edit undone", () => { get().undoGraphEdit(); }],
    ["got a longer run", () => { useStudioStore.setState({ duration: get().duration * 2 }); }],
    ["got a finer timestep", () => { useStudioStore.setState({ dt: get().dt / 2 }); }],
    ["got a seed", () => { useStudioStore.setState({ seed: 7 }); }],
  ])("is not replaced by a file, and the reader is told, when it %s while the file was read", async (_, change) => {
    const [first = ""] = await addPopulations("excitatory", "excitatory");
    const answer = hold(answers, IMPORT);
    const late = get().importGraphNIR(file);
    await answer.reached;
    change(first);
    const edited = network(), { duration, dt, seed, graphHistory } = get();
    answer.release();
    await late;

    expect(network()).toEqual(edited);
    expect(get()).toMatchObject({
      error: null, duration, dt, seed, graphHistory,
      graphNotice: "The file was not imported: the network was edited while it was read. Import it again to replace the network.",
    });
    await get().importGraphNIR(file);
    expect(get().graphPopulations.map(({ label }) => label)).toEqual(["from the file"]);
  }, 60_000);

  it("asks for no file any more that was still being read when the network was edited, or another one was opened", async () => {
    const [first = ""] = await addPopulations("excitatory", "excitatory");
    const edited = get().importGraphNIR(file);
    get().updatePopulation(first, { count: 7 });
    await edited;
    expect(get().graphNotice).toMatch(/^The file was not imported/);
    const left = get().importGraphNIR(file);
    get().loadSession(sessionId("destination"));
    const opened = network();
    await left;

    expect(network()).toEqual(opened);
    expect(asked(IMPORT)).toBe(0);
  }, 60_000);

  it("is replaced by a file when a population was only moved meanwhile, and comes back as it was arranged", async () => {
    const [first = ""] = await addPopulations("excitatory", "excitatory");
    const answer = hold(answers, IMPORT);
    const late = get().importGraphNIR(file);
    await answer.reached;
    get().updatePopulation(first, { position: { x: 7, y: 9 } });
    answer.release();
    await late;

    expect(get().graphPopulations.map(({ label }) => label)).toEqual(["from the file"]);
    get().undoGraphEdit();
    expect(get().graphPopulations[0]).toMatchObject({ id: first, position: { x: 7, y: 9 } });
  }, 60_000);

  it("comes back whole, with the settings of its run, when the reader undoes the file that replaced it", async () => {
    const whole = () => ({ ...network(), dt: get().dt, duration: get().duration, seed: get().seed });
    const [first = "", second = ""] = await addPopulations("excitatory", "excitatory");
    await get().addProjection(first, second);
    const before = get().graphProjections;
    get().updateProjection(before[0]?.id ?? "", { delay: 0.3 });
    useStudioStore.setState({ duration: 20 });
    const replaced = whole();
    await get().importGraphNIR(file);
    const read = whole();
    expect(read).toMatchObject({ populations: [{ label: "from the file" }], projections: [], dt: 0.5, duration: 50, seed: 42 });

    get().undoGraphEdit();
    expect(whole()).toEqual(replaced);
    // It is valid at its own timestep and refused at that of the file, of which its delay is no whole number.
    const refusedAt = async (dt: number) => {
      useStudioStore.setState({ dt });
      await get().validateGraphAction();
      return get().graphErrors.length > 0;
    };
    expect([await refusedAt(replaced.dt), await refusedAt(read.dt), await refusedAt(replaced.dt)]).toEqual([false, true, false]);
    expect(get().error).toBeNull();
    get().redoGraphEdit();
    expect(whole()).toEqual(read);
    // A step further back is the edit before the file, not another file.
    get().undoGraphEdit();
    get().undoGraphEdit();
    expect(whole()).toEqual({ ...replaced, projections: before });
  }, 60_000);

  it("comes back as well when it was opened and not edited before the file", async () => {
    get().loadSession(sessionId("destination"));
    const opened = network();
    await get().importGraphNIR(file);
    expect(network()).not.toEqual(opened);
    get().undoGraphEdit();
    expect(network()).toEqual(opened);
  }, 60_000);

  it.each([
    ["population", (id: string) => { get().selectPopulation(id); }],
    ["populations", (id: string) => { get().selectPopulations([id]); }],
    ["projection", () => { get().selectProjection(get().graphProjections[0]?.id ?? ""); }],
  ])("leaves neither the selected %s nor a redo behind when a file replaces it", async (_, select) => {
    const [first = "", second = ""] = await addPopulations("excitatory", "excitatory");
    await get().addProjection(first, second);
    get().updatePopulation(first, { count: 7 });
    get().undoGraphEdit();
    select(first);
    await get().importGraphNIR(file);
    const read = network();

    expect(get()).toMatchObject({ selectedPopulationId: null, selectedPopulationIds: [], selectedProjectionId: null });
    get().redoGraphEdit();
    expect(network()).toEqual(read);
  }, 60_000);

  it("becomes that of the file chosen last, whichever the service has read first", async () => {
    await addPopulations("excitatory", "excitatory");
    const before = network();
    const one = hold(answers, IMPORT);
    const refused = get().importGraphNIR(new File(["x"], "bad.nir"));
    await one.reached;
    const two = hold(answers, IMPORT);
    const earlier = get().importGraphNIR(file);
    await two.reached;
    const three = hold(answers, IMPORT);
    const later = get().importGraphNIR(file);
    await three.reached;

    one.release();
    await refused;
    two.release();
    await earlier;
    expect(network()).toEqual(before);
    expect(get()).toMatchObject({ error: null, graphNotice: null });
    three.release();
    await later;
    expect(get().graphPopulations.map(({ label }) => label)).toEqual(["from the file"]);
  }, 60_000);
});
