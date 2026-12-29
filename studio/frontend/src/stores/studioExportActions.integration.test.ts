// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio experiment exports against the live service: what each sends, saves, and when it waits
// @vitest-environment happy-dom

import { resolveObjectURL } from "node:buffer";
import { execFile } from "node:child_process";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";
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
/** The id of the session that the page shows under a name. */
const sessionId = (name: string) => get().savedSessions.find((session) => session.name === name)?.id ?? "not on view";
let server: CandidateTestServer | undefined;

/** Every request the page starts, as method and path, with the body of each POST; recorded as it leaves. */
const requests: { line: string; body: string | null }[] = [];
/** The replies the test holds back until it says so, by path; a reply itself is not changed. */
const holds = new Map<string, { arrived: () => void; gate: Promise<void> }>();
/** Lets every held reply go; called again after each case, so that a failed one leaves none behind. */
const releases: (() => void)[] = [];

/**
 * Hold back the next reply to a path.
 *
 * @param path - The path.
 * @returns How to wait until the service has replied, and how to let the reply through.
 */
function holdReply(path: string): { reached: Promise<void>; release: () => void } {
  let release!: () => void;
  const gate = new Promise<void>((resolve) => { release = resolve; });
  releases.push(release);
  const reached = new Promise<void>((resolve) => { holds.set(path, { arrived: resolve, gate }); });
  return { reached, release };
}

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
      const { pathname } = new URL(request.url), held = holds.get(pathname);
      if (held === undefined) return;
      holds.delete(pathname);
      held.arrived();
      await held.gate;
    },
  };
  // A download link saves a file and leaves the page where it is; this DOM would otherwise follow it.
  navigation.disableMainFrameNavigation = true;
  navigation.disableFallbackToSetURL = true;
  document.addEventListener("click", watch, true);
});

beforeEach(() => { requests.length = 0; saved.length = 0; });
afterEach(async () => {
  for (const release of releases.splice(0)) release();
  holds.clear();
  // An edit near the end of the case may have scheduled its own run; let it start before waiting for the Studio.
  await new Promise((resolve) => { setTimeout(resolve, STUDIO_AUTO_SIMULATE_DELAY_MS); });
  // A simulation queued during the case would otherwise run in the next one.
  await expect.poll(() => get().isSimulating || get().simulationQueued, { interval: 50 }).toBe(false);
  useStudioStore.setState(initial, true);
});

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
  await expect.poll(() => get().result?.model_name ?? null, { interval: 50 }).toBe(name);
  await expect.poll(() => get().isSimulating, { interval: 50 }).toBe(false);
}

/**
 * Change the run's duration as the duration control does, and wait for the run it starts.
 *
 * @param ms - The new duration.
 */
async function runFor(ms: number): Promise<void> {
  get().setDuration(ms);
  await expect.poll(() => get().result?.experiment?.steps.duration_requested_ms ?? null, { interval: 50 }).toBe(ms);
  await expect.poll(() => get().isSimulating, { interval: 50 }).toBe(false);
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

/** Runs the code of a notebook, which replays the pack inside it, as a Python program with the file as its argument. */
const RUN_NOTEBOOK = [
  "import json, sys",
  "cells = json.load(open(sys.argv[1], encoding='utf-8'))['cells']",
  "exec('\\n'.join(''.join(cell['source']) for cell in cells if cell['cell_type'] == 'code'), {})",
].join("\n");

/** The three server exports: how each starts and the route it posts to. */
const SERVER_EXPORTS = [
  ["the Python script", (s: StudioState) => s.runCodegen(), "/api/codegen"],
  ["the replay pack", (s: StudioState) => s.exportReplayPack(), "/api/export/replay-pack"],
  ["the replay notebook", (s: StudioState) => s.exportReplayNotebook(), "/api/export/replay-notebook"],
] as const;

describe("exports that go to the server", () => {
  it.each(SERVER_EXPORTS)("%s waits until the chosen model's details have arrived", async (_, start, route) => {
    await chooseModel("AdExNeuron");
    const details = holdReply("/api/models/Izhikevich2007Neuron");
    const choosing = get().selectModel("Izhikevich2007Neuron");
    await details.reached;
    expect(get().selectedModelName).toBe("Izhikevich2007Neuron");
    await start(get());
    expect(get().error).toBe("Selected model is still loading");
    expect(requests.filter((request) => request.line === `POST ${route}`)).toStrictEqual([]);
    expect(saved).toStrictEqual([]);
    details.release();
    await choosing;
  });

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
  });
});

describe("what the server makes for a person who is signed in", () => {
  const password = crypto.randomUUID();
  let accounts: CandidateTestServer | undefined, before = "";
  /** What takes the page from that person, from the moment they ask to sign out. */
  const LEAVING: Record<string, () => Promise<void>> = {
    "that person has asked to sign out": async () => {
      const goodbye = holdReply("/api/studio/auth/logout");
      void get().logoutBrowserUser();
      await goodbye.reached;
    },
    "that person has signed out": () => get().logoutBrowserUser(),
    "another person has signed in": async () => { await get().logoutBrowserUser(); await get().loginBrowserUser("bob", password); },
  };
  /** What the page says and shows of the exports. */
  const shown = () => {
    const { error, codeExperimentKey, codeScript, codeOneliner, codeReplayScript, codeExperimentSha256 } = get();
    return { error, codeExperimentKey, codeScript, codeOneliner, codeReplayScript, codeExperimentSha256 };
  };

  beforeAll(async () => {
    before = window.location.href;
    accounts = await startCandidateTestServer(password);
  });
  beforeEach(async () => {
    dom.happyDOM.setURL(accounts?.origin ?? "");
    await get().loginBrowserUser("alice", password);
    useStudioStore.setState({ sourceMode: "ode", equations: ["dv/dt = -v"], duration: 20 });
  });
  afterEach(async () => {
    for (const release of releases.splice(0)) release();
    await dom.happyDOM.waitUntilComplete();
    await get().logoutBrowserUser();
    dom.happyDOM.setURL(before);
  });
  afterAll(async () => { await accounts?.stop(); });

  const cases = SERVER_EXPORTS.flatMap(([name, start, route]) => Object.entries(LEAVING).map(([when, leave]) => ({ name, when, start, route, leave })));

  it.each(cases)("does not reach the next one: $name, once $when", async ({ start, route, leave }) => {
    const answer = holdReply(route);
    const making = start(get());
    await answer.reached;
    await leave();
    const left = shown();
    expect(left).toMatchObject({ error: null, codeScript: "" });
    answer.release();
    await making;

    expect(saved).toStrictEqual([]);
    expect(shown()).toStrictEqual(left);
  });

  it.each(cases)("does not tell the next one why $name was refused, once $when", async ({ start, route, leave }) => {
    // The service refuses a step of time that runs backwards, and whoever asks and stays is told.
    useStudioStore.setState({ dt: -1 });
    await start(get());
    expect(get().error).toMatch(/dt/);
    useStudioStore.setState({ error: null });
    const answer = holdReply(route);
    const making = start(get());
    await answer.reached;
    await leave();
    answer.release();
    await making;
    expect(shown()).toMatchObject({ error: null, codeScript: "" });
  });

  it("shows no script in a session that did not ask for it, even at the same inputs", async () => {
    get().saveSession("the same inputs");
    try {
      const answer = holdReply("/api/codegen");
      const writing = get().runCodegen();
      await answer.reached;
      get().loadSession(sessionId("the same inputs"));
      const opened = shown();
      answer.release();
      await writing;
      expect(shown()).toStrictEqual(opened);
      expect(opened.codeScript).toBe("");
    } finally { get().deleteSession(sessionId("the same inputs")); }
  });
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
  });

  it("drops the script of an equation that can no longer be identified when it arrives", async () => {
    useStudioStore.setState({ sourceMode: "ode" });
    const script = holdReply("/api/codegen");
    const writing = get().runCodegen();
    await script.reached;
    get().setEquations([`dv/dt = -v ${String.fromCharCode(0xd800)}`]);
    script.release();
    await expect(writing).resolves.toBeUndefined();
    expect(get().codeExperimentKey).toBeNull();
    expect(requests.filter((request) => request.line === "POST /api/codegen")).toHaveLength(1);
  });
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
  });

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
  });

  it.each([
    ["the replay pack", (s: StudioState) => s.exportReplayPack(), "-m", "sc_neurocore.studio.replay_pack"],
    ["the replay notebook", (s: StudioState) => s.exportReplayNotebook(), "-c", RUN_NOTEBOOK],
  ] as const)("saves %s of a state at negative zero as a file that its reader accepts", async (_, start, how, reader) => {
    useStudioStore.setState({
      sourceMode: "ode", equations: ["dv/dt = I"], threshold: "v > 0.5", reset: "v = -0.0",
      odeParams: {}, odeInit: { v: 0 }, dt: 0.5, duration: 4, current: 1,
    });
    await start(get());
    expect(get().error).toBeNull();
    const [file] = saved, text = await file?.bytes;
    if (file === undefined || text === undefined || text === null) throw new Error("No file was saved.");
    expect(text).toContain("-0.0");
    const folder = await mkdtemp(join(tmpdir(), "studio-replay-"));
    try {
      const path = join(folder, file.name);
      await writeFile(path, text);
      const python = process.env.SC_NEUROCORE_STUDIO_CANDIDATE_PYTHON ?? "python";
      const { stdout } = await promisify(execFile)(python, [how, reader, path]);
      expect(stdout).toMatch(/^verdict: +match$/m);
    } finally {
      await rm(folder, { recursive: true });
    }
  });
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
  });

  it("shows every spike of a long run as a picture, down to the last one", async () => {
    await chooseModel("SCLapicqueLIFNeuron");
    get().setDt(0.1);
    get().setCurrent(100);
    await runFor(1000);
    await expect.poll(() => get().result?.experiment?.protocol.current ?? null, { interval: 50 }).toBe(100);
    const { spike_count: count, raw, time } = get().result ?? {};
    const spikes = raw?.spike_times_ms ?? [];
    expect(spikes.length).toBeGreaterThan(3000);
    expect(count).toBe(spikes.length);
    get().exportSVG();
    const text = await saved[0]?.bytes;
    if (text === undefined || text === null || time === undefined) throw new Error("No picture was saved.");
    const picture = new DOMParser().parseFromString(text, "image/svg+xml");
    const marks = Array.from(picture.querySelectorAll('line[stroke="#ff5252"]'), (mark) => Number(mark.getAttribute("x1")));
    // Every spike is in the column of a mark, and every mark is that of a spike.
    const [first = 0, last = 0] = [time[0], time.at(-1)];
    const columns = [...new Set(spikes.map((at) => Math.floor(60 + 720 * ((at - first) / (last - first)))))];
    expect(marks.length).toBe(columns.length);
    marks.forEach((x, i) => { expect(Math.abs(x - (columns[i] ?? 0) - 0.5)).toBeLessThanOrEqual(0.55); });
    expect(Array.from(picture.querySelectorAll("text"), ({ textContent }) => textContent))
      .toContain(`${String(count)} spikes, ${String(marks.length)} marks`);
  });
});
