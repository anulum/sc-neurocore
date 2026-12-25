// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — equations that cannot be read reach no run, export, compile, project or session of the live service
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { loadProject, saveProject } from "../api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "../studioAutoSimulation";
import { studioGuidedFlowInputs } from "../studioGuidedFlowInputs";
import { carryTypedEquations, type TypedEquations } from "../studioTypedEquations";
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
/** Two equations that every action below takes. */
const READABLE = ["dv/dt = v - v**3 / 3 - w + I", "dw/dt = 0.08 * (v + 0.7 - 0.8 * w)"];
let server: CandidateTestServer | undefined;
/** Every POST of the page, with its body; recorded as it leaves. */
const posts: { path: string; body: string }[] = [];

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: async ({ request }) => {
      if (request.method === "POST") posts.push({ path: new URL(request.url).pathname, body: await request.clone().text() });
    },
  };
  // A download link saves a file and leaves the page where it is; this DOM would otherwise follow it.
  navigation.disableMainFrameNavigation = true;
  navigation.disableFallbackToSetURL = true;
}, 90_000);

beforeEach(() => {
  posts.length = 0;
  useStudioStore.setState({ sourceMode: "ode", equations: READABLE, threshold: "", reset: "", odeParams: {},
    odeInit: { v: 0, w: 0 }, duration: 5, dt: 0.1, current: 0.5 });
});

afterEach(async () => {
  await new Promise((resolve) => { setTimeout(resolve, STUDIO_AUTO_SIMULATE_DELAY_MS); });
  await expect.poll(() => get().isSimulating || get().simulationQueued, { timeout: 30_000, interval: 50 }).toBe(false);
  useStudioStore.setState(initial, true);
}, 60_000);

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  navigation.disableMainFrameNavigation = original.navigation.main;
  navigation.disableFallbackToSetURL = original.navigation.fallback;
  await server?.stop();
});

/** What a person can start with the equations on view, and the route it goes to. */
const ACTIONS: [string, string, (s: StudioState) => unknown][] = [
  ["a run", "/api/simulate", (s) => s.runSimulation()],
  ["an f-I curve", "/api/analysis/jobs", (s) => s.runFICurve()],
  ["a sensitivity analysis", "/api/analysis/jobs", (s) => s.runSensitivity()],
  ["a precision comparison", "/api/precision", (s) => s.runPrecision()],
  ["nullclines", "/api/nullclines", (s) => s.runNullclines()],
  ["a frequency response", "/api/freq-response", (s) => s.runFreqResponse()],
  ["a comparison with a model", "/api/compare", (s) => s.runCompare("AdExNeuron")],
  ["a script", "/api/codegen", (s) => s.runCodegen()],
  ["a replay pack", "/api/export/replay-pack", (s) => s.exportReplayPack()],
  ["a replay notebook", "/api/export/replay-notebook", (s) => s.exportReplayNotebook()],
  ["RTL", "/api/compile", (s) => s.runCompile()],
  ["a saved project", "/api/project/save", (s) => s.saveProjectToServer("unfinished")],
];

describe.each(ACTIONS)("%s", (_, route, start) => {
  it("is refused with the reason, and is asked for with the lines on view once they can be read", async () => {
    for (const [equations, reason] of [
      [[], "The equations cannot be used yet: there is none."],
      [[...READABLE, "invalid equation"], 'The equations cannot be used yet: "invalid equation" is not an equation.'],
      [[...READABLE, "dv/dt = 1"], "The equations cannot be used yet: there is more than one for dv/dt."],
      [[...READABLE, "# reset: v = 0"], 'The equations cannot be used yet: "# reset: v = 0" is a second line for the reset.'],
    ] as const) {
      useStudioStore.setState({ equations: [...equations], error: null });
      await start(get());
      expect(get().error).toContain(reason);
      expect(get().isSimulating).toBe(false);
      expect(posts).toEqual([]);
    }
    const corrected = [...READABLE, "du/dt = -u"];
    useStudioStore.setState({ equations: corrected, odeInit: { v: 0, w: 0, u: 0 }, error: null });
    await start(get());
    const sent = posts.filter(({ path }) => path === route);
    expect(sent).toHaveLength(1);
    expect(sent[0]?.body).toContain(JSON.stringify(corrected).slice(1, -1));
  }, 120_000);
});

describe("work that is kept", () => {
  it("holds in the project the lines on view", async () => {
    expect(await get().saveProjectToServer("finished")).toBeNull();
    expect((await loadProject("finished")).state).toMatchObject({ equations: READABLE });
    useStudioStore.setState({ equations: [...READABLE, "dw/dT = -w"] });
    expect(await get().saveProjectToServer("finished")).toContain('"dw/dT = -w" is not an equation.');
    expect(await loadProject("finished")).toMatchObject({ revision: 1, state: { equations: READABLE } });
  }, 60_000);

  it("is kept with a catalogue model on the page, whatever its equations are", async () => {
    useStudioStore.setState({ sourceMode: "model", selectedModelName: "AdExNeuron", equations: ["dw/dT = -w"] });
    expect(await get().saveProjectToServer("model work")).toBeNull();
    expect((await loadProject("model work")).state).toMatchObject({ equations: ["dw/dT = -w"], sourceMode: "model" });
  }, 60_000);

  it("is no session of this browser before its equations can be read", () => {
    useStudioStore.setState({ equations: ["dw/dT = -w"] });
    expect(get().saveSession("unfinished")).toMatchObject({ status: "failed", message: expect.stringContaining('"dw/dT = -w" is not an equation.') as string });
    expect(get().savedSessions).toEqual([]);
    useStudioStore.setState({ equations: READABLE });
    expect(get().saveSession("finished").status).not.toBe("failed");
    expect(get().savedSessions.map(({ name }) => name)).toEqual(["finished"]);
    get().deleteSession(sessionId("finished"));
  });
});

describe("equations that a script has saved", () => {
  it("are run and compiled with blanks around them, as the service reads them", async () => {
    const equations = READABLE.map((line) => `  ${line} `);
    useStudioStore.setState({ equations });
    await get().runSimulation();
    expect(get().error).toBeNull();
    expect(Object.keys(get().result?.states ?? {}).sort()).toEqual(["v", "w"]);
    await get().runCompile();
    expect(get().error).toBeNull();
    expect(get().verilogSrc).toContain("module");
    expect(posts.map(({ path }) => path)).toEqual(["/api/simulate", "/api/compile"]);
  }, 120_000);
});

describe("a project that a script has written", () => {
  /** What it holds beside its equations and rules. */
  const SETTINGS = { odeParams: {}, odeInit: { v: 0, w: 1 }, dt: 0.5, duration: 4, current: 1, protocol: "constant", frequencyHz: 10,
    seed: null, trial: "replay" };
  /** The same as a run asks for it. */
  const RUN = { params: {}, init: { v: 0, w: 1 }, dt: 0.5, duration: 4, current: 1, protocol: "constant", frequency_hz: 10, trial: "replay" };
  /** Store it and open it as a person does. */
  const open = async (name: string, own: { equations: string[]; threshold: string; reset: string }) => {
    await saveProject(name, { sourceMode: "ode", ...SETTINGS, ...own });
    posts.length = 0;
    await get().loadProjectFromServer(name);
    expect(get()).toMatchObject({ projectRevision: { name, revision: 1 }, ...own });
  };
  /** The two equations of one entry; a service before took the first alone, and `w` stayed at one. */
  const TWO = ["dv/dt = w + 0 * I", "dw/dt = 2"], RULES = { threshold: "v >= 2", reset: "v = 0" };

  it.each([
    ["two equations in one entry", { equations: [TWO.join("\n")], ...RULES }, TWO.join("\n")],
    ["two equations in one entry, as Windows writes them", { equations: [TWO.join("\r\n")], ...RULES }, TWO.join("\r\n")],
    ["a break behind the equals sign", { equations: ["dv/dt =\n2 + 0 * I"], ...RULES }, "dv/dt =\n2 + 0 * I"],
    ["a break before the equals sign", { equations: ["dv/dt\r\n= 2 + 0 * I"], ...RULES }, "dv/dt\r\n= 2 + 0 * I"],
    ["a break in the threshold", { equations: TWO, threshold: "(v >=\n2)", reset: "v = 0" }, "(v >=\n2)"],
    ["a break in the reset", { equations: TWO, threshold: "v >= 2", reset: "v = 0\r\n+ 1" }, "v = 0\r\n+ 1"],
  ])("is held up by %s, and stays as it is stored", async (label, own, broken) => {
    const name = label.replaceAll(",", "");
    await open(name, own);
    expect(get().error).toContain(`"${broken}" is stored as one text with a line break.`);
    for (const [, route, start] of ACTIONS) {
      useStudioStore.setState({ error: null });
      await (route === "/api/project/save" ? get().saveProjectToServer(name) : start(get()));
      expect(get().error, route).toContain(`"${broken}" is stored as one text with a line break.`);
    }
    expect(posts).toEqual([]);
    expect(await loadProject(name)).toMatchObject({ revision: 1, state: own });
  }, 120_000);

  it.each([
    ["both equations", TWO, [2, 3, 4, 5, 6, 7], 9],
    ["the first alone, as before", TWO.slice(0, 1), [3, 7], 1],
  ] as const)("runs %s once its text is edited so", async (label, equations, spikes, last) => {
    await open(`edited for ${label.replaceAll(",", "")}`, { equations: [TWO.join("\n")], ...RULES });
    carryTypedEquations({ current: null }, [...equations, `# threshold: ${RULES.threshold}`, `# reset: ${RULES.reset}`].join("\n"), get);
    await expect.poll(() => get().result?.spikes ?? null, { timeout: 30_000 }).toEqual(spikes);
    expect(get().result?.states.w?.at(-1)).toBe(last);
    expect(posts.map(({ path }) => path)).toEqual(["/api/simulate"]);
    expect(JSON.parse(posts[0]?.body ?? "")).toEqual({ ...RUN, equations, ...RULES });
    const name = get().projectRevision?.name ?? "";
    expect(await get().saveProjectToServer(name)).toBeNull();
    expect(await loadProject(name)).toMatchObject({ revision: 2, state: { equations, ...RULES, ...SETTINGS } });
  }, 60_000);

  it("runs with blanks and breaks around its texts, and without its remarks", async () => {
    await saveProject("around", { sourceMode: "ode", ...SETTINGS, equations: ["# from the script", `  ${TWO[0]} \r\n`, TWO[1]],
      threshold: "v >= 2\n", reset: "\nv = 0" });
    await get().loadProjectFromServer("around");
    await expect.poll(() => get().result?.spikes ?? null, { timeout: 30_000 }).toEqual([2, 3, 4, 5, 6, 7]);
    expect(get().error).toBeNull();
  }, 60_000);
});

describe("a typed text", () => {
  it("changes nothing while the editor has none to give", () => {
    const typed = { current: null }, before = get();
    carryTypedEquations(typed, undefined, get);
    expect(typed.current).toBeNull();
    expect(get()).toBe(before);
  });

  it("is remembered with the store's own list, and leaves the rules it does not state", () => {
    useStudioStore.setState({ threshold: "v > 100", reset: "v = 0" });
    const typed: { current: TypedEquations | null } = { current: null };
    carryTypedEquations(typed, "# mine\ndv/dt = -v\n# reset: v = 1", get);
    expect(get()).toMatchObject({ equations: ["dv/dt = -v"], threshold: "v > 100", reset: "v = 1" });
    expect(typed.current).toEqual({ text: "# mine\ndv/dt = -v\n# reset: v = 1", equations: ["dv/dt = -v"], threshold: "v > 100", reset: "v = 1" });
    expect(typed.current?.equations).toBe(get().equations);
  });
});

describe("the page", () => {
  /** Whether the guided work counts the source as chosen. */
  const chosen = () => studioGuidedFlowInputs(get(), { trainingSkipped: false, evidenceExportSatisfied: false }).modelSelected;

  it("runs by itself only what can be read, and counts nothing else as a chosen source", async () => {
    get().setEquations([...READABLE, "du"]);
    await new Promise((resolve) => { setTimeout(resolve, 2 * STUDIO_AUTO_SIMULATE_DELAY_MS); });
    expect(posts).toEqual([]);
    expect(get().error).toBeNull();
    expect(chosen()).toBe(false);
    get().setEquations(READABLE);
    await expect.poll(() => get().result?.states.w?.length ?? 0, { timeout: 30_000 }).toBeGreaterThan(0);
    expect(posts.map(({ path }) => path)).toEqual(["/api/simulate"]);
    expect(chosen()).toBe(true);
  }, 60_000);

  it("still runs a catalogue model by itself beside equations that cannot be read", async () => {
    await get().selectModel("AdExNeuron");
    useStudioStore.setState({ sourceMode: "model", equations: ["words"], result: null });
    get().autoSimulate();
    await expect.poll(() => get().result?.model_name ?? null, { timeout: 30_000 }).toBe("AdExNeuron");
  }, 60_000);

  it("says nothing of a compile that is still under way when the equations are taken apart", async () => {
    const compiling = get().runCompile();
    get().setEquations(["du"]);
    await compiling;
    expect(get()).toMatchObject({ isSimulating: false, error: null });
  }, 60_000);
});
