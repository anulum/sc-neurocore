// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — A project that arrives after the work on the page was changed, on the live service
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { fetchModelDetail, fetchPreset, loadProject, saveProject } from "../api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "../studioAutoSimulation";
import { studioProjectSaveState } from "../studioProjectState";
import { useStudioStore } from "./studio";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
const OPEN = "/api/project/load/destination";
const NOT_OPENED = 'The project "destination" was not opened: the work on the page was changed while the project was loading. Open it again to replace the work.';
let server: CandidateTestServer | undefined;
/** The project the work on the page belongs to, a new one for each case. */
let own = "";
/** Answers to keep from the page: the next one from each address named here. */
const holds = new Map<string, { arrived: () => void; gate: Promise<void> }>();
/** Lets every kept answer through; called after each case, so a failed one leaves none behind. */
const releases: (() => void)[] = [];

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    // The answer is held, not read and not changed.
    afterAsyncResponse: async ({ request }) => {
      const { pathname } = new URL(request.url);
      const held = holds.get(pathname);
      if (held === undefined) return;
      holds.delete(pathname);
      held.arrived();
      await held.gate;
    },
  };
  await saveProject("destination", { sourceMode: "ode", equations: ["dv/dt = -v / 3"], duration: 40, dt: 0.1 });
}, 90_000);

/** Wait until no run is under way or about to start. An experiment may begin with a whole f-I curve. */
async function settled(): Promise<void> {
  await new Promise((resolve) => { setTimeout(resolve, STUDIO_AUTO_SIMULATE_DELAY_MS); });
  await expect.poll(() => get().isSimulating || get().simulationQueued, { timeout: 120_000, interval: 20 }).toBe(false);
}

beforeEach(async () => {
  useStudioStore.setState({ sourceMode: "ode", equations: ["dv/dt = -v"], duration: 20 });
  await get().loadTemplates();
  await get().addPopulation("excitatory");
  own = `own-${crypto.randomUUID()}`;
  await get().saveProjectToServer(own);
  expect(get()).toMatchObject({ error: null, projectSaveNotice: null, projectRevision: { name: own, revision: 1 } });
}, 60_000);
afterEach(async () => {
  for (const release of releases.splice(0)) release();
  holds.clear();
  await settled();
  useStudioStore.setState(initial, true);
}, 150_000);
afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server?.stop();
});

/**
 * Keep the next answer from an address from the page.
 *
 * @param path - The address.
 * @returns How to wait until the service has answered, and how to let the answer through.
 */
function holdAnswer(path: string): { answered: Promise<void>; release: () => void } {
  let release!: () => void;
  const gate = new Promise<void>((resolve) => { release = resolve; });
  releases.push(release);
  const answered = new Promise<void>((resolve) => { holds.set(path, { arrived: resolve, gate }); });
  return { answered, release };
}

/**
 * Ask for the project and do something before it reaches the page.
 *
 * @param act - What to do meanwhile.
 */
async function whileOpening(act: () => unknown): Promise<void> {
  const answer = holdAnswer(OPEN);
  const opening = get().loadProjectFromServer("destination");
  await answer.answered;
  await act();
  answer.release();
  await opening;
}

/** The work on the page, what a person can take back, and the project all of it belongs to. */
const kept = () => structuredClone({
  work: studioProjectSaveState(get()), history: get().graphHistory,
  revision: get().projectRevision, saved: get().projectSaveResult,
});

/** The page shows the project as the service holds it, and nothing else is said. */
async function expectDestination(): Promise<void> {
  const stored = { sourceMode: "ode", equations: ["dv/dt = -v / 3"], duration: 40, dt: 0.1 };
  expect(await loadProject("destination")).toMatchObject({ state: stored });
  expect(get()).toMatchObject({
    ...stored, graphPopulations: [], projectRevision: { name: "destination", revision: 1 }, projectOpenNotice: null, error: null,
  });
}

const first = () => get().graphPopulations[0]?.id ?? "";

describe("a project that arrives after a change of the work", () => {
  it.each<[string, () => unknown]>([
    ["the duration", () => { get().setDuration(110); }],
    ["a seed beyond the safe integers", () => { get().setSeed(9223372036854775807n); }],
    ["the equations", () => { get().setEquations(["dv/dt = 1 - v"]); }],
    ["a new population", () => get().addPopulation("inhibitory")],
    ["a population", () => { get().updatePopulation(first(), { label: "mine" }); }],
    ["the training", () => { get().setTrainingConfig("epochs", 7); }],
    ["a candidate", () => { get().setCandidateDraft("{}"); }],
    ["another model", () => get().selectModel("LapicqueNeuron")],
    ["the source", () => { get().setSourceMode("model"); }],
    ["a template", () => { get().selectTemplate(get().templates.at(-1)?.name ?? ""); }],
    ["an experiment", () => get().loadPreset("type1_vs_type2")],
  ])("leaves %s on the page and says so", async (_, change) => {
    let before = kept();
    await whileOpening(async () => {
      const untouched = before.work;
      await change();
      before = kept();
      expect(before.work).not.toEqual(untouched);
    });
    expect(before.revision).toMatchObject({ name: own, revision: 1 });
    expect(kept()).toEqual(before);
    expect(get().projectOpenNotice).toBe(NOT_OPENED);
    // The run that follows an edit by itself clears the page's error, and leaves this notice.
    await settled();
    expect(get()).toMatchObject({ projectOpenNotice: NOT_OPENED, projectRevision: before.revision });
    // Asked for again, the project replaces the work as usual.
    await get().loadProjectFromServer("destination");
    await expectDestination();
  }, 200_000);

  it("replaces work that was changed before the project was asked for", async () => {
    get().setDuration(110);
    await whileOpening(() => undefined);
    await expectDestination();
  }, 60_000);

  it("replaces work on which a change was taken back", async () => {
    await whileOpening(async () => {
      await get().addPopulation("inhibitory");
      get().undoGraphEdit();
      get().setDuration(110);
      get().setDuration(20);
    });
    await expectDestination();
  }, 60_000);

  it("says nothing of an earlier request once another project is asked for", async () => {
    const earlier = holdAnswer(OPEN);
    const older = get().loadProjectFromServer("destination");
    await earlier.answered;
    get().setDuration(110);
    await get().loadProjectFromServer(own, 1);
    earlier.release();
    await older;
    expect(get()).toMatchObject({ projectRevision: { name: own, revision: 1 }, duration: 20, projectOpenNotice: null });
  }, 60_000);

  it("takes the notice away when the next project asked for cannot be loaded", async () => {
    await whileOpening(() => { get().setDuration(110); });
    expect(get().projectOpenNotice).toBe(NOT_OPENED);
    await get().loadProjectFromServer("never-saved");
    expect(get().projectOpenNotice).toBeNull();
    expect(get().error).toContain("never-saved");
    expect(get().duration).toBe(110);
  }, 60_000);
});

describe("what the page fills in by itself while a project is on its way", () => {
  it("the defaults of a model chosen before is no edit", async () => {
    const detail = await fetchModelDetail("HodgkinHuxleyNeuron");
    const details = holdAnswer("/api/models/HodgkinHuxleyNeuron");
    const choosing = get().selectModel("HodgkinHuxleyNeuron");
    await details.answered;
    await whileOpening(async () => {
      expect(get().dt).not.toBe(detail.dt);
      details.release();
      await expect.poll(() => get().modelDetail?.name, { timeout: 30_000, interval: 20 }).toBe("HodgkinHuxleyNeuron");
      expect(get().dt).toBe(detail.dt);
    });
    await choosing;
    await expectDestination();
  }, 90_000);

  it("a current entered over a model's defaults is an edit", async () => {
    const details = holdAnswer("/api/models/HodgkinHuxleyNeuron");
    const choosing = get().selectModel("HodgkinHuxleyNeuron");
    await details.answered;
    await whileOpening(async () => {
      get().setCurrent(3.5);
      details.release();
      await expect.poll(() => get().modelDetail?.name, { timeout: 30_000, interval: 20 }).toBe("HodgkinHuxleyNeuron");
    });
    await choosing;
    expect(get()).toMatchObject({ projectOpenNotice: NOT_OPENED, current: 3.5, selectedModelName: "HodgkinHuxleyNeuron" });
  }, 90_000);

  it.each(["type1_vs_type2", "ode"])("the settings of the experiment %s are no edit", async (kind) => {
    await get().loadPresets();
    const listed = await Promise.all(get().presets.map(async ({ id }) => ({ id, preset: await fetchPreset(id) })));
    const chosen = kind === "ode" ? listed.find(({ preset }) => "equations" in preset && preset.equations) : listed.find(({ id }) => id === kind);
    if (chosen === undefined) throw new Error(`The service offers no experiment of the kind ${kind}.`);
    const brought = holdAnswer(`/api/presets/${chosen.id}`);
    const choosing = get().loadPreset(chosen.id);
    await brought.answered;
    const before = kept();
    await whileOpening(async () => {
      brought.release();
      await choosing;
      expect(kept().work).not.toEqual(before.work);
    });
    await expectDestination();
  }, 120_000);

  it("the compiler options of a project opened before are no edit", async () => {
    await get().selectModel("LapicqueNeuron");
    const offered = get().modelDetail?.compile_configuration;
    const format = offered?.q_formats.find((one) => one !== offered.default_q_format) ?? "";
    expect(format).not.toBe("");
    get().setModelQFormat(format);
    await get().saveProjectToServer("compiled");
    useStudioStore.setState(initial, true);
    const details = holdAnswer("/api/models/LapicqueNeuron");
    await get().loadProjectFromServer("compiled");
    await details.answered;
    const before = get().modelIntegrator;
    await whileOpening(async () => {
      details.release();
      await expect.poll(() => get().modelDetail?.name, { timeout: 30_000, interval: 20 }).toBe("LapicqueNeuron");
      expect(get().modelQFormat).toBe(format);
    });
    expect(before).toBeDefined();
    await expectDestination();
  }, 90_000);
});
