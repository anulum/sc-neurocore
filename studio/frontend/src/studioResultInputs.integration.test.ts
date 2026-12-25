// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — every result on the page against the settings it was computed with
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "./candidateTestServer";
import { useStudioStore } from "./stores/studio";
import type { StudioState } from "./stores/studioTypes";
import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "./studioAutoSimulation";
import { OUTDATED_EXPORT, studioNetworkRequest, studioResultInputsNow, studioViewIsOutdated, withResultInputs } from "./studioResultInputs";
import { describeBifurcation } from "./viewDescriptions";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const { navigation } = dom.happyDOM.settings, follows = { ...navigation };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;
/** Holds the service's next answer from a path until it is let go; nothing in it is read or changed. */
let held: { path: string; until: Promise<void>; arrived: () => void } | null = null;
/** What lets go the answers that a case has held. */
const holding: (() => void)[] = [];

/** The names of the files that the page has saved. */
const files: string[] = [];

/**
 * Note the name of a file as the page saves it.
 *
 * @param event - The press on a link that the page has made for the file.
 */
function noteFile({ target }: Event): void {
  if (target instanceof HTMLAnchorElement) files.push(target.download);
}

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  // A download link saves a file and leaves the page where it is; this DOM would otherwise follow it.
  Object.assign(navigation, { disableMainFrameNavigation: true, disableFallbackToSetURL: true });
  document.addEventListener("click", noteFile, true);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    afterAsyncResponse: async ({ request }) => {
      if (held?.path !== new URL(request.url).pathname) return;
      const { until, arrived } = held;
      held = null;
      arrived();
      await until;
    },
  };
}, 90_000);

/**
 * Hold the service's next answer from a path.
 *
 * @param path - The path.
 * @returns A promise of its arrival, and what lets it go on to the page.
 */
function hold(path: string): { arrived: Promise<void>; letGo: () => void } {
  let letGo: () => void = () => undefined, arrive: () => void = () => undefined;
  const until = new Promise<void>((settle) => { letGo = settle; });
  const arrived = new Promise<void>((settle) => { arrive = settle; });
  held = { path, until, arrived: arrive };
  holding.push(letGo);
  return { arrived, letGo };
}

/** Wait until nothing runs any more, and nothing is about to: an edit starts its run after a short delay. */
async function idle(): Promise<void> {
  await new Promise((resolve) => { setTimeout(resolve, STUDIO_AUTO_SIMULATE_DELAY_MS + 50); });
  await expect.poll(() => get().isSimulating || get().simulationQueued, { timeout: 60_000, interval: 25 }).toBe(false);
}

afterEach(async () => {
  held = null;
  // A case that failed while it held an answer must not hold up the next one.
  for (const letGo of holding.splice(0)) letGo();
  files.length = 0;
  await idle();
  useStudioStore.setState(initial, true);
}, 90_000);

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  Object.assign(navigation, follows);
  document.removeEventListener("click", noteFile, true);
  await server?.stop();
});

/** Every view of a result, with the field that holds it. */
const VIEWS = [
  ["trace", "result"], ["phase", "result"], ["isi", "result"], ["fi-curve", "fiResult"], ["bifurcation", "bifResult"],
  ["sensitivity", "sensResult"], ["precision", "precResult"], ["heatmap", "heatmapResult"], ["compare", "compareResult"],
  ["freq", "freqResult"], ["sta", "staResult"], ["multi", "multiResults"], ["network", "networkResult"], ["characterize", "charResult"],
] as const;
type View = (typeof VIEWS)[number][0];

/**
 * List the views that say that their result is outdated.
 *
 * @returns Their names.
 */
const outdated = (): View[] => VIEWS.map(([view]) => view).filter((activeTab) => studioViewIsOutdated({ ...get(), activeTab }));

describe("a result on the page", () => {
  beforeEach(async () => {
    // A cell that oscillates by itself, short enough for every analysis of it.
    await get().loadPreset("fitzhugh_oscillator");
    // With a threshold it has spikes, and so a spike-triggered average.
    useStudioStore.setState({ sweepParam: "a", sweepParamY: "b", duration: 200, threshold: "v > 1" });
    await get().runSimulation();
  }, 120_000);

  it("is outdated as soon as a setting that it depends on is another one, and not before", async () => {
    await get().runFICurve();
    await get().runBifurcation();
    await get().runSensitivity();
    await get().runHeatmap();
    await get().runPrecision();
    await get().loadModels();
    get().setCompareModel("LapicqueNeuron");
    await get().runCompare("LapicqueNeuron");
    await get().runFreqResponse();
    await get().runMultiSimulate(["AdExNeuron", "LapicqueNeuron"]);
    await get().runNetwork();
    get().computeSTA();
    expect(get().error).toBeNull();
    expect(VIEWS.filter(([, name]) => get()[name] === null)).toEqual([["characterize", "charResult"]]);
    // Several models and the network have thresholds and parameters of their own.
    const ofTheExperiment: View[] = [
      "trace", "phase", "isi", "fi-curve", "bifurcation", "sensitivity", "precision", "heatmap", "compare", "freq", "sta",
    ];

    const change = (patch: Partial<StudioState>): View[] => {
      const before = get();
      useStudioStore.setState(patch);
      const views = outdated();
      useStudioStore.setState(before, true);
      return views;
    };
    expect(change({})).toEqual([]);
    expect(change({ current: 0.7 })).toEqual([...ofTheExperiment, "multi"]);
    expect(change({ threshold: "v > 0.9" })).toEqual(ofTheExperiment);
    expect(change({ protocol: "ramp" })).toEqual([...ofTheExperiment, "multi"]);
    expect(change({ frequencyHz: 20 })).toEqual([...ofTheExperiment, "multi"]);
    expect(change({ trial: "fresh" })).toEqual([...ofTheExperiment, "multi"]);
    expect(change({ seed: 7 })).toEqual([...ofTheExperiment, "multi"]);
    expect(change({ duration: 150 })).toEqual([...ofTheExperiment, "multi", "network"]);
    expect(change({ dt: 0.05 })).toEqual([...ofTheExperiment, "network"]);
    expect(change({ networkParams: { ...get().networkParams, ext_rate: 9 } })).toEqual(["network"]);
    expect(change({ modelQFormat: "Q4.12" })).toEqual(["precision"]);
    expect(change({ compareModel: "AdExNeuron" })).toEqual(["compare"]);
    expect(change({ compareModel: "" })).toEqual(["compare"]);
    // A sweep belongs to the parameters it swept, in their order; the second one is that of the heatmap alone.
    expect(change({ sweepParam: "b", sweepParamY: "a" })).toEqual(["bifurcation", "heatmap"]);
    expect(change({ sweepParam: "" })).toEqual(["bifurcation", "heatmap"]);
    expect(change({ sweepParamY: "tau" })).toEqual(["heatmap"]);
    // A model that is not in the list any more is not chosen either.
    expect(change({ models: get().models.filter(({ name }) => name !== "LapicqueNeuron") })).toEqual(["compare"]);
    expect(change({ odeParams: { ...get().odeParams, a: 0.8 } })).toEqual(ofTheExperiment);
    // Settings that cannot be identified are not those of any result.
    expect(change({ current: Number.POSITIVE_INFINITY })).toEqual([...ofTheExperiment, "multi"]);
  }, 400_000);

  it("is saved as a file only while the settings on the page are its own", async () => {
    await get().runFreqResponse();
    await get().runFICurve();
    /** Ask for every file of a view, and list the ones that were saved. */
    const saved = (activeTab: View): string[] => {
      const before = files.length;
      useStudioStore.setState({ activeTab, error: null });
      for (const save of [get().exportData, get().exportCSV, get().exportSVG]) save();
      return files.slice(before);
    };
    const run = saved("trace");
    expect(run.map((name) => name.split(".").at(-1))).toEqual(["json", "csv", "svg"]);
    expect(saved("freq")).toEqual(["frequency-response.json", "frequency-response.csv"]);
    expect(get().error).toBe("Download the frequency response as JSON or CSV.");

    useStudioStore.setState({ current: 0.7 });
    for (const view of ["trace", "freq", "fi-curve"] as const) {
      expect([saved(view), get().error]).toEqual([[], OUTDATED_EXPORT]);
    }
    useStudioStore.setState({ current: 0.5 });
    expect([saved("trace"), get().error]).toEqual([run, null]);
    // Every other view saves the run, which can be up to date when the view is not, and the other way round.
    useStudioStore.setState({ resultInputs: { ...get().resultInputs, fiResult: "another", freqResult: "another" } });
    expect([saved("fi-curve"), get().error]).toEqual([run, null]);
    expect([saved("freq"), get().error]).toEqual([[], OUTDATED_EXPORT]);
  }, 120_000);

  it("is not outdated any more once it was computed again", async () => {
    await get().runPrecision();
    get().setCurrent(0.7);
    await idle();
    expect(get().activeTab).toBe("precision");
    // The trace follows an edit by itself, and an analysis does not.
    expect(outdated()).toEqual(["precision"]);
    await get().runPrecision();
    expect(outdated()).toEqual([]);
    // Of all results only this one depends on the number format.
    useStudioStore.setState({ modelQFormat: "Q4.12" });
    expect(outdated()).toEqual(["precision"]);
  }, 120_000);

  it("of the spike-triggered average is outdated if the trace it was taken from was", () => {
    useStudioStore.setState({ current: 0.7 });
    get().computeSTA();
    expect(get().staResult).not.toBeNull();
    expect(outdated()).toEqual(["trace", "phase", "isi", "sta"]);
    useStudioStore.setState({ current: 0.5 });
    expect(outdated()).toEqual([]);
  });

  describe.each([
    ["multi", "multiResults", "/api/multi-simulate", () => get().runMultiSimulate(["LapicqueNeuron"]), () => get().runMultiSimulate(["NoSuchNeuron"])],
    ["network", "networkResult", "/api/network/ei", () => get().runNetwork(), () => { get().setNetworkParam("n_exc", -1); return get().runNetwork(); }],
  ] as const)("in the view %s, asked for before the settings became others", (view, name, path, run, refused) => {
    /** Start a run, and change the duration while its answer is on the way. */
    const overtake = async (start: () => Promise<void>): Promise<void> => {
      const { arrived, letGo } = hold(path);
      const running = start();
      await arrived;
      get().setDuration(150);
      await expect.poll(() => get().simulationQueued, { timeout: 10_000 }).toBe(true);
      const said: string[] = [];
      const leave = useStudioStore.subscribe(({ error }) => { if (error !== null) said.push(error); });
      letGo();
      await running;
      await idle();
      leave();
      // The simulation that was waiting takes a message away as it starts, so none may appear before it either.
      expect(said).toEqual([]);
      // The simulation that was waiting has run, with the settings that are on the page.
      expect(get().result?.experiment?.steps.duration_requested_ms).toBe(150);
      expect([get()[name], get().error]).toEqual([null, null]);
    };

    it("does not reach the page", async () => {
      await overtake(run);
      await run();
      expect([get()[name] === null, get().error, outdated()]).toEqual([false, null, []]);
      expect(get().activeTab).toBe(view);
      useStudioStore.setState({ duration: 140 });
      expect(outdated()).toContain(view);
    }, 150_000);

    it("does not reach the page with its refusal either", async () => {
      await overtake(refused);
      await refused();
      expect(get()[name]).toBeNull();
      expect(get().error).not.toBeNull();
    }, 150_000);
  });
});

it("of a model is not saved before its details have come, nor while the run after an edit is on the way", async () => {
  const details = hold("/api/models/ATypeKNeuron");
  const choosing = get().selectModel("ATypeKNeuron");
  await details.arrived;
  get().setDuration(110);
  // The run that the edit asks for waits for the model, so the page has nothing to save.
  await expect.poll(() => get().simulationQueued, { timeout: 10_000 }).toBe(true);
  get().exportCSV();
  expect([get().result, outdated(), files]).toEqual([null, [], []]);
  details.letGo();
  // A model is open once its first run is over.
  await choosing;
  await idle();
  const first = get().result;
  expect([first?.dt, first?.experiment?.steps.duration_requested_ms, get().error, outdated()]).toEqual([0.5, 110, null, []]);

  // The next edit brings another run, whose answer is held.
  const next = hold("/api/models/simulate");
  get().setDuration(120);
  await next.arrived;
  expect([get().isSimulating, get().result === first]).toEqual([true, true]);
  expect(outdated()).toEqual(["trace", "phase", "isi"]);
  get().exportCSV();
  expect([files, get().error]).toEqual([[], OUTDATED_EXPORT]);
  next.letGo();
  await idle();
  expect([get().result?.experiment?.steps.duration_requested_ms, outdated()]).toEqual([120, []]);
  get().exportCSV();
  expect(files).toHaveLength(1);
}, 90_000);

describe("a sweep whose job is on the way", () => {
  beforeEach(async () => {
    await get().loadPreset("fitzhugh_oscillator");
    await idle();
    useStudioStore.setState({ duration: 40, sweepParam: "a", sweepParamY: "b" });
    await get().runSimulation();
  }, 90_000);

  it.each([
    ["bifurcation", "bifResult", () => get().runBifurcation(), { sweepParam: "tau" }],
    ["heatmap", "heatmapResult", () => get().runHeatmap(), { sweepParam: "tau" }],
    ["heatmap", "heatmapResult", () => get().runHeatmap(), { sweepParamY: "tau" }],
    ["heatmap", "heatmapResult", () => get().runHeatmap(), { sweepParam: "b", sweepParamY: "a" }],
  ] as const)("does not bring a %s (%s) once other parameters are chosen", async (view, name, run, others) => {
    const { arrived, letGo } = hold("/api/analysis/jobs");
    const running = run();
    await arrived;
    useStudioStore.setState(others);
    letGo();
    await running;
    expect(get()).toMatchObject({ [name]: null, error: null, isSimulating: false, analysisExperimentKey: null, heatmapExperimentKey: null });

    // Chosen again before the end, they are those of the job.
    const again = hold("/api/analysis/jobs");
    useStudioStore.setState({ sweepParam: "a", sweepParamY: "b" });
    const repeated = run();
    await again.arrived;
    useStudioStore.setState(others);
    useStudioStore.setState({ sweepParam: "a", sweepParamY: "b" });
    again.letGo();
    await repeated;
    expect([get()[name] === null, get().error, outdated()]).toEqual([false, null, []]);
    useStudioStore.setState(others);
    expect(outdated()).toEqual([view]);
  }, 200_000);
});

describe("a comparison whose answer is on the way", () => {
  beforeEach(async () => {
    await get().loadModels();
    await get().selectModel("LapicqueNeuron");
    await idle();
    get().setCompareModel("AdExNeuron");
  }, 90_000);

  it.each([
    ["result", "another model", "AdExNeuron", "ThetaNeuron"], ["result", "no model", "AdExNeuron", ""],
    ["refusal", "another model", "NoSuchNeuron", "ThetaNeuron"], ["refusal", "no model", "NoSuchNeuron", ""],
  ])("does not bring its %s once %s is chosen as model B", async (kind, _, asked, next) => {
    const { arrived, letGo } = hold("/api/compare");
    const running = get().runCompare(asked);
    await arrived;
    get().setCompareModel(next);
    letGo();
    await running;
    expect(get()).toMatchObject({ compareResult: null, error: null, isSimulating: false, analysisExperimentKey: null });

    // The same request reaches the page when nothing else was chosen meanwhile.
    get().setCompareModel("AdExNeuron");
    await get().runCompare(asked);
    expect([get().compareResult !== null, get().error === null]).toEqual(kind === "result" ? [true, true] : [false, false]);
  }, 60_000);
});

it("a comparison is outdated beside the refusal of another one, until its own model B is chosen again", async () => {
  await get().loadModels();
  await get().selectModel("HuberBraunNeuron");
  // One more than the largest seed that a Poisson neuron takes; the page's model takes it.
  useStudioStore.setState({ seed: 65_536, activeTab: "compare" });
  await idle();
  get().setCompareModel("AdExNeuron");
  await get().runCompare("AdExNeuron");
  const { compareResult } = get();
  expect([compareResult === null, get().error, studioViewIsOutdated(get())]).toEqual([false, null, false]);

  get().setCompareModel("PoissonNeuron");
  await get().runCompare("PoissonNeuron");
  expect(get().error).toContain("65535");
  expect(get().compareResult).toBe(compareResult);
  expect(studioViewIsOutdated(get())).toBe(true);
  get().setCompareModel("AdExNeuron");
  expect(studioViewIsOutdated(get())).toBe(false);
}, 90_000);

it("of a characterised model is outdated once a parameter of the model is another one", async () => {
  await get().selectModel("LapicqueNeuron");
  get().runCharacterize();
  await expect.poll(() => get().charResult, { timeout: 90_000 }).not.toBeNull();
  expect(outdated()).toEqual([]);
  const { modelParams } = get(), [name, value] = Object.entries(modelParams)[0] ?? ["", 0];
  useStudioStore.setState({ activeTab: "characterize", modelParams: { ...modelParams, [name]: Number(value) + 1 } });
  expect(outdated()).toEqual(["trace", "phase", "isi", "characterize"]);
  get().exportSVG();
  expect([files, get().error]).toEqual([[], OUTDATED_EXPORT]);
  useStudioStore.setState({ modelParams, resultInputs: { ...get().resultInputs, result: "another" } });
  get().exportSVG();
  expect(files).toEqual(["characterisation.svg"]);
  // The figures of a characterisation are those of its run.
  get().exportData();
  expect(files).toEqual(["characterisation.svg"]);
}, 150_000);

/** What each kind of experiment needs for a result in every view, and the view that it does not have. */
const EXPERIMENTS = {
  equations: {
    // A cell that oscillates by itself; with a threshold it has spikes, and so a spike-triggered average.
    open: () => get().loadPreset("fitzhugh_oscillator"),
    settings: { sweepParam: "a", sweepParamY: "b", duration: 200, threshold: "v > 1" },
    other: 0.7, missing: "characterize",
  },
  model: {
    open: () => get().selectModel("LapicqueNeuron"),
    settings: { sweepParam: "capacitance", sweepParamY: "series_resistance", current: 3, duration: 100 },
    other: 5, missing: "precision",
  },
} as const;

it.each(["equations", "model"] as const)("of every kind stays only with its own current, model and project on one page: %s", async (kind) => {
  const { open, settings, other, missing } = EXPERIMENTS[kind];
  await open();
  // Another project of the same experiment, saved before; only its drive differs.
  useStudioStore.setState({ ...settings, current: other });
  const project = `kept results, ${kind}`;
  await get().saveProjectToServer(project);
  useStudioStore.setState({ current: kind === "model" ? 3 : 0.6 });
  await get().runSimulation();
  await get().runFICurve();
  await get().runBifurcation();
  await get().runSensitivity();
  await get().runHeatmap();
  if (kind === "equations") await get().runPrecision();
  await get().loadModels();
  get().setCompareModel("ThetaNeuron");
  await get().runCompare("ThetaNeuron");
  await get().runFreqResponse();
  await get().runMultiSimulate(["AdExNeuron", "LapicqueNeuron"]);
  await get().runNetwork();
  get().computeSTA();
  if (kind === "model") {
    get().runCharacterize();
    await expect.poll(() => get().charResult, { timeout: 120_000 }).not.toBeNull();
  }
  /** The views that show a result of the experiment on the page. */
  const kept = (): View[] => VIEWS.filter(([activeTab, name]) => get()[name] !== null && !studioViewIsOutdated({ ...get(), activeTab })).map(([view]) => view);
  const all = VIEWS.map(([view]) => view).filter((view) => view !== missing);
  expect([get().error, kept()]).toEqual([null, all]);
  const complete = get();
  /** Ask for the files of a view of its own, and list the ones that were saved. */
  const saved = (): string[] => {
    files.length = 0;
    useStudioStore.setState({ activeTab: "freq" });
    get().exportData();
    useStudioStore.setState({ activeTab: "characterize" });
    get().exportSVG();
    return [...files];
  };
  const pictures = kind === "model" ? ["characterisation.svg"] : [];
  expect(saved()).toEqual(["frequency-response.json", ...pictures]);

  // The run follows by itself, and nothing else does. Two results are not of the cell on the page: a
  // comparison of several models names its own and has only the drive in common, and the network has
  // only the length and the step of the run, which another project or model can share.
  for (const [change, models] of [
    [() => { get().setCurrent(other); return Promise.resolve(); }, []],
    [() => get().selectModel("AdExNeuron"), ["multi"]],
    [() => get().loadProjectFromServer(project), []],
  ] as const) {
    useStudioStore.setState(complete, true);
    expect(kept()).toEqual(all);
    await change();
    // A project that is opened runs once the details of its model have come.
    await expect.poll(() => [get().error, get().result === null || get().result === complete.result], { timeout: 60_000 }).toEqual([null, false]);
    await idle();
    expect(kept().filter((view) => view !== "network")).toEqual(["trace", "phase", "isi", ...models]);
    expect(saved()).toEqual([]);
  }

  // A sweep computed again is another one, although its description in one sentence can read the same.
  await get().runBifurcation();
  const [before, after] = [complete.bifResult, get().bifResult];
  if (before === null || after === null) throw new Error(`No sweep: ${String(get().error)}`);
  expect(kept()).toContain("bifurcation");
  expect(after.analysis_metadata.result_sha256).not.toBe(before.analysis_metadata.result_sha256);
  expect(describeBifurcation(after).table.rows).not.toEqual(describeBifurcation(before).table.rows);
}, 700_000);

describe("what a result was computed with", () => {
  it("is written down for the results in a patch and kept for the others", () => {
    const state = { ...initial, resultInputs: { result: "one", fiResult: "two" } };
    expect(withResultInputs({ fiResult: null, error: null }, "three", state))
      .toEqual({ fiResult: null, error: null, resultInputs: { result: "one", fiResult: "three" } });
  });

  it("is not guessed where nobody wrote it down, and unknown where it had no identity", async () => {
    await get().loadPreset("fitzhugh_oscillator");
    expect(studioViewIsOutdated({ ...get(), activeTab: "trace", resultInputs: {} })).toBe(false);
    expect(studioViewIsOutdated({ ...get(), activeTab: "trace", resultInputs: { result: null } })).toBe(true);
    expect(studioViewIsOutdated({ ...get(), activeTab: "trace", current: Number.NaN, resultInputs: { result: null } })).toBe(true);
    expect(studioViewIsOutdated({ ...get(), activeTab: "trace", result: null, resultInputs: { result: "other" } })).toBe(false);
  }, 60_000);

  it("holds the step of a network in milliseconds, whatever the clock of the model counts", async () => {
    await get().selectModel("LapicqueNeuron");
    const state = get(), { modelDetail } = state;
    if (modelDetail === null) throw new Error("The model has no details.");
    const inSeconds: StudioState = { ...state, dt: 0.0001, modelDetail: { ...modelDetail, clock: { ...modelDetail.clock, unit: "s" } as NonNullable<typeof modelDetail.clock> } };
    expect(studioNetworkRequest(state)).toEqual({ ...state.networkParams, dt: state.dt, duration: state.duration });
    expect(studioNetworkRequest(inSeconds).dt).toBeCloseTo(0.1, 12);
    expect(studioNetworkRequest({ ...inSeconds, sourceMode: "ode" }).dt).toBe(0.0001);
    expect(studioResultInputsNow("networkResult", inSeconds)).not.toBe(studioResultInputsNow("networkResult", { ...inSeconds, sourceMode: "ode" }));
  }, 60_000);
});
