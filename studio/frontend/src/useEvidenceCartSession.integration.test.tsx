// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the evidence cart of a page: runs of a live service that go into it, and the file it is saved as
// @vitest-environment happy-dom

import { resolveObjectURL } from "node:buffer";
import { once } from "node:events";
import { createServer } from "node:net";
import type { Window } from "happy-dom";
import { StrictMode, useEffect } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "./candidateTestServer";
import EvidenceCartStrip from "./components/EvidenceCartStrip";
import { verifyEvidenceCartExportRoundTrip, type EvidenceCartExportBundle } from "./evidenceCart";
import { useStudioStore } from "./stores/studio";
import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "./studioAutoSimulation";
import { useEvidenceCartSession, type EvidenceCartSession } from "./useEvidenceCartSession";

const dom = window as unknown as Window;
const { fetch: settings, navigation } = dom.happyDOM.settings;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor, navigation: { ...navigation } };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
const MODEL = "SCLapicqueLIFNeuron";
let server: CandidateTestServer | undefined;
/** An address where nothing listens. */
let gone = "";
let host: HTMLElement;
let root: Root;
let session: EvidenceCartSession | undefined;
/** Holds the page's next request back until the case lets it leave; nothing in it is changed. */
let departure: Promise<void> | null = null;
/** The files the page has saved. */
const saved: { name: string; text: Promise<string> | undefined }[] = [];
const watch = (event: Event) => {
  const link = event.target;
  if (link instanceof HTMLAnchorElement && link.download !== "") saved.push({ name: link.download, text: resolveObjectURL(link.href)?.text() });
};

/** The two ways into the cart, where the page keeps what each brought, and what it says of one it cannot identify. */
const RUNS = [
  { kind: "simulation", action: "runSimulationIntoCart", slot: "result", finished: "The run finished" },
  { kind: "analysis", action: "runAnalysisIntoCart", slot: "fiResult", finished: "The analysis finished" },
] as const;

/** The cart as the workspace shows it. */
function Cart() {
  const cart = useEvidenceCartSession();
  useEffect(() => { session = cart; });
  return <EvidenceCartStrip cart={cart.cart} error={cart.error} lastExport={cart.exportBundle} onExport={() => { void cart.exportSessionCart().catch(() => undefined); }} />;
}

/** The cart now. */
function cart(): EvidenceCartSession {
  if (session === undefined) throw new Error("The page has no cart.");
  return session;
}

/** Read the page until it shows what is expected. */
const shown = <Read,>(read: () => Read) => expect.poll(read);

/** Let React draw what has been set: a drawing asked for now comes with all that was set before it. */
async function drawn(): Promise<void> {
  session = undefined;
  root.render(<StrictMode><Cart /></StrictMode>);
  await shown(() => session !== undefined).toBe(true);
}

/** What the page says beside the cart. */
const said = () => host.querySelector('[style*="--danger"]')?.textContent ?? null;

/**
 * Choose a model whose run is not on the page yet.
 *
 * @param name - The model.
 */
async function choose(name: string): Promise<void> {
  await get().selectModel(name);
  await expect.poll(() => get().isSimulating || get().simulationQueued).toBe(false);
  expect(get().error).toBeNull();
  useStudioStore.setState({ result: null, fiResult: null });
}

/**
 * Do something with a page to which every result comes without a digest that can be read.
 *
 * This service seals every result. The page takes one from a service that does not as it comes, so the digest is taken
 * out of the real one on the page itself.
 *
 * @param act - What to do.
 */
async function withoutDigest(act: () => Promise<void>): Promise<void> {
  const leave = useStudioStore.subscribe(({ result, fiResult }) => {
    if (result !== null && result.run_metadata.result_sha256 !== "") {
      useStudioStore.setState({ result: { ...result, run_metadata: { ...result.run_metadata, result_sha256: "" } } });
    }
    if (fiResult !== null && fiResult.analysis_metadata.result_sha256 !== "") {
      useStudioStore.setState({ fiResult: { ...fiResult, analysis_metadata: { ...fiResult.analysis_metadata, result_sha256: "" } } });
    }
  });
  try { await act(); } finally { leave(); }
}

beforeAll(async () => {
  const listener = createServer().listen(0, "127.0.0.1");
  await once(listener, "listening");
  const address = listener.address();
  if (address === null || typeof address === "string") throw new Error("No port was given out.");
  gone = `http://127.0.0.1:${String(address.port)}`;
  listener.close();
  await once(listener, "close");
  server = await startCandidateTestServer();
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = { beforeAsyncRequest: async () => { await departure; } };
  // A download link saves a file and leaves the page where it is; this DOM would otherwise follow it.
  navigation.disableMainFrameNavigation = true;
  navigation.disableFallbackToSetURL = true;
  document.addEventListener("click", watch, true);
});

beforeEach(async () => {
  dom.happyDOM.setURL(server?.origin ?? "");
  await choose(MODEL);
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  root.render(<StrictMode><Cart /></StrictMode>);
  await shown(() => session?.cart.items).toEqual([]);
});

afterEach(async () => {
  root.unmount();
  session = undefined;
  departure = null;
  // A change of the source near the end of a case may have asked for a run of its own.
  await new Promise((settle) => { setTimeout(settle, STUDIO_AUTO_SIMULATE_DELAY_MS); });
  await expect.poll(() => get().isSimulating || get().simulationQueued).toBe(false);
  await dom.happyDOM.waitUntilComplete();
  host.remove();
  saved.length = 0;
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  document.removeEventListener("click", watch, true);
  Object.assign(navigation, original.navigation);
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server?.stop();
});

describe.each(RUNS)("a finished $kind", ({ kind, action, slot, finished }) => {
  it("goes into the cart once with all that came, also when it is asked for twice, and a repeat is refused in words", async () => {
    await Promise.all([cart()[action](), cart()[action]()]);
    await shown(() => cart().cart.items.length).toBe(1);
    const [entry] = cart().cart.items, came = get()[slot];
    expect(entry).toMatchObject({ kind, sourceName: MODEL, payload: { source_mode: "model" } });
    expect(entry?.payload).toMatchObject(kind === "simulation" ? { ...came } : { analysis_kind: "fi_curve", result: came });
    expect(said()).toBeNull();

    await cart()[action]();
    await shown(said).toBe(`${finished}. The evidence cart holds its result already, so it was not added again.`);
    expect(get()[slot]).not.toBe(came);
    expect(cart().cart.items).toEqual([entry]);

    // What was said is of that run, and goes with the next one, also when it fails.
    dom.happyDOM.setURL(gone);
    await cart()[action]();
    await drawn();
    expect(get().error).toMatch(/ECONNREFUSED/);
    expect(said()).toBeNull();
  });

  it("goes into the cart also when its result was on the page before", async () => {
    await (kind === "simulation" ? get().runSimulation() : get().runFICurve());
    expect(get()[slot]).not.toBeNull();
    expect(cart().cart.items).toEqual([]);
    await cart()[action]();
    await shown(() => cart().cart.items.length).toBe(1);
    expect(said()).toBeNull();
  });

  it("is in the cart already when another one stood between", async () => {
    const { duration } = get();
    for (const [wanted, held] of [[duration, 1], [duration * 2, 2], [duration, 2]] as const) {
      useStudioStore.setState({ duration: wanted });
      await cart()[action]();
      await shown(() => cart().cart.items.length).toBe(held);
    }
    await shown(said).toMatch(/holds its result already/);
  });

  it("stays when the equations are chosen as soon as it is there, which takes it off the page", async () => {
    const leave = useStudioStore.subscribe((state, before) => {
      if (state[slot] !== null && state[slot] !== before[slot]) setTimeout(() => { state.setSourceMode("ode"); }, 0);
    });
    try { await cart()[action](); } finally { leave(); }
    await shown(() => get().sourceMode).toBe("ode");
    expect(get()[slot]).toBeNull();
    await shown(() => cart().cart.items.map(({ sourceName }) => sourceName)).toEqual([MODEL]);
    expect(cart().cart.items[0]).toMatchObject({ payload: { source_mode: "model" } });
  });

  it("bears the name of the model it was asked for, wherever the page is when the run ends", async () => {
    // No click gets between a result and the end of its run, but the store may: the name is taken when the run starts.
    const leave = useStudioStore.subscribe((state, before) => {
      if (state[slot] !== null && state[slot] !== before[slot]) {
        useStudioStore.setState({ sourceMode: "ode", selectedModelName: "AdExNeuron" });
      }
    });
    try { await cart()[action](); } finally { leave(); }
    await shown(() => cart().cart.items.length).toBe(1);
    expect([get().sourceMode, get().selectedModelName]).toEqual(["ode", "AdExNeuron"]);
    expect(cart().cart.items[0]).toMatchObject({ sourceName: MODEL, payload: { source_mode: "model" } });
  });

  it("is one entry beside that of another model", async () => {
    await cart()[action]();
    await choose("AdExNeuron");
    await cart()[action]();
    await shown(() => cart().cart.items.map(({ sourceName }) => sourceName)).toEqual([MODEL, "AdExNeuron"]);
  });

  it("that the service cannot be asked for leaves the cart alone, which says nothing: the run does", async () => {
    dom.happyDOM.setURL(gone);
    await cart()[action]();
    await drawn();
    expect(get().error).toMatch(/ECONNREFUSED/);
    expect(cart().cart.items).toEqual([]);
    expect(said()).toBeNull();
  });

  it("without a digest that can be read is not added, and the page says why", async () => {
    await withoutDigest(() => cart()[action]());
    await shown(said).toBe(`${finished}, but its result carries no readable digest, so it was not added to the `
      + "evidence cart: an entry the cart cannot identify could not be verified.");
    expect(cart().cart.items).toEqual([]);

    // The next one that can be identified is added, and the page takes back what it said.
    await cart()[action]();
    await shown(() => cart().cart.items.length).toBe(1);
    expect(said()).toBeNull();

    // A failed run leaves the result before it on the page. That one is not spoken of a second time.
    await choose("AdExNeuron");
    await withoutDigest(() => cart()[action]());
    await shown(said).toMatch(/no readable digest/);
    await cart().exportSessionCart();
    await shown(said).toBeNull();
    dom.happyDOM.setURL(gone);
    await cart()[action]();
    await drawn();
    expect(get().error).toMatch(/ECONNREFUSED/);
    expect(said()).toBeNull();
    expect(cart().cart.items).toHaveLength(1);
  });
});

describe("a run whose settings change before it ends", () => {
  /**
   * Ask for a run, change the duration while its request waits, and let it end.
   *
   * @param action - The way into the cart.
   */
  async function overtaken(action: (typeof RUNS)[number]["action"]): Promise<void> {
    let go: () => void = () => undefined;
    departure = new Promise((settle) => { go = settle; });
    const running = cart()[action]();
    expect(get().isSimulating).toBe(true);
    get().setDuration(get().duration * 2);
    go();
    await running;
  }

  it("does not reach the cart, the page says so, and the next one is added", async () => {
    await overtaken("runSimulationIntoCart");
    await shown(said).toBe("The settings changed during the run, so its result was not added to the evidence cart. "
      + "Start it again for the settings now on the page.");
    expect(get().error).toBeNull();
    expect(cart().cart.items).toEqual([]);

    // The page runs the new settings by itself, and that run is nobody's evidence.
    await shown(() => get().result?.experiment?.steps.duration_requested_ms).toBe(get().duration);
    expect(cart().cart.items).toEqual([]);
    await cart().runSimulationIntoCart();
    await shown(() => cart().cart.items.length).toBe(1);
    expect(said()).toBeNull();
  });

  it("is told by the view itself when it is an analysis", async () => {
    await overtaken("runAnalysisIntoCart");
    await drawn();
    expect(get().withdrawnRuns).toContain("fi-curve");
    expect(cart().cart.items).toEqual([]);
    expect(said()).toBeNull();
  });
});

describe("the file of the cart", () => {
  it("holds every entry in order, can be checked, and is out of date with the next entry", async () => {
    await cart().runSimulationIntoCart();
    await shown(() => cart().cart.items.length).toBe(1);
    expect(cart().exportSatisfiesGuided).toBe(false);
    await cart().exportSessionCart();
    await shown(() => cart().exportSatisfiesGuided).toBe(true);
    await cart().runAnalysisIntoCart();
    await shown(() => cart().cart.items.length).toBe(2);
    expect(cart().exportSatisfiesGuided).toBe(false);
    await cart().exportSessionCart();
    await shown(() => cart().exportSatisfiesGuided).toBe(true);

    expect(saved).toHaveLength(2);
    const files = await Promise.all(saved.map(async ({ text }) => JSON.parse(await text ?? "null") as EvidenceCartExportBundle));
    expect(files.map(({ entries }) => entries.map((entry) => entry.kind))).toEqual([["simulation"], ["simulation", "analysis"]]);
    expect(files[1]).toEqual(cart().exportBundle);
    for (const file of files) expect(await verifyEvidenceCartExportRoundTrip(file)).toEqual({ ok: true });
  });

  it("that the browser cannot save is told, the cart keeps its entries, and it is saved the next time", async () => {
    await cart().runSimulationIntoCart();
    await shown(() => cart().cart.items.length).toBe(1);
    // A document without a body has no place for the link that saves a file.
    const { body } = document;
    body.remove();
    try { await expect(cart().exportSessionCart()).rejects.toThrow(TypeError); } finally { document.documentElement.append(body); }
    await shown(said).toMatch(/append/);
    expect(cart()).toMatchObject({ exportBundle: null, exportSatisfiesGuided: false });
    expect(cart().cart.items).toHaveLength(1);
    expect(saved).toEqual([]);

    await cart().exportSessionCart();
    await shown(() => cart().exportSatisfiesGuided).toBe(true);
    expect(said()).toBeNull();
    expect(saved).toHaveLength(1);
  });

  it("is refused while the cart is empty, and that is taken back as soon as an analysis begins", async () => {
    await expect(cart().exportSessionCart()).rejects.toThrow(/cart/i);
    await shown(said).toMatch(/cart/i);
    let go: () => void = () => undefined;
    departure = new Promise((settle) => { go = settle; });
    const running = cart().runAnalysisIntoCart();
    await shown(said).toBeNull();
    expect(get().isSimulating).toBe(true);
    go();
    await running;
    await shown(() => cart().cart.items.length).toBe(1);
  });
});
