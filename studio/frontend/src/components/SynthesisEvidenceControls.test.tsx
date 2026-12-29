// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the evidence of a synthesis run, gathered and fetched from the panel of the run

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { createHash } from "node:crypto";
import { resolveObjectURL } from "node:buffer";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { renderToStaticMarkup } from "react-dom/server";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import SynthesisDashboard from "./SynthesisDashboard";
import SynthesisEvidenceControls from "./SynthesisEvidenceControls";

const dom = window as unknown as Window;
const { fetch: settings, navigation } = dom.happyDOM.settings;
const original = {
  headers: settings.requestHeaders, interceptor: settings.interceptor,
  main: navigation.disableMainFrameNavigation, fallback: navigation.disableFallbackToSetURL,
};
/** The mark of a request from the page's own origin, without which the service refuses to gather anything. */
const OWN = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;
let panel: HTMLElement;
let root: Root;
/** Holds the service's next bundle until it is let go; nothing in it is read or changed. */
let held: Promise<void> | null = null;
let letGo: () => void = () => undefined;
/** How often the page asked for a bundle. */
let asked = 0;

beforeAll(async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  server = await startCandidateTestServer();
  // A download stays with the test; the page is not left for it.
  navigation.disableMainFrameNavigation = true;
  navigation.disableFallbackToSetURL = true;
  settings.interceptor = {
    beforeAsyncRequest: ({ request }) => {
      if (request.url.endsWith("/api/studio/evidence/bundle")) asked += 1;
      return Promise.resolve();
    },
    afterAsyncResponse: async ({ request }) => {
      if (request.url.endsWith("/api/studio/evidence/bundle")) await held;
    },
  };
});

beforeEach(async () => {
  asked = 0;
  dom.happyDOM.setURL(server?.origin ?? "");
  settings.requestHeaders = OWN;
  useStudioStore.setState({
    sourceMode: "ode", svSource: "module parity(input a, b, output y); assign y = a ^ b; endmodule",
    synthTarget: "ice40", irText: "%0 = xor %a, %b",
  });
  panel = document.createElement("div");
  document.body.append(panel);
  root = createRoot(panel);
  await act(async () => { root.render(<SynthesisDashboard />); });
  await act(async () => { await dom.happyDOM.waitUntilComplete(); });
});

afterEach(async () => {
  held = null;
  letGo();
  await act(async () => { await dom.happyDOM.waitUntilComplete(); root.unmount(); });
  panel.remove();
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  navigation.disableMainFrameNavigation = original.main;
  navigation.disableFallbackToSetURL = original.fallback;
  Reflect.deleteProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT");
  await server?.stop();
});

/**
 * Wait until the page has come to a state; what arrives is drawn between two looks.
 *
 * @param state - Whether it has.
 */
async function shows(state: () => boolean): Promise<void> {
  await expect.poll(async () => {
    await act(async () => { await new Promise((resolve) => { setTimeout(resolve, 20); }); });
    return state();
  }, { interval: 30 }).toBe(true);
}

/** Synthesise the design for the chosen target. */
async function synthesise(): Promise<void> {
  const button = Array.from(panel.querySelectorAll("button")).find(({ textContent }) => textContent === "Synthesise");
  await act(async () => { button?.click(); });
  await shows(() => !get().isSimulating && get().latestSynthesisJobId !== null);
}

/** The export button of the run. */
function exporter(): HTMLButtonElement {
  const [button, ...more] = panel.querySelectorAll<HTMLButtonElement>('button[aria-label="Export synthesis evidence bundle"]');
  if (button === undefined || more.length > 0) throw new Error("The run has no single export.");
  return button;
}

/** Whether the export can be pressed, and what the pointer says of it. */
const offers = () => [!exporter().disabled, exporter().style.cursor];
/** What a screen reader announces of the evidence row by itself. */
const announced = () => Array.from(exporter().parentElement?.querySelectorAll('[role="alert"]') ?? [], ({ textContent }) => textContent);
/** What the evidence row of the run says. */
const row = () => exporter().parentElement?.textContent ?? "";
const list = () => panel.querySelector('[aria-label="Synthesis evidence bundle artefacts"]');

it("gathers the run's evidence once, names the bundle, and hands over each of its files", async () => {
  await synthesise();
  expect([row(), offers()]).toEqual([`Synthesis evidencejob ${String(get().latestSynthesisJobId)}Export`, [true, "pointer"]]);
  expect(list()).toBeNull();

  held = new Promise((resolve) => { letGo = resolve; });
  await act(async () => { exporter().click(); });
  expect(offers()).toEqual([false, "not-allowed"]);
  await act(async () => { exporter().click(); });
  await shows(() => asked > 0);
  letGo();
  await shows(() => !get().synthesisEvidenceBundleLoading);
  const bundle = get().synthesisEvidenceBundle;
  if (bundle === null) throw new Error(get().synthesisEvidenceBundleError ?? "The run has no bundle.");
  expect([asked, offers(), row().includes(`bundle ${bundle.bundle_id}`)]).toEqual([1, [true, "pointer"], true]);
  // The bundle is that of this run, and the page lists the whole of it.
  expect(bundle.artifact_paths).toContain(`evidence/jobs/${String(get().latestSynthesisJobId)}/record.json`);
  const files = [...list()?.querySelectorAll("button") ?? []];
  expect(files.map((file) => file.getAttribute("aria-label")))
    .toEqual(bundle.artifacts.map(({ relative_path }) => `Download synthesis evidence artefact ${relative_path}`));
  expect(files.length).toBeGreaterThan(1);

  // While the next bundle is gathered, the page offers no file of the former one.
  const locked = () => [...list()?.querySelectorAll("button") ?? []].map((file) => file.disabled);
  expect(locked()).toEqual(files.map(() => false));
  held = new Promise((resolve) => { letGo = resolve; });
  await act(async () => { exporter().click(); });
  expect([offers()[0], list()]).toEqual([false, null]);
  letGo();
  await shows(() => !get().synthesisEvidenceBundleLoading);
  const next = get().synthesisEvidenceBundle;
  expect([locked(), next?.bundle_id === bundle.bundle_id, row().includes(`bundle ${String(next?.bundle_id)}`)])
    .toEqual([next?.artifacts.map(() => false), false, true]);

  const saved: { name: string; bytes: Promise<ArrayBuffer | undefined> }[] = [];
  const keep = (event: Event) => {
    const link = event.target;
    if (link instanceof HTMLAnchorElement) saved.push({ name: link.download, bytes: resolveObjectURL(link.href)?.arrayBuffer() ?? Promise.resolve(undefined) });
  };
  document.addEventListener("click", keep, true);
  try {
    await act(async () => { [...list()?.querySelectorAll("button") ?? []].at(-1)?.click(); });
    await shows(() => saved.length > 0);
  } finally {
    document.removeEventListener("click", keep, true);
  }
  const last = next?.artifacts.at(-1);
  const bytes = await saved[0]?.bytes;
  expect([saved.length, last?.relative_path.endsWith(saved[0]?.name ?? "?")]).toEqual([1, true]);
  expect(createHash("sha256").update(new Uint8Array(bytes ?? new ArrayBuffer(0))).digest("hex")).toBe(last?.sha256);
});

it("hands over the files of a comparison of all targets, whose evidence is that of its own job", async () => {
  await synthesise();
  const all = Array.from(panel.querySelectorAll("button")).find(({ textContent }) => textContent === "All Targets");
  await act(async () => { all?.click(); });
  await shows(() => !get().isSimulating && get().multiTargetResult !== null);
  const job = String(get().latestMultiTargetSynthesisJobId);
  expect([job === String(get().latestSynthesisJobId), row()]).toEqual([false, `Synthesis evidencejob ${job}Export`]);
  await act(async () => { exporter().click(); });
  await shows(() => get().synthesisEvidenceBundle !== null);
  const file = get().synthesisEvidenceBundle?.artifacts.find(({ relative_path }) => relative_path.endsWith("/multi-target-result.json"));
  if (file === undefined) throw new Error("The bundle does not hold the comparison.");

  const saved: Promise<ArrayBuffer>[] = [];
  const keep = (event: Event) => {
    if (!(event.target instanceof HTMLAnchorElement)) return;
    const content = resolveObjectURL(event.target.href);
    if (content !== undefined) saved.push(content.arrayBuffer());
  };
  document.addEventListener("click", keep, true);
  try {
    const wanted = panel.querySelector<HTMLButtonElement>(`button[aria-label="Download synthesis evidence artefact ${file.relative_path}"]`);
    await act(async () => { wanted?.click(); });
    await shows(() => saved.length > 0);
  } finally { document.removeEventListener("click", keep, true); }
  const [bytes] = await Promise.all(saved);
  expect(createHash("sha256").update(new Uint8Array(bytes ?? new ArrayBuffer(0))).digest("hex")).toBe(file.sha256);
});

it("says why the evidence could not be gathered, until it can", async () => {
  await synthesise();
  expect(announced()).toEqual([]);
  settings.requestHeaders = [];
  await act(async () => { exporter().click(); });
  await shows(() => !get().synthesisEvidenceBundleLoading);
  const reason = get().synthesisEvidenceBundleError;
  if (reason === null) throw new Error("The service did not refuse.");
  expect([row().endsWith(`Export${reason}`), list(), offers()]).toEqual([true, null, [true, "pointer"]]);
  expect(announced()).toEqual([reason]);

  settings.requestHeaders = OWN;
  await act(async () => { exporter().click(); });
  await shows(() => !get().synthesisEvidenceBundleLoading);
  expect([get().synthesisEvidenceBundleError, row().includes(reason), list() === null]).toEqual([null, false, false]);
  expect(announced()).toEqual([]);
});

it("offers nothing to gather for a result whose job is not known, and no list for a bundle without files", async () => {
  // The service names the job of every run it answers, and puts a manifest into every bundle.
  const controls = { error: null, loading: false, onDownloadArtifact: () => undefined, onExport: () => undefined };
  const waiting = renderToStaticMarkup(<SynthesisEvidenceControls {...controls} bundle={null} jobId={null} />);
  expect(waiting).toMatch(/job pending<\/span><button aria-label="Export synthesis evidence bundle" disabled=""[^>]*cursor:not-allowed/);
  await synthesise();
  await act(async () => { exporter().click(); });
  await shows(() => get().synthesisEvidenceBundle !== null);
  const bundle = get().synthesisEvidenceBundle;
  if (bundle === null) throw new Error("The run has no bundle.");
  const empty = renderToStaticMarkup(<SynthesisEvidenceControls {...controls} bundle={{ ...bundle, artifacts: [], artifact_paths: [] }} jobId={bundle.job_id} />);
  expect([empty.includes(`bundle ${bundle.bundle_id}`), empty.includes("artefacts")]).toEqual([true, false]);
});
