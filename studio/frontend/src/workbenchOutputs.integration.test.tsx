// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — What the whole page shows of a run and of the projects, and what it saves
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { loader } from "@monaco-editor/react";
import { readdir, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it } from "vitest";

import App from "./App";
import { startCandidateTestServer, type CandidateTestServer } from "./candidateTestServer";
import { hostTime } from "./hostTime";
import { drawPageCanvases } from "./plots/plotTestSupport";
import { useStudioStore } from "./stores/studio";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, url: dom.location.href, canvas: dom.happyDOM.settings.canvasAdapter };
const get = useStudioStore.getState;
const initial = get();
let server: CandidateTestServer | undefined;
let host: HTMLElement;
let root: Root;

/**
 * Wait until something holds on the page. React draws what has changed at the end of each step, before the next look.
 *
 * @param holds - What is waited for.
 */
const until = (holds: () => boolean) => expect.poll(async () => {
  await act(async () => { await new Promise((resolve) => { setTimeout(resolve, 25); }); });
  return holds();
}, { timeout: hostTime(200_000), interval: 1 }).toBe(true);
/** Nothing runs or is about to. */
const idle = () => !get().isSimulating && !get().simulationQueued;

/**
 * Find a button that can be pressed.
 *
 * @param name - What it is called, by its label or by its text.
 * @returns The button, or nothing.
 */
const open = (name: string) => [...host.querySelectorAll<HTMLButtonElement>("button:not(:disabled)")]
  .find((button) => (button.getAttribute("aria-label") ?? button.textContent) === name);

/**
 * Press a button once it can be pressed.
 *
 * @param name - What it is called, by its label or by its text.
 */
async function press(name: string): Promise<void> {
  await until(() => open(name) !== undefined);
  act(() => { open(name)?.click(); });
}

beforeAll(async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  loader.config({ monaco: await import("monaco-editor") });
  drawPageCanvases(dom);
  server = await startCandidateTestServer();
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:\d+\/api\//u, headers: { "sec-fetch-site": "same-origin" } }];
});

beforeEach(async () => {
  localStorage.clear();
  localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  dom.happyDOM.setURL(server?.origin ?? "");
  host = document.body.appendChild(document.createElement("div"));
  root = createRoot(host);
  act(() => { root.render(<App />); });
  await until(() => get().capabilities.length > 0 && get().modelDetail !== null && idle());
});

afterEach(async () => {
  await until(idle);
  await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
  host.remove();
  localStorage.clear();
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  settings.requestHeaders = original.headers;
  dom.happyDOM.settings.canvasAdapter = original.canvas;
  dom.happyDOM.setURL(original.url);
  await server?.stop();
});

it("marks the word for a bursting run in the colour of a caution", async () => {
  await act(async () => { await get().loadPreset("bursting"); });
  await until(() => idle() && get().result?.model_name === "HindmarshRoseNeuron");
  const pattern = get().result?.pattern;
  expect(pattern?.pattern).toBe("bursting");
  const said = [...host.querySelectorAll<HTMLElement>(".panel-section div")].find(({ textContent }) => textContent === pattern?.description);
  expect(said?.style.color).toBe("var(--warning)");
});

it("offers the picture of a characterisation once there is one", async () => {
  await press("Characterize");
  expect(get().activeTab).toBe("characterize");
  expect(open("SVG")).toBeUndefined();
  await until(() => idle() && get().charResult !== null);
  expect(open("SVG")).toBeDefined();
});

it("lists a project whose last revision cannot be read without the number of one", async () => {
  await act(async () => { await get().saveProjectToServer("damaged"); });
  await press("Refresh projects");
  await until(() => open("Open project damaged r1") !== undefined);
  const projects = join(server?.root ?? "", "projects"), found = await readdir(projects, { recursive: true });
  const revision = found.find((path) => path.endsWith(join("revisions", "1.json")));
  if (revision === undefined) throw new Error(`The service keeps no first revision: ${found.join(", ")}`);
  await writeFile(join(projects, revision), "{");
  await press("Refresh projects");
  await until(() => open("Open project damaged") !== undefined);
  expect(open("Open project damaged")?.textContent).toBe("damaged");
});

it("says that the browser could not save the evidence cart, keeps its entries, and saves them the next time", async () => {
  // The page has run the model as it opened, so the guided flow goes on with an analysis of it.
  await press("Run next guided step");
  await until(() => idle() && open("Export cart") !== undefined);
  const strip = () => host.querySelector('[data-testid="evidence-cart-strip"]')?.textContent ?? "";
  expect(strip()).toContain("1 artefact (analysis:1)");
  // A document without a body has no place for the link that saves a file.
  const { body } = document;
  body.remove();
  try {
    await press("Export cart");
    await until(() => strip().includes("append"));
  } finally { document.documentElement.append(body); }
  expect(strip()).toContain("1 artefact (analysis:1)");
  await press("Export cart");
  await until(() => strip().includes("Last export verified by its round trip"));
  expect(strip()).not.toMatch(/append/);
});

it("exports the evidence of a comparison of all targets, and not that of the synthesis before it", async () => {
  // While there is nothing to export the card is closed, so no export of the page begins without its object.
  expect(host.querySelector<HTMLButtonElement>('[data-card="export"] button')).toMatchObject({ disabled: true, textContent: "Save project first" });
  await act(async () => {
    useStudioStore.setState({ sourceMode: "ode", equations: ["dv/dt = -v"], synthTarget: "ice40" });
    await get().runCompile();
    await get().runSynthesis();
    await get().runMultiTargetSynthesis();
  });
  expect(get().error).toBeNull();
  const single = get().latestSynthesisJobId, all = get().latestMultiTargetSynthesisJobId;
  expect(all).not.toBeNull();
  expect(all).not.toBe(single);
  await press("Export synthesis bundle");
  await until(() => get().synthesisEvidenceBundle !== null || get().synthesisEvidenceBundleError !== null);
  expect(get().synthesisEvidenceBundleError).toBeNull();
  expect(get().synthesisEvidenceBundle?.artifacts.map(({ relative_path }) => relative_path.split("/").at(-1))).toContain("multi-target-result.json");
});
