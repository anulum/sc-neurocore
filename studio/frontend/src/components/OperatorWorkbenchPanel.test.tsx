// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — what the cards of the operator workbench tell, and that each does what its button says

// @vitest-environment happy-dom
// Name the DOM engine: its default WebKit token makes the code editor wait for the clipboard at every click.
// @vitest-environment-options {"settings":{"navigator":{"userAgent":"HappyDOM"}}}

import { resolveObjectURL } from "node:buffer";
import { createHash } from "node:crypto";

import { loader } from "@monaco-editor/react";
import type { Window } from "happy-dom";
import type * as Monaco from "monaco-editor";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { loadProject } from "../api/client";
import App from "../App";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { sealSha256 } from "../evidenceSeal";
import { hostTime } from "../hostTime";
import { drawPageCanvases } from "../plots/plotTestSupport";
import { useStudioStore } from "../stores/studio";
import { parseStudioJson } from "../studioJson";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = {
  url: window.location.href, headers: settings.requestHeaders, interceptor: settings.interceptor,
  canvas: dom.happyDOM.settings.canvasAdapter,
  actFlag: Object.getOwnPropertyDescriptor(globalThis, "IS_REACT_ACT_ENVIRONMENT"),
};
/** The mark of a request from the page's own origin, without which the service refuses to run anything. */
const OWN = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;
let monaco: typeof Monaco;
let host: HTMLElement;
let root: Root;
/** Holds the service's next answer from a path until it is let go; nothing in it is read or changed. */
let held: { path: string; until: Promise<void> } | null = null;
let letGo: () => void = () => undefined;

beforeAll(async () => {
  monaco = await import("monaco-editor");
  // The page loads the installed editor from its own address; here it comes from the same package.
  loader.config({ monaco });
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  server = await startCandidateTestServer();
  settings.interceptor = {
    afterAsyncResponse: async ({ request }) => {
      if (held?.path !== new URL(request.url).pathname) return;
      const { until } = held;
      held = null;
      await until;
    },
  };
});

beforeEach(() => {
  localStorage.clear();
  localStorage.setItem("sc-studio-onboarding-dismissed", "true");
  dom.happyDOM.setURL(server?.origin ?? "");
  settings.requestHeaders = OWN;
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  held = null;
  await act(async () => {
    letGo();
    root.unmount();
    await dom.happyDOM.waitUntilComplete();
  });
  dom.happyDOM.settings.canvasAdapter = original.canvas;
  host.remove();
  useStudioStore.setState(initial, true);
});

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  dom.happyDOM.setURL(original.url);
  if (original.actFlag) Object.defineProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT", original.actFlag);
  else Reflect.deleteProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT");
  await server?.stop();
});

/** Wait until the page has everything it asked the service for. */
const settle = () => act(async () => { await dom.happyDOM.waitUntilComplete(); });

/** Open the page and wait for its first run. */
async function open(): Promise<void> {
  act(() => { root.render(<App />); });
  await settle();
  await shows(() => !get().isSimulating && (get().result !== null || get().error !== null));
}

/**
 * Wait until the page has come to a state; what arrives is drawn between two looks.
 *
 * @param state - Whether it has.
 */
async function shows(state: () => boolean): Promise<void> {
  const deadline = Date.now() + hostTime(60_000);
  // A reply can update the cards on any turn. Flush the effects of each turn before reading them.
  while (!state() && Date.now() < deadline) {
    await act(async () => { await new Promise((resolve) => { setTimeout(resolve, 20); }); });
  }
  expect(state()).toBe(true);
}

/**
 * Find one card.
 *
 * @param key - Which one.
 * @returns The card.
 */
function card(key: string): HTMLElement {
  const found = host.querySelector(`.operator-workbench [data-card="${key}"]`);
  if (!(found instanceof HTMLElement)) throw new Error(`There is no card "${key}".`);
  return found;
}

/**
 * The one button of a card.
 *
 * @param key - Which card.
 * @returns Its button.
 */
function action(key: string): HTMLButtonElement {
  const [button, ...more] = card(key).querySelectorAll("button");
  if (button === undefined || more.length > 0) throw new Error(`The card "${key}" has no single button.`);
  return button;
}

/**
 * Read a card as the reader sees it.
 *
 * @param key - Which one.
 * @returns Its title, status, value and action.
 */
const told = (key: string) => [
  ...Array.from(card(key).querySelectorAll(".operator-workbench-card-top > span"), (part) => part.textContent),
  card(key).querySelector(".operator-workbench-value")?.textContent,
  action(key).textContent,
];

/**
 * Press the button of a card.
 *
 * @param key - Which card.
 */
async function press(key: string): Promise<void> {
  await act(async () => { action(key).click(); });
}

/**
 * Collect the bytes offered by the project panel while the download link is still live.
 *
 * @param button - The button for the project in the exported evidence.
 * @returns The contents of project.json.
 */
async function downloadProject(button: HTMLButtonElement): Promise<Buffer> {
  const files: { name: string; bytes: Promise<ArrayBuffer> }[] = [];
  const capture = (event: Event) => {
    const link = event.target;
    if (!(link instanceof HTMLAnchorElement) || !link.download) return;
    const file = resolveObjectURL(link.href);
    if (!file) throw new Error("The project link has no file.");
    files.push({ name: link.download, bytes: file.arrayBuffer() });
  };
  // Only this DOM would navigate away when the download starts.
  const { navigation } = dom.happyDOM.settings;
  const { disableMainFrameNavigation, disableFallbackToSetURL } = navigation;
  document.addEventListener("click", capture, true);
  try {
    navigation.disableMainFrameNavigation = true;
    navigation.disableFallbackToSetURL = true;
    await act(async () => { button.click(); });
    await shows(() => files.length > 0 || get().projectEvidenceBundleError !== null);
    expect(get().projectEvidenceBundleError).toBeNull();
    expect(files.map((file) => file.name)).toEqual(["project.json"]);
    const [project] = files;
    if (!project) throw new Error("Missing project download.");
    return Buffer.from(await project.bytes);
  } finally {
    document.removeEventListener("click", capture, true);
    navigation.disableMainFrameNavigation = disableMainFrameNavigation;
    navigation.disableFallbackToSetURL = disableFallbackToSetURL;
  }
}

describe("a card of the operator workbench", () => {
  it("tells what the page holds, and offers no export before there is something to export", async () => {
    await open();
    expect(Array.from(host.querySelectorAll(".operator-workbench [data-card]"), (item) => item.getAttribute("data-card")))
      .toEqual(["workspace", "model", "simulation", "evidence", "compile", "export"]);
    expect(told("workspace")).toEqual(["Workspace", "check", "Unsaved", "Save project"]);
    expect(told("model")).toEqual(["Design source", "ready", get().selectedModelName, "Browse models"]);
    expect(told("simulation")).toEqual(["Simulation", "ready", "completed", "Inspect trace"]);
    expect(card("simulation").querySelector(".operator-workbench-detail")?.textContent)
      .toBe(`${String(get().result?.spike_count)} spikes, ${String(get().result?.stats.rate_hz)} Hz`);
    expect(told("evidence").slice(2)).toEqual([get().operatorStatus?.deployment_profile, "Open admin"]);
    expect(told("compile").at(-1)).toBe("Open compiler");
    expect([...told("export"), action("export").disabled]).toEqual(["Export", "blocked", "Not available", "Save project first", true]);
    const progress = host.querySelector('[aria-label="Operator workbench progress"]');
    expect(progress?.textContent).toMatch(/^[1-9]\/[0-9]+ lifecycle steps complete/);
  });

  it("saves the project, shows the projects, and exports and opens the project's evidence", async () => {
    await open();
    await press("workspace");
    const prompt = host.querySelector<HTMLDialogElement>("dialog.text-prompt[open]");
    const name = prompt?.querySelector("input");
    if (!prompt || !name) throw new Error("The page did not ask for a name.");
    expect(prompt.querySelector("h2")?.textContent).toBe("Save project");
    await act(async () => {
      Reflect.set(HTMLInputElement.prototype, "value", "from the card", name);
      name.dispatchEvent(new Event("input", { bubbles: true }));
    });
    await act(async () => { prompt.querySelector<HTMLButtonElement>('button[type="submit"]')?.click(); });
    await shows(() => get().projectSaveResult !== null);
    const saved = get().projectSaveResult;
    if (!saved) throw new Error("Missing project receipt.");
    expect([saved.name, saved.revision]).toEqual(["from the card", 1]);
    expect(told("workspace")).toEqual(["Workspace", "ready", "from the card", "Open projects"]);
    await press("workspace");
    expect(document.activeElement?.id).toBe("projects-heading");

    expect([...told("export"), action("export").disabled]).toEqual(["Export", "ready", "project scope", "Export project bundle", false]);
    await press("export");
    await shows(() => !get().projectEvidenceBundleLoading);
    expect(get().projectEvidenceBundleError).toBeNull();
    expect(told("export")).toEqual(["Export", "ready", "Bundle ready", "Open project bundle"]);
    const [view, bundle] = [get().activeTab, get().projectEvidenceBundle?.bundle_id];
    await press("export");
    // The files of the bundle stand with the project; no view of the experiment shows them.
    const shown = document.activeElement;
    expect([shown?.getAttribute("aria-label"), shown?.textContent.includes(String(bundle)), get().activeTab]).toEqual(["Project evidence", true, view]);
    expect(Array.from(shown?.querySelectorAll("button") ?? [], (button) => button.getAttribute("aria-label")))
      .toContain("Download project evidence artefact evidence/project.json");
    const download = shown?.querySelector<HTMLButtonElement>('button[aria-label="Download project evidence artefact evidence/project.json"]');
    const entry = get().projectEvidenceBundle?.artifacts.find((item) => item.relative_path === "evidence/project.json");
    if (!download || !entry) throw new Error("Missing project in the exported bundle.");
    const bytes = await downloadProject(download);
    expect(bytes.length).toBe(entry.size_bytes);
    expect(createHash("sha256").update(bytes).digest("hex")).toBe(entry.sha256);
    const restored = await loadProject(saved.name, saved.revision);
    expect(restored).toMatchObject({ name: saved.name, revision: saved.revision, project_id: saved.project_id });
    const exported = parseStudioJson(bytes.toString("utf8"));
    if (!exported || typeof exported !== "object" || !("evidence_receipt" in exported)) {
      throw new Error("The exported project has no receipt.");
    }
    // The service adds the receipt on export. Its seal covers the entire saved revision.
    const { evidence_receipt: receipt, ...project } = exported;
    expect(project).toStrictEqual(restored);
    const seal = await sealSha256(restored);
    expect(receipt).toMatchObject({
      schema_version: "studio.evidence-receipt.v1", receipt_id: `project_workspace.${seal.slice(0, 32)}`,
      binding: "exported", lane: "project_workspace", status: "completed",
      scope: { project_name: saved.name, project_version: restored.version },
      seal_algorithm: "sha256", seal_sha256: seal,
    });
    expect(get().projectEvidenceBundle?.bundle_id).toBe(bundle);
    // The button beside the project makes a bundle of its own.
    const again = shown?.querySelector<HTMLButtonElement>('button[aria-label="Export from the card project evidence bundle"]');
    await act(async () => { again?.click(); });
    await shows(() => !get().projectEvidenceBundleLoading && get().projectEvidenceBundle?.bundle_id !== bundle);
    expect(get().projectEvidenceBundleError).toBeNull();
    expect(shown?.textContent).toContain(String(get().projectEvidenceBundle?.bundle_id));
  });

  it("shows where a model is chosen", async () => {
    await open();
    await press("model");
    expect(document.activeElement?.id).toBe("model-search");
  });

  it("runs the simulation if there is none, shows how it goes, and then its trace", async () => {
    // Without the page's mark the service refuses the first run.
    settings.requestHeaders = [];
    await open();
    expect([get().result, get().error === null]).toEqual([null, false]);
    expect(told("simulation")).toEqual(["Simulation", "blocked", "Not run", "Run simulation"]);

    settings.requestHeaders = OWN;
    held = { path: "/api/models/simulate", until: new Promise((resolve) => { letGo = resolve; }) };
    await press("simulation");
    await shows(() => held === null);
    expect(told("simulation")).toEqual(["Simulation", "active", "Running", "Inspect progress"]);
    await press("simulation");
    expect(document.activeElement?.id).toBe("studio-run-status");
    letGo();
    await shows(() => !get().isSimulating);
    expect([get().error, told("simulation")]).toEqual([null, ["Simulation", "ready", "completed", "Inspect trace"]]);

    const run = get().result;
    await act(async () => { get().setActiveTab("phase"); });
    await press("simulation");
    expect([get().activeTab, get().result === run]).toEqual(["trace", true]);
  });

  it("shows the state of the service", async () => {
    await open();
    await press("evidence");
    expect(get().activeTab).toBe("admin");
  });

  it("shows the compiler, and exports the design and shows the synthesis once the model is compiled", async () => {
    await open();
    // The model that the page starts with has no way into hardware; this one has.
    await act(async () => { await get().selectModel("LapicqueNeuron"); });
    await press("compile");
    expect(get().activeTab).toBe("verilog");
    // Let the installed editor draw its overview ruler on Skia.
    drawPageCanvases(dom);
    const buttons = host.querySelectorAll<HTMLButtonElement>('[aria-label="Code and hardware"] button');
    const compile = Array.from(buttons).find((button) => button.textContent === "Generate RTL");
    if (!compile) throw new Error("No Generate RTL action on the toolbar.");
    expect(compile.disabled).toBe(false);
    expect(get().verilogSrc).toBe("");
    await act(async () => { compile.click(); });
    await shows(() => get().verilogSrc !== "" || get().error !== null);
    expect(get().error).toBeNull();
    const rtl = get().verilogSrc;
    expect(rtl).toMatch(/\bmodule\b/);
    expect(createHash("sha256").update(rtl).digest("hex")).toBe(get().compileTraceability?.output.rtl_sha256);
    await shows(() => monaco.editor.getEditors().length === 1);
    const [viewer] = monaco.editor.getEditors();
    expect(viewer?.getModel()?.getLanguageId()).toBe("systemverilog");
    expect(viewer?.getValue()).toBe(get().verilogSrc);
    expect([told("compile")[2], told("compile")[3], told("export").at(-1)]).toEqual(["Compiled", "Open synthesis", "Export compile bundle"]);
    await press("export");
    await shows(() => !get().compileEvidenceBundleLoading);
    expect([get().compileEvidenceBundleError, told("export").at(-1)]).toEqual([null, "Open compile bundle"]);
    await press("compile");
    expect(get().activeTab).toBe("synth");
    await shows(() => monaco.editor.getEditors().length === 0);
  });
});
