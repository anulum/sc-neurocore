// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Workbench navigation with the live Studio service
// @vitest-environment happy-dom

import { resolveObjectURL } from "node:buffer";
import { createHash } from "node:crypto";

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it, vi } from "vitest";
import App from "../src/App";
import { startCandidateTestServer } from "../src/candidateTestServer";
import { firingPatternText } from "../src/firingPatternText";
import { useStudioStore } from "../src/stores/studio";

it("navigates the saved design, chooses hardware without launching tools and runs the threshold preset", async () => {
  const { loader } = await import("@monaco-editor/react");
  const monaco = await import("monaco-editor");
  const lanes = monaco.editor.EditorOptions.overviewRulerLanes;
  const originalLanes = lanes.defaultValue;
  const clipboard = Object.getOwnPropertyDescriptor(navigator, "clipboard");
  const server = await startCandidateTestServer(undefined, undefined, "yosys-only");
  const dom = window as unknown as Window;
  const previousURL = dom.location.href;
  const settings = dom.happyDOM.settings.fetch;
  const { interceptor, requestHeaders } = settings;
  const get = useStudioStore.getState;
  const initial = get();
  const host = document.createElement("div");
  document.body.append(host);
  const root = createRoot(host);
  const responses: string[] = [];
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  try {
    // Load the installed editor without the raster overview in happy-dom.
    lanes.defaultValue = 0;
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: undefined });
    loader.config({ monaco });
    dom.happyDOM.setURL(server.origin);
    settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
      headers: { "sec-fetch-site": "same-origin" } }];
    settings.interceptor = {
      afterAsyncResponse: ({ request, response }) => {
        responses.push(request.method + " " + new URL(request.url).pathname + " " + String(response.status));
        return Promise.resolve();
      },
    };
    localStorage.setItem("sc-studio-onboarding-dismissed", "true");
    act(() => { root.render(<App />); });
    const settle = async () => { await act(async () => { await dom.happyDOM.waitUntilComplete(); }); };
    const click = (label: string, scope: Element = host) => {
      const button = Array.from(scope.querySelectorAll("button")).find(item =>
        item.textContent.trim() === label || item.getAttribute("aria-label") === label);
      if (!button || button.disabled) throw new Error("Unavailable action " + label);
      act(() => { button.click(); });
    };
    await settle();
    const readiness = host.querySelector(".studio-readiness-actions");
    if (!readiness) throw new Error("No readiness controls");
    const before = responses.length;
    click("Refresh", readiness);
    await settle();
    expect(responses.slice(before)).toEqual(expect.arrayContaining([
      "GET /api/studio/capabilities 200", "GET /api/studio/operator/status 200",
    ]));
    click("Browse models");
    expect(document.activeElement?.id).toBe("model-search");
    const search = document.activeElement;
    act(() => { search?.dispatchEvent(new KeyboardEvent("keydown", { key: "3", bubbles: true })); });
    expect(get().activeTab).toBe("trace");

    const opening = responses.length;
    click("Hardware catalogue");
    await settle();
    const dialog = host.querySelector("dialog[open]");
    if (!(dialog instanceof HTMLDialogElement)) throw new Error("Missing hardware modal");
    click("Use ECP5 target", dialog);
    expect(get().synthTarget).toBe("ecp5");
    const heading = host.querySelector("#studio-title");
    if (!heading) throw new Error("Missing workbench heading");
    act(() => { heading.dispatchEvent(new KeyboardEvent("keydown", { key: "3", bubbles: true })); });
    expect(get().activeTab).toBe("trace");
    await act(async () => { dialog.close(); });
    expect(host.querySelector("dialog[open]")).toBeNull();
    expect(responses.slice(opening).filter(row => row.startsWith("POST "))).toEqual([]);
    act(() => { heading.dispatchEvent(new KeyboardEvent("keydown", { key: "3", bubbles: true })); });
    expect(get().activeTab).toBe("fi-curve");

    await act(async () => { await get().saveProjectToServer("operator-design"); });
    expect(get().projectSaveResult?.name).toBe("operator-design");
    click("Open projects");
    expect(document.activeElement?.id).toBe("projects-heading");
    click("Open compiler");
    expect(get().activeTab).toBe("verilog");
    const synth = host.querySelector<HTMLButtonElement>("#studio-view-tab-synth");
    if (!synth || synth.disabled) throw new Error("Missing synthesis view");
    act(() => { synth.click(); });
    await settle();
    expect(get().activeTab).toBe("synth");
    expect(responses).toContain("GET /api/synth/tools-status 200");
    expect(get().toolsAvailable?.yosys?.available).toBe(true);
    expect(get().toolsAvailable?.nextpnr_ecp5).toEqual({ available: false, version: null });
    const tools = host.querySelectorAll("#studio-view-panel span");
    const unavailable = Array.from(tools).find(item => item.textContent.trim() === "nextpnr_ecp5 unavailable");
    const installed = Array.from(tools).find(item => item.textContent.startsWith("yosys available ("));
    expect(installed?.textContent).toContain(get().toolsAvailable?.yosys?.version);
    expect(unavailable?.firstElementChild).toBeInstanceOf(HTMLElement);
    expect(unavailable?.firstElementChild?.getAttribute("style"))
      .not.toBe(installed?.firstElementChild?.getAttribute("style"));
    expect(get().latestSynthesisJobId).toBeNull();
    click("Open admin", readiness);
    expect(get().activeTab).toBe("admin");
    await settle();
    click("Load experiment Threshold Behavior");
    await settle();
    expect(get().sourceMode).toBe("ode");
    click("Edit equations");
    expect(document.activeElement?.id).toBe("equations-heading");
    const trace = get().result;
    const first = trace?.spikes[0];
    if (!trace || first === undefined) throw new Error("Missing threshold crossing");
    // The preset ramps through rheobase halfway through the 200 ms recording.
    expect(trace.time[first]).toBeGreaterThan(100);
    expect(trace.time[first]).toBeLessThan(150);

    // The header names the pattern of the run, or the number of its spikes when there are too few for one.
    const header = () => {
      const shown = host.querySelector(".header-stats"), run = get().result;
      return { run, pattern: shown?.getAttribute("data-pattern"), text: shown?.textContent };
    };
    /** Change a setting, and wait for the run that the page starts by itself a moment later. */
    const rerun = async (edit: () => void) => {
      const former = get().result;
      act(edit);
      await act(async () => { await expect.poll(() => !get().isSimulating && get().result !== former, { timeout: 30_000 }).toBe(true); });
    };
    // Under a constant drive a shorter run holds the first spikes of the longer one; the ramp would climb faster in it.
    await rerun(() => { get().setProtocol("constant"); });
    const steady = header();
    const { time = [], spikes = [], pattern: found } = steady.run ?? {};
    expect(spikes.length).toBeGreaterThan(2);
    expect(steady.pattern).toBe(found?.pattern);
    expect(steady.text).toBe(`${firingPatternText(found?.pattern ?? "")} · ${String(steady.run?.stats.rate_hz)} Hz`);
    const between = ((time[spikes[1] ?? 0] ?? 0) + (time[spikes[2] ?? 0] ?? 0)) / 2;
    await rerun(() => { get().setDuration(Math.round(between)); });
    const short = header();
    expect(short.run?.spike_count).toBe(2);
    expect(short).toMatchObject({ pattern: "single_spike", text: `2 spikes · ${String(short.run?.stats.rate_hz)} Hz` });
  } finally {
    await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
    lanes.defaultValue = originalLanes;
    if (clipboard) Object.defineProperty(navigator, "clipboard", clipboard);
    else Reflect.deleteProperty(navigator, "clipboard");
    dom.happyDOM.setURL(previousURL);
    settings.interceptor = interceptor;
    settings.requestHeaders = requestHeaders;
    localStorage.removeItem("sc-studio-onboarding-dismissed");
    host.remove();
    useStudioStore.setState(initial, true);
    vi.unstubAllGlobals();
    await server.stop();
  }
}, 110_000);

it("stays on screen while an equation cannot be identified and runs again once it is corrected", async () => {
  const { loader } = await import("@monaco-editor/react");
  const monaco = await import("monaco-editor");
  const lanes = monaco.editor.EditorOptions.overviewRulerLanes;
  const originalLanes = lanes.defaultValue;
  const clipboard = Object.getOwnPropertyDescriptor(navigator, "clipboard");
  const server = await startCandidateTestServer();
  const dom = window as unknown as Window;
  const get = useStudioStore.getState;
  const initial = get();
  const settings = dom.happyDOM.settings.fetch;
  const originalHeaders = settings.requestHeaders;
  const host = document.createElement("div");
  document.body.append(host);
  const root = createRoot(host);
  // React's documented test-environment flag, so act() flushes the page's updates.
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  try {
    // Load the installed editor without the raster overview in happy-dom.
    lanes.defaultValue = 0;
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: undefined });
    loader.config({ monaco });
    dom.happyDOM.setURL(server.origin);
    settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
      headers: { "sec-fetch-site": "same-origin" } }];
    localStorage.setItem("sc-studio-onboarding-dismissed", "true");
    act(() => { root.render(<App />); });
    const settle = async () => { await act(async () => { await dom.happyDOM.waitUntilComplete(); }); };
    await settle();
    act(() => { get().setSourceMode("ode"); });
    await settle();
    await act(async () => { await get().runSimulation(); await get().runCodegen(); });
    await settle();
    expect(get().codeExperimentKey).not.toBeNull();
    expect(host.querySelector("#studio-title")).not.toBeNull();
    const written = [...get().equations];

    // A reader can paste half of a surrogate pair into an equation. It has no UTF-8 form, so the experiment has no key.
    act(() => { get().setEquations([...written, `dw/dt = 0 ${String.fromCharCode(0xd800)}`]); });
    await settle();
    expect(host.querySelector("#studio-title")).not.toBeNull();
    // The edit schedules a simulation, whose refusal is what the reader is told.
    await expect.poll(async () => { await settle(); return host.textContent; }, { timeout: 20_000, interval: 100 })
      .toContain("A sealable string must not contain an unpaired surrogate.");
    expect(host.querySelector("#studio-title")).not.toBeNull();

    act(() => { get().setEquations(written); });
    await settle();
    await act(async () => { await get().runSimulation(); });
    expect(get().error).toBeNull();
    expect(host.textContent).not.toContain("unpaired surrogate");
  } finally {
    await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
    lanes.defaultValue = originalLanes;
    if (clipboard) Object.defineProperty(navigator, "clipboard", clipboard);
    else Reflect.deleteProperty(navigator, "clipboard");
    settings.requestHeaders = originalHeaders;
    localStorage.removeItem("sc-studio-onboarding-dismissed");
    host.remove();
    useStudioStore.setState(initial, true);
    vi.unstubAllGlobals();
    await server.stop();
  }
}, 110_000);

it("dismisses the notice of a link, opens the synthesis of a compiled design and hands out the evidence of its project", async () => {
  const { loader } = await import("@monaco-editor/react");
  const monaco = await import("monaco-editor");
  const lanes = monaco.editor.EditorOptions.overviewRulerLanes;
  const originalLanes = lanes.defaultValue;
  const clipboard = Object.getOwnPropertyDescriptor(navigator, "clipboard");
  const server = await startCandidateTestServer();
  const dom = window as unknown as Window;
  const previousURL = dom.location.href;
  const get = useStudioStore.getState;
  const initial = get();
  const { fetch: settings, navigation } = dom.happyDOM.settings;
  const originalHeaders = settings.requestHeaders, follows = { ...navigation };
  const host = document.createElement("div");
  document.body.append(host);
  const root = createRoot(host);
  /** The files the page saved, each read while its address was live. */
  const saved: { name: string; bytes: Promise<ArrayBuffer> }[] = [];
  const watch = (event: Event) => {
    const anchor = event.target;
    if (!(anchor instanceof HTMLAnchorElement) || anchor.download === "") return;
    const payload = resolveObjectURL(anchor.href);
    if (payload === undefined) throw new Error("The saved file has no content.");
    saved.push({ name: anchor.download, bytes: payload.arrayBuffer() });
  };
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  try {
    // Load the installed editor without the raster overview in happy-dom.
    lanes.defaultValue = 0;
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: undefined });
    loader.config({ monaco });
    // A download link saves a file and leaves the page where it is; this DOM would otherwise follow it.
    navigation.disableMainFrameNavigation = true;
    navigation.disableFallbackToSetURL = true;
    document.addEventListener("click", watch, true);
    dom.happyDOM.setURL(`${server.origin}/#model=NoSuchNeuron`);
    settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
      headers: { "sec-fetch-site": "same-origin" } }];
    localStorage.setItem("sc-studio-onboarding-dismissed", "true");
    act(() => { root.render(<App />); });
    const settle = async () => { await act(async () => { await dom.happyDOM.waitUntilComplete(); }); };
    const part = (selector: string): Element => {
      const found = host.querySelector(selector);
      if (found === null) throw new Error(`The page has no ${selector}.`);
      return found;
    };
    const click = (label: string, scope: Element = host) => {
      const button = Array.from(scope.querySelectorAll("button")).find(item =>
        item.textContent.trim() === label || item.getAttribute("aria-label") === label);
      if (!button || button.disabled) throw new Error("Unavailable action " + label);
      act(() => { button.click(); });
    };
    await settle();
    expect(part('[data-testid="link-notice"]').textContent).toContain('This link opens "NoSuchNeuron", which this catalogue does not hold.');
    click("Dismiss", part('[data-testid="link-notice"]'));
    expect(host.querySelector('[data-testid="link-notice"]')).toBeNull();

    act(() => { get().setSourceMode("ode"); });
    await settle();
    expect(part('[data-card="compile"] button').textContent).not.toBe("Open synthesis");
    await act(async () => { await get().runCompile(); });
    expect(get().compileTraceability).not.toBeNull();
    click("Open synthesis", part('[data-card="compile"]'));
    expect(get().activeTab).toBe("synth");
    await settle();

    const name = "handed-out-design";
    click("Save project");
    const field = part("dialog[open] input");
    act(() => {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set?.call(field, name);
      field.dispatchEvent(new Event("input", { bubbles: true }));
    });
    click("Save", part("dialog[open]"));
    await settle();
    expect(get().projectSaveResult).toMatchObject({ name, revision: 1 });
    click(`Export ${name} project evidence bundle`);
    await settle();
    expect(get().projectEvidenceBundleError).toBeNull();
    const bundle = get().projectEvidenceBundle;
    expect(bundle).not.toBeNull();
    expect(host.textContent).toContain(bundle?.bundle_id);
    /** Save one artefact of the bundle by its button; its bytes must be the ones the bundle lists. */
    const download = async (path: string): Promise<unknown> => {
      saved.length = 0;
      click(`Download project evidence artefact ${path}`);
      // The page checks the bytes before it saves them, which the DOM does not count as work of its own.
      await act(async () => { await expect.poll(() => saved.length, { timeout: 30_000 }).toBe(1); });
      const bytes = new Uint8Array(await (saved[0]?.bytes ?? Promise.resolve(new ArrayBuffer(0))));
      expect(createHash("sha256").update(bytes).digest("hex"))
        .toBe(bundle?.artifacts.find(artifact => artifact.relative_path === path)?.sha256);
      return JSON.parse(new TextDecoder().decode(bytes)) as unknown;
    };
    expect(await download("evidence/project.json")).toMatchObject({ name, revision: 1, state: { equations: get().equations } });
    expect(await download("evidence/command-replay.json")).toMatchObject({
      method: "POST", note: `project ${name}`, request_sha256: get().projectSaveResult?.project_sha256, route: "/api/project/save",
    });
  } finally {
    await act(async () => { root.unmount(); await dom.happyDOM.waitUntilComplete(); });
    document.removeEventListener("click", watch, true);
    Object.assign(navigation, follows);
    lanes.defaultValue = originalLanes;
    if (clipboard) Object.defineProperty(navigator, "clipboard", clipboard);
    else Reflect.deleteProperty(navigator, "clipboard");
    dom.happyDOM.setURL(previousURL);
    settings.requestHeaders = originalHeaders;
    localStorage.removeItem("sc-studio-onboarding-dismissed");
    host.remove();
    useStudioStore.setState(initial, true);
    vi.unstubAllGlobals();
    await server.stop();
  }
}, 110_000);
