// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — standalone public entry and backend-unavailable workspace
// @vitest-environment happy-dom

import { act, StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { assert, expect, it, vi } from "vitest";
import RefusedProjectEdit from "./components/RefusedProjectEdit";
import SnnStudioPanel from "./SnnStudioPanel";
import "./StandaloneStudioPanel";
import { useStudioStore } from "./stores/studio";

it("top-level entry retains the real workspace and API failures do not turn it into a hosted view", async () => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("parent", window);
  const initial = useStudioStore.getState();
  const requests: string[] = [];
  let restored = false;
  vi.stubGlobal("fetch", vi.fn<typeof fetch>(async (input) => {
    requests.push(typeof input === "string" ? input : input instanceof URL ? input.href : input.url);
    if (restored && requests.at(-1) === "/api/models") return Response.json([]);
    if (restored && requests.at(-1) === "/api/presets") return Response.json([
      { id: "restored-preset", title: "Restored experiment", description: "Transport recovery", suggested_view: "trace" },
    ]);
    return new Response(JSON.stringify({ detail: "Backend unavailable for this transport-failure test." }),
      { status: 503, headers: { "Content-Type": "application/json" } });
  }));
  const post = vi.spyOn(window, "postMessage");
  const host = document.createElement("div"); document.body.append(host);
  const root = createRoot(host);
  try {
    expect(window.parent).toBe(window);
    await act(async () => {
      root.render(<StrictMode><SnnStudioPanel /></StrictMode>);
    });
    expect(host.querySelector('[aria-label="Save project"]')).not.toBeNull();
    expect(host.querySelector('[aria-label="Save session"]')).not.toBeNull();
    expect(requests.some((url) => url.startsWith("/api/"))).toBe(true);
    expect(host.textContent).not.toContain("Hosted view · no backend connected");
    expect(host.textContent).toContain("Model library could not be initialized");
    expect(host.textContent).toContain("Experiment library could not be initialized");
    const apiRetry = host.querySelector<HTMLButtonElement>('[data-testid="api-unreachable"] button');
    expect(apiRetry).not.toBeNull();
    await act(async () => { apiRetry?.click(); });
    expect(host.textContent).toContain("Model library could not be initialized");
    expect(host.textContent).toContain("Experiment library could not be initialized");
    restored = true;
    const modelRetry = host.querySelector<HTMLButtonElement>('[aria-label="Retry model library"]');
    const presetRetry = host.querySelector<HTMLButtonElement>('[aria-label="Retry experiment library"]');
    expect(modelRetry).not.toBeNull();
    expect(presetRetry).not.toBeNull();
    await act(async () => { modelRetry?.click(); presetRetry?.click(); });
    expect(host.textContent).not.toContain("Model library could not be initialized");
    expect(host.textContent).not.toContain("Experiment library could not be initialized");
    expect(host.querySelector('[aria-label="Load experiment Restored experiment"]')).not.toBeNull();
    expect(requests.filter((url) => url === "/api/models").length).toBeGreaterThan(2);
    expect(requests.filter((url) => url === "/api/presets").length).toBeGreaterThan(2);
    await act(async () => { useStudioStore.setState({ activeTab: "freq", freqResult: null }); });
    const exportGroup = host.querySelector('[aria-label="Import and export"]');
    expect(exportGroup?.querySelector('[title="Download the frequency response as JSON"]')).not.toBeNull();
    expect(exportGroup?.querySelector('[title="Download the frequency response as JSON or CSV"]')).toHaveProperty("disabled", true);
    expect(post.mock.calls.some((call) => {
      const data: unknown = call[0];
      return typeof data === "object" && data !== null
        && "type" in data && data.type === "scpn:bridge:request";
    })).toBe(false);
  } finally {
    await act(async () => { root.unmount(); });
    useStudioStore.setState(initial, true);
    document.body.replaceChildren();
    vi.restoreAllMocks(); vi.unstubAllGlobals();
  }
});

it("dismisses a refused project save while leaving an independent error visible", async () => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("parent", window);
  vi.stubGlobal("fetch", vi.fn<typeof fetch>(async input => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    const detail = url.endsWith("/api/project/save") ? "Workspace busy" : "Service unavailable";
    return Response.json({ detail }, { status: 503 });
  }));
  const host = document.createElement("div");
  document.body.append(host);
  const root = createRoot(host);
  const before = useStudioStore.getState();
  const independent = "An export failed.";
  try {
    await act(async () => { root.render(<SnnStudioPanel />); });
    await act(async () => {
      useStudioStore.setState({ error: independent });
      await useStudioStore.getState().saveProjectToServer("Shared experiment");
    });

    const notice = useStudioStore.getState().projectSaveNotice;
    assert.isNotNull(notice);
    expect(notice.message).toContain("Workspace busy");
    const alerts = Array.from(host.querySelectorAll('[role="alert"]'));
    const saveAlert = alerts.find(element => element.textContent.includes(notice.message));
    assert.isDefined(saveAlert);
    const otherAlert = alerts.find(element => element.textContent.includes(independent));
    assert.isDefined(otherAlert);
    expect(otherAlert).not.toBe(saveAlert);
    const dismiss = saveAlert.querySelector("button");
    assert.isNotNull(dismiss);
    expect(dismiss.textContent.trim()).toBe("Dismiss");
    await act(async () => { dismiss.click(); });

    expect(host.contains(saveAlert)).toBe(false);
    expect(host.contains(otherAlert)).toBe(true);
    expect(useStudioStore.getState().projectSaveNotice).toBeNull();
    expect(useStudioStore.getState().error).toBe(independent);
  } finally {
    await act(async () => { root.unmount(); });
    useStudioStore.setState(before, true);
    host.remove();
    vi.unstubAllGlobals();
  }
});

it("keeps the refused workspace through the standalone recovery form", async () => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("parent", window);
  const branches: unknown[] = [];
  let finishFirstAttempt!: (response: Response) => void;
  const firstAttempt = new Promise<Response>(resolve => { finishFirstAttempt = resolve; });
  vi.stubGlobal("fetch", vi.fn<typeof fetch>(async (input, init) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    if (url.endsWith("/api/project/save")) return Response.json({ detail: "Revision changed" }, { status: 409 });
    if (url.endsWith("/branch-refused-edit")) {
      if (typeof init?.body !== "string") throw new Error("Expected a JSON branch request");
      branches.push(JSON.parse(init.body) as unknown);
      return branches.length === 1 ? firstAttempt : Response.json({ branched: "Recovered copy" });
    }
    return Response.json({ detail: "Service unavailable" }, { status: 503 });
  }));
  const host = document.createElement("div");
  document.body.append(host);
  const root = createRoot(host);
  const before = useStudioStore.getState();
  try {
    await act(async () => { root.render(<SnnStudioPanel />); });
    await act(async () => {
      useStudioStore.setState({ projectRevision: { name: "Shared", revision: 1 }, duration: 220 });
      await useStudioStore.getState().saveProjectToServer("Shared");
      useStudioStore.setState({ duration: 530 });
    });
    const form = host.querySelector<HTMLFormElement>('form[aria-label="Keep refused edit"]');
    assert.isNotNull(form);
    const name = form.querySelector("input");
    assert.isNotNull(name);
    const keep = form.querySelector('button[type="submit"]');
    assert.instanceOf(keep, HTMLButtonElement);
    name.value = "Occupied copy";
    expect(keep.disabled).toBe(false);
    await act(async () => { keep.click(); });
    expect(keep.disabled).toBe(true);
    await act(async () => { keep.click(); });
    expect(branches).toHaveLength(1);
    await act(async () => { finishFirstAttempt(Response.json({ detail: "Name taken" }, { status: 409 })); });
    expect(keep.disabled).toBe(false);
    name.value = "Recovered copy";
    await act(async () => { keep.click(); });
    expect(branches).toMatchObject([
      { branch_name: "Occupied copy", base_revision: 1, state: { duration: 220 } },
      { branch_name: "Recovered copy", base_revision: 1, state: { duration: 220 } },
    ]);
    expect(host.contains(form)).toBe(false);
    const status = Array.from(host.querySelectorAll('[role="status"]')).find(
      node => node.textContent.includes('Kept as "Recovered copy".'),
    );
    assert.isDefined(status);
    const dismiss = status.querySelector("button");
    assert.isNotNull(dismiss);
    await act(async () => { dismiss.click(); });
    expect(host.contains(status)).toBe(false);
    expect(useStudioStore.getState().duration).toBe(530);
  } finally {
    await act(async () => { root.unmount(); });
    useStudioStore.setState(before, true);
    host.remove();
    vi.unstubAllGlobals();
  }
});

it.each(["blank", "absent"])("requests a server-assigned branch name when the optional entry is %s", async mode => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  const fetch = vi.fn<typeof globalThis.fetch>().mockResolvedValueOnce(Response.json({ branched: "server-copy" }))
    .mockResolvedValueOnce(Response.json({ projects: [] }));
  vi.stubGlobal("fetch", fetch);
  const host = document.createElement("div");
  document.body.append(host);
  const root = createRoot(host);
  const initial = useStudioStore.getState();
  try {
    useStudioStore.setState({ refusedEdit: { name: "shared", baseRevision: 3, state: { duration: 42 } } });
    await act(async () => { root.render(<RefusedProjectEdit />); });
    const name = host.querySelector("input");
    const keep = host.querySelector("button");
    assert.isNotNull(name);
    assert.isNotNull(keep);
    name.value = "   ";
    name.disabled = mode === "absent";
    await act(async () => { keep.click(); });
    const body = fetch.mock.calls[0]?.[1]?.body;
    if (typeof body !== "string") throw new Error("Expected a JSON branch request");
    expect(JSON.parse(body)).toEqual({
      base_revision: 3, state: { duration: 42 },
    });
    expect(host.querySelector('[role="status"]')?.textContent).toContain('Kept as "server-copy".');
  } finally {
    await act(async () => { root.unmount(); });
    useStudioStore.setState(initial, true);
    host.remove();
    vi.unstubAllGlobals();
  }
});
