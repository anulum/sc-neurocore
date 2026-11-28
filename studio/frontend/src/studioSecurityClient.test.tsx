// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio frontend API encoding, polling termination, and postMessage origin tests
// @vitest-environment happy-dom
// @vitest-environment-options {"settings":{"enableIframePageLoading":true}}

import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { fetchModelDetail, fetchPreset } from "./api/modelsApi";
import {
  branchRefusedEdit,
  deleteProject,
  listProjectRevisions,
  loadProject,
} from "./api/projectApi";
import { exportTrainingCheckpoint, fetchTrainingStatus } from "./api/trainingApi";
import { requestHostFederation } from "./hostBridge";
import { parseAllowedHostOrigin, resolveHostOrigin } from "./hostOrigin";
import { useLaboratoryJob } from "./useLaboratoryJob";

/** Minimal probe rendering useLaboratoryJob state into the DOM. */
function LaboratoryJobProbe({ storageKey }: { storageKey: string }) {
  const job = useLaboratoryJob<{ ok: boolean }>(storageKey);
  return (
    <div data-status={job.status} data-busy={String(job.busy)} data-error={job.error ?? ""} />
  );
}

let root: Root | null = null;
let container: HTMLDivElement | null = null;

beforeEach(() => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  sessionStorage.clear();
  document.documentElement.removeAttribute("data-host-origin");
});

afterEach(async () => {
  if (root !== null) {
    await act(async () => {
      root?.unmount();
    });
    root = null;
  }
  container?.remove();
  container = null;
  document.body.replaceChildren();
  document.documentElement.removeAttribute("data-host-origin");
  sessionStorage.clear();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

it("percent-encodes path segments in project, model, preset, and training API calls", async () => {
  const urls: string[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn((input: string | URL | Request) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
      urls.push(url);
      return Promise.resolve(
        new Response(JSON.stringify({ ok: true }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      );
    }),
  );

  await deleteProject("exp#1");
  await loadProject("a/b?c=1");
  await loadProject("a#b", 3);
  await branchRefusedEdit("x#y", {}, 1);
  await listProjectRevisions("p/q#r");
  await fetchModelDetail("lif#v2");
  await fetchPreset("preset/1?x=2");
  await fetchTrainingStatus("job#1");
  await exportTrainingCheckpoint("job/2?raw=1");

  expect(urls).toEqual([
    "/api/project/exp%231",
    "/api/project/load/a%2Fb%3Fc%3D1",
    "/api/project/load/a%23b?revision=3",
    "/api/project/x%23y/branch-refused-edit",
    "/api/project/p%2Fq%23r/revisions",
    "/api/models/lif%23v2",
    "/api/presets/preset%2F1%3Fx%3D2",
    "/api/training/status/job%231",
    "/api/training/checkpoint/job%2F2%3Fraw%3D1",
  ]);
});

it.each(["interrupted", "unknown"] as const)(
  "stops laboratory polling and clears busy on terminal status %s",
  async (terminalStatus) => {
    vi.useFakeTimers();
    const fetchMock = vi.fn(() =>
      Promise.resolve(
        new Response(
          JSON.stringify({
            job_id: "sj_aaaaaaaaaaaaaaaa",
            status: terminalStatus,
            result: null,
            error: "Supervisor lost track of worker.",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      ),
    );
    vi.stubGlobal("fetch", fetchMock);
    sessionStorage.setItem("lab-key", "sj_aaaaaaaaaaaaaaaa");
    container = document.createElement("div");
    document.body.append(container);
    root = createRoot(container);

    await act(async () => {
      root?.render(<LaboratoryJobProbe storageKey="lab-key" />);
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(2_000);
    });

    expect(fetchMock).toHaveBeenCalledTimes(1);
    const probe = container.firstElementChild;
    expect(probe?.getAttribute("data-status")).toBe(terminalStatus);
    expect(probe?.getAttribute("data-busy")).toBe("false");
  },
);

it("stops laboratory polling on HTTP 401 instead of spinning forever", async () => {
  vi.useFakeTimers();
  const fetchMock = vi.fn(() =>
    Promise.resolve(
      new Response(JSON.stringify({ detail: "Session expired" }), {
        status: 401,
        headers: { "Content-Type": "application/json" },
      }),
    ),
  );
  vi.stubGlobal("fetch", fetchMock);
  sessionStorage.setItem("lab-auth", "sj_bbbbbbbbbbbbbbbb");
  container = document.createElement("div");
  document.body.append(container);
  root = createRoot(container);

  await act(async () => {
    root?.render(<LaboratoryJobProbe storageKey="lab-auth" />);
  });
  await act(async () => {
    await vi.advanceTimersByTimeAsync(2_000);
  });

  expect(fetchMock).toHaveBeenCalledTimes(1);
  const probe = container.firstElementChild;
  expect(probe?.getAttribute("data-status")).toBe("unavailable");
  expect(probe?.getAttribute("data-busy")).toBe("false");
});

it("refuses wildcard postMessage targetOrigin and ignores cross-origin parent replies", async () => {
  const frame = document.createElement("iframe");
  document.body.append(frame);
  const parent = frame.contentWindow;
  if (parent === null) throw new Error("Parent frame missing");
  vi.stubGlobal("parent", parent);
  const postSpy = vi.spyOn(parent, "postMessage").mockImplementation(() => undefined);

  // Opaque/unconfigured origin must fail closed without sending postMessage('*', ...).
  vi.stubGlobal("location", { origin: "null" });
  const controller1 = new AbortController();
  await expect(requestHostFederation(controller1.signal)).rejects.toThrow("origin");
  expect(postSpy).not.toHaveBeenCalled();

  // Configured host origin sends exact targetOrigin and rejects mismatched event.origin.
  document.documentElement.dataset.hostOrigin = "https://hub.anulum.li";
  let capturedId = "";
  postSpy.mockImplementation((data: unknown, targetOrigin?: unknown) => {
    expect(targetOrigin).toBe("https://hub.anulum.li");
    if (typeof data === "object" && data !== null && "id" in data && typeof data.id === "string") {
      capturedId = data.id;
    }
  });
  const controller2 = new AbortController();
  const pending = requestHostFederation(controller2.signal);
  expect(capturedId).not.toBe("");

  const studio = {
    studio: "sc-neurocore",
    version: "4.2.0",
    era: "v2",
    evidenceTypes: ["studio.model-scan.v1"],
  };
  // Message from evil origin is ignored even with matching source and request id.
  window.dispatchEvent(
    new MessageEvent("message", {
      source: parent,
      origin: "https://evil.example",
      data: { type: "scpn:bridge:response", id: capturedId, ok: true, result: [studio] },
    }),
  );
  // Message from exact expected origin resolves cleanly.
  window.dispatchEvent(
    new MessageEvent("message", {
      source: parent,
      origin: "https://hub.anulum.li",
      data: { type: "scpn:bridge:response", id: capturedId, ok: true, result: [studio] },
    }),
  );
  expect(await pending).toEqual([studio]);
});

it("resolves only concrete HTTP(S) host origins and rejects wildcard or opaque candidates", () => {
  expect(parseAllowedHostOrigin(undefined)).toBeNull();
  expect(parseAllowedHostOrigin(null)).toBeNull();
  expect(parseAllowedHostOrigin("")).toBeNull();
  expect(parseAllowedHostOrigin("   ")).toBeNull();
  expect(parseAllowedHostOrigin("*")).toBeNull();
  expect(parseAllowedHostOrigin("null")).toBeNull();
  expect(parseAllowedHostOrigin("not-a-url")).toBeNull();
  expect(parseAllowedHostOrigin("javascript:alert(1)")).toBeNull();
  expect(parseAllowedHostOrigin("file:///tmp/index.html")).toBeNull();
  expect(parseAllowedHostOrigin("http://127.0.0.1:4173/opaque.html?a=1")).toBe("http://127.0.0.1:4173");
  expect(parseAllowedHostOrigin("https://studio.anulum.li/panel")).toBe("https://studio.anulum.li");

  // Explicit argument wins over DOM attribute, referrer, and location.
  expect(resolveHostOrigin("https://explicit.anulum.li/path")).toBe("https://explicit.anulum.li");
  // Same-origin HTTP(S) window.location.origin works when no parent hint is set.
  expect(resolveHostOrigin()).toBe("http://localhost:3000");

  // Opaque location with no parent hints fails closed with null.
  vi.stubGlobal("location", { origin: "null", ancestorOrigins: undefined });
  expect(resolveHostOrigin()).toBeNull();

  // Falls back to document.referrer when no explicit origin or dataset attribute is set.
  const referrerSpy = vi
    .spyOn(document, "referrer", "get")
    .mockReturnValue("http://127.0.0.1:4173/opaque.html");
  expect(resolveHostOrigin()).toBe("http://127.0.0.1:4173");
  referrerSpy.mockRestore();

  // Accepts ancestorOrigins when present on location.
  vi.stubGlobal("location", {
    origin: "null",
    ancestorOrigins: ["https://ancestor.anulum.li"],
  });
  expect(resolveHostOrigin()).toBe("https://ancestor.anulum.li");
});
