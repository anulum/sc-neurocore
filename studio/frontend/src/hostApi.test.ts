// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — hosted client message and content contracts

// @vitest-environment happy-dom
// A window of another page is a real same-document frame; happy-dom loads frames only on request.
// @vitest-environment-options {"settings":{"enableIframePageLoading":true}}

import { createHash } from "node:crypto";
import { subscribe, unsubscribe } from "node:diagnostics_channel";

import type { Window } from "happy-dom";
import { afterEach, beforeEach, expect, it } from "vitest";
import { describeHost, downloadHostArtifact, HostApiRefusal, hostedTextDigest, readHostArtifact,
  readHostJob, readHostJson, submitHostJob } from "./hostApi";
import { HOST_API_PROTOCOL, HOST_OPERATIONS } from "./hostApiTypes";

/*
 * The page is a top-level window at the host origin, so the parent it writes to is itself, and its
 * requests cross this DOM's real postMessage, which checks the target origin. The host is the SCPN
 * Studio Hub of another repository, neither in this checkout nor in its CI: its answers are message
 * events by the contract in docs/guides/studio.md.
 */
interface Sent { id: string; type: string; capability: string; payload: unknown }
let controller: AbortController, sent: Sent[], departures: string[], sockets: number;
const JOB = "sj_1234567890abcdef";
const HOST_ORIGIN = "http://127.0.0.1:5173";
const baseline = { jobId: JOB, kind: "analysis", status: "completed", artifacts: [] };
const page = window as unknown as Window;
const network = page.happyDOM.settings.fetch;
const original = { interceptor: network.interceptor, address: window.location.href };

/** Keep each request that reaches the window of the host. */
function receive({ data }: MessageEvent<Sent | null>): void {
  if (data?.type === "scpn:bridge:request") sent.push(data);
}
/** Count every connection this process opens; a hosted panel opens none. */
function socketOpened(): void { sockets += 1; }
/** Let every message sent so far arrive. */
async function delivered(): Promise<void> { await new Promise((resolve) => { window.setTimeout(resolve, 0); }); }

beforeEach(() => {
  page.happyDOM.setURL(HOST_ORIGIN);
  document.documentElement.dataset.hostOrigin = HOST_ORIGIN;
  controller = new AbortController(); sent = []; departures = []; sockets = 0;
  network.interceptor = {
    beforeAsyncRequest: ({ request }) => { departures.push(request.url); return Promise.resolve(); },
    beforeSyncRequest: ({ request }) => { departures.push(request.url); },
  };
  subscribe("net.client.socket", socketOpened);
  window.addEventListener("message", receive);
});
afterEach(async () => {
  controller.abort(); await delivered();
  window.removeEventListener("message", receive);
  unsubscribe("net.client.socket", socketOpened);
  network.interceptor = original.interceptor;
  delete document.documentElement.dataset.hostOrigin;
  page.happyDOM.setURL(original.address);
  expect(departures).toEqual([]); expect(sockets).toBe(0);
});

/** Answer the last request, once it has arrived, as the host would. */
async function answer(result: unknown, ok: unknown = true): Promise<void> {
  await delivered();
  const request = sent.at(-1); if (!request) throw new Error("No request sent");
  window.dispatchEvent(new MessageEvent("message", { source: window, origin: HOST_ORIGIN,
    data: { type: "scpn:bridge:response", id: request.id, ok,
      result: typeof result === "object" && result !== null ? { protocol: HOST_API_PROTOCOL, ...result } : result,
      error: "private runtime diagnostics" } }));
}

it("describes only unique known installed operations using the exact custom capability", async () => {
  const pending = describeHost(controller.signal); await answer({ operations: [...HOST_OPERATIONS] });
  expect(await pending).toEqual(HOST_OPERATIONS);
  expect(sent[0]).toMatchObject({ capability: "custom:sc-neurocore:api",
    payload: { protocol: HOST_API_PROTOCOL, action: "describe" } });
});

it.each([null, [], {}, { operations: null }, { operations: ["training"] },
  { operations: ["simulate", "simulate"] }, { operations: [1] }].map((value) => ({ value })))(
  "refuses malformed installed operations $value", async ({ value }) => {
    const pending = describeHost(controller.signal); await answer(value);
    await expect(pending).rejects.toThrow(/invalid|refused/);
  },
);

it("retains original decimal, large-seed and declaration-order text on every operation", async () => {
  const json = '{"seed":18446744073709551615,"stream":4294967295,"value":1.0000000000000000001,"params":{"z":1,"a":2}}';
  for (const operation of HOST_OPERATIONS) {
    const pending = submitHostJob(operation, json, controller.signal);
    await answer({ ...baseline, kind: operation.startsWith("ir.") ? "compiler" : "analysis" });
    expect((await pending).jobId).toBe(JOB);
    expect(sent.at(-1)?.payload).toEqual({ protocol: HOST_API_PROTOCOL, action: "submit", operation, json });
  }
});

it.each([["[]", HostApiRefusal], ["null", HostApiRefusal], ['"value"', HostApiRefusal], ["x", SyntaxError]] as const)(
  "refuses a scientific document that is no object: %s", async (json, refusal) => {
    const refused = submitHostJob("simulate", json, controller.signal).catch((error: unknown) => error);
    await delivered();
    expect(sent).toEqual([]);
    expect(await refused).toBeInstanceOf(refusal);
  },
);

it("sends a scientific document of one MiB, counted in bytes, and refuses a longer one", async () => {
  const text = "ž".repeat(524_284);
  const most = `{"a":"${text}"}`;
  const refused = submitHostJob("simulate", `{"a":"${text}" }`, controller.signal).catch((error: unknown) => error);
  await delivered();
  expect(sent).toEqual([]);
  expect(await refused).toEqual(new HostApiRefusal("Enter a scientific request object within the one MiB limit."));
  const pending = submitHostJob("simulate", most, controller.signal);
  await answer(baseline);
  expect((await pending).jobId).toBe(JOB);
  expect(sent[0]?.payload).toMatchObject({ json: most });
});

it.each([
  { jobId: "other" }, { jobId: `${JOB}\n` }, { kind: "training" }, { status: "unknown-value" }, { artifacts: null },
  { artifacts: Array.from({ length: 1025 }, () => ({ digest: `sha256:${"a".repeat(64)}`, bytes: 1, result: true })) },
  { artifacts: [{ digest: "invalid", bytes: 1, result: true }] },
  { artifacts: [{ digest: `sha256:${"a".repeat(64)}\n`, bytes: 1, result: true }] },
  { artifacts: [{ digest: `sha256:${"a".repeat(64)}`, bytes: -1, result: true }] },
  { artifacts: [{ digest: `sha256:${"a".repeat(64)}`, bytes: 1.5, result: true }] },
  { artifacts: [{ digest: `sha256:${"a".repeat(64)}`, bytes: 1, result: "true" }] },
])("refuses malformed job projection %j", async (change) => {
  const pending = readHostJob(JOB, "status", controller.signal); await answer({ ...baseline, ...change });
  await expect(pending).rejects.toThrow("invalid");
});

it("rejects crossed job identities and submitted worker families", async () => {
  let pending = readHostJob(JOB, "cancel", controller.signal);
  await answer({ ...baseline, jobId: "sj_0000000000000000" });
  await expect(pending).rejects.toThrow("another job");
  pending = submitHostJob("ir.build", "{}", controller.signal); await answer(baseline);
  await expect(pending).rejects.toThrow("family");
});

it.each(["models", "templates", "result"] as const)("verifies exact %s text, byte count and digest", async (action) => {
  const json = '{"seed":18446744073709551615,"label":"ž"}';
  const digest = await hostedTextDigest(json), bytes = new TextEncoder().encode(json).length;
  const pending = readHostJson(action === "result" ? { action, jobId: JOB } : { action }, controller.signal);
  await answer({ json, digest, bytes }); expect(await pending).toEqual({ json, digest, bytes });
});

it.each(["digest", "size", "hash", "json", "bom", "bytes"])("refuses invalid %s result binding", async (mode) => {
  const json = mode === "json" ? "invalid JSON" : mode === "bom" ? "\ufeff{}" : "{}";
  const data = { json, digest: await hostedTextDigest(json), bytes: new TextEncoder().encode(json).length };
  if (mode === "digest") data.digest = "invalid";
  if (mode === "size") data.bytes += 1;
  if (mode === "hash") data.digest = `sha256:${"0".repeat(64)}`;
  const pending = readHostJson({ action: "result", jobId: JOB }, controller.signal);
  await answer(mode === "bytes" ? { ...data, json: null } : data);
  await expect(pending).rejects.toThrow();
});

it("reads declared binary bytes independently of UTF-8 decoding", async () => {
  const bytes = new Uint8Array([0, 255, 128, 10]);
  const digest = `sha256:${createHash("sha256").update(bytes).digest("hex")}`;
  const pending = readHostArtifact(JOB, digest, controller.signal);
  await answer({ encoding: "base64", data: btoa(String.fromCharCode(...bytes)), bytes: bytes.length, digest });
  expect(await pending).toEqual(bytes);
});

it.each(["encoding", "base64", "digest", "size"])("refuses invalid binary artifact %s", async (mode) => {
  const digest = await hostedTextDigest("artifact"), data = btoa("artifact");
  const pending = readHostArtifact(JOB, digest, controller.signal);
  await answer({ encoding: mode === "encoding" ? "hex" : "base64", data: mode === "base64" ? "?" : data,
    digest: mode === "digest" ? `sha256:${"a".repeat(64)}` : digest, bytes: mode === "size" ? 999 : 8 });
  await expect(pending).rejects.toThrow();
});

it("requests a trusted parent download without sending content or a filename", async () => {
  const artifact = { digest: `sha256:${"b".repeat(64)}`, bytes: 19, result: false };
  const pending = downloadHostArtifact(JOB, artifact, controller.signal);
  await answer({ downloaded: true, ...artifact }); await pending;
  expect(sent[0]?.payload).toEqual({ protocol: HOST_API_PROTOCOL, action: "download", jobId: JOB, digest: artifact.digest });
});

it.each(["status", "digest", "bytes"])("refuses a mismatched download %s receipt", async (mode) => {
  const artifact = { digest: `sha256:${"b".repeat(64)}`, bytes: 19, result: false };
  const pending = downloadHostArtifact(JOB, artifact, controller.signal);
  await answer({ downloaded: mode !== "status", digest: mode === "digest" ? "other" : artifact.digest,
    bytes: mode === "bytes" ? 18 : 19 });
  await expect(pending).rejects.toThrow("receipt");
});

it("ignores other source, origin, id and type, then cancels without accepting a late reply", async () => {
  // The window of another page in this one: a message from there is not from the host.
  const frame = document.createElement("iframe");
  document.body.append(frame);
  const elsewhere = frame.contentWindow;
  if (elsewhere === null || elsewhere === window) throw new Error("Missing window of another page");
  const pending = describeHost(controller.signal).catch((error: unknown) => error);
  await delivered();
  const request = sent[0]; if (!request) throw new Error("Missing request");
  const good = { type: "scpn:bridge:response", id: request.id, ok: true, result: { protocol: HOST_API_PROTOCOL, operations: [] } };
  for (const [source, origin, data] of [
    [elsewhere, HOST_ORIGIN, good],
    [window, "https://evil.example", good],
    [window, HOST_ORIGIN, null],
    [window, HOST_ORIGIN, { ...good, type: "other" }],
    [window, HOST_ORIGIN, { ...good, id: "other" }],
  ] as const) {
    window.dispatchEvent(new MessageEvent("message", { source, origin, data }));
  }
  controller.abort(); await answer({ operations: [] });
  expect(await pending).toEqual(new HostApiRefusal("Runtime request cancelled."));
  const again = describeHost(controller.signal).catch((error: unknown) => error);
  await delivered();
  expect(sent).toHaveLength(1);
  expect(await again).toEqual(new HostApiRefusal("Runtime request cancelled."));
  frame.remove();
});

it("sends nothing while the origin of the host is unknown", async () => {
  delete document.documentElement.dataset.hostOrigin;
  page.happyDOM.setURL("about:blank");
  const refusal = describeHost(controller.signal).catch((error: unknown) => error);
  await delivered();
  expect(sent).toEqual([]);
  expect(await refusal).toEqual(new HostApiRefusal("Host runtime origin is unavailable."));
});

it.each([
  ["a refusal", null, false],
  ["a refusal with a result", { operations: [] }, false],
  ["a result that is not said to be one", { operations: [] }, "true"],
  ["a result of another protocol", { protocol: "sc-neurocore.host-api.v0", operations: [] }, true],
])("takes %s for a refusal, and hides its diagnostic text", async (_what, result, ok) => {
  const refused = describeHost(controller.signal).catch((error: unknown) => error);
  await answer(result, ok);
  expect(await refused).toEqual(new HostApiRefusal("Local runtime request was refused."));
});

it("tells with fixed text that a request could not be sent", async () => {
  // Another page has taken the place of the host, so the browser refuses to deliver to it.
  document.documentElement.dataset.hostOrigin = "https://host-of-before.example";
  const refusal = describeHost(controller.signal).catch((error: unknown) => error);
  await delivered();
  expect(sent).toEqual([]);
  expect(await refusal).toEqual(new HostApiRefusal("Runtime request could not be sent."));
});

it("gives up on a host that says nothing", async () => {
  const from = performance.now();
  const refusal = await describeHost(controller.signal).catch((error: unknown) => error);
  expect(refusal).toEqual(new HostApiRefusal("Runtime request timed out."));
  // The time that the panel gives the host, waited for in full.
  expect(performance.now() - from).toBeGreaterThan(44_000);
});
