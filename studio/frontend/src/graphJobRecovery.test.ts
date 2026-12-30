// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Actual browser graph recovery and retained input seals
// @vitest-environment happy-dom

import { beforeEach, expect, it } from "vitest";
import {
  graphWorkspaceId, initialGraphWorkspaceId, loadGraphJobRecovery, prepareGraphJobRecovery,
  readGraphJobRecovery, storeGraphJobRecovery, type GraphJobRecovery,
} from "./graphJobRecovery";
import { openStudioSessions } from "./studioSessionEntries";
import corpus from "./test-data/graphJobContract.json";

/** Read the real producer's request/validation pair into retained recovery metadata. */
function fixture(): GraphJobRecovery {
  return {
    schema_version: "studio.graph.job-recovery.v1", owner: "alice", selectedJobId: null,
    submission: { requestJson: corpus.request_text, retryKey: "original-request", validation: structuredClone(corpus.validation) },
  };
}

beforeEach(() => { localStorage.clear(); sessionStorage.clear(); });

it("persists exact input/key and restores its independently checked actual server interpretation", async () => {
  const workspace = graphWorkspaceId();
  const recovery = fixture();
  expect(openStudioSessions()).toEqual({ savedSessions: [], unreadSessions: [] });
  storeGraphJobRecovery(workspace, recovery);
  expect(openStudioSessions()).toEqual({ savedSessions: [], unreadSessions: [] });
  expect(initialGraphWorkspaceId()).toBe(workspace);
  const restored = loadGraphJobRecovery(workspace, "alice");
  expect(restored).toEqual(recovery);
  expect(loadGraphJobRecovery(workspace, "bob")).toBeNull();
  expect(loadGraphJobRecovery(graphWorkspaceId(), "alice")).toBeNull();
  if (restored?.submission === null || restored?.submission === undefined) throw new Error("Missing retained input");
  const prepared = await prepareGraphJobRecovery(restored.submission);
  expect(prepared.request.json).toBe(recovery.submission?.requestJson);
  expect(prepared.identity.projected_neuron_steps).toBe(800);
  expect(prepared.request.inputKey).not.toContain('"position"');
  storeGraphJobRecovery(workspace, { ...recovery, selectedJobId: corpus.completed.job_id, submission: null });
  expect(loadGraphJobRecovery(workspace, "alice")).toMatchObject({ selectedJobId: corpus.completed.job_id, submission: null });
});

it("assigns fresh UUIDs only to absent/initial invalid context, never to explicitly malformed saved identities", () => {
  expect(initialGraphWorkspaceId()).toMatch(/^[0-9a-f-]{36}$/);
  sessionStorage.setItem("sc-neurocore-current-graph-workspace", "corrupt");
  expect(initialGraphWorkspaceId()).toMatch(/^[0-9a-f-]{36}$/);
  expect(() => graphWorkspaceId("corrupt")).toThrow("identity is invalid");
  expect(() => graphWorkspaceId(null)).toThrow("identity is invalid");
  expect(readGraphJobRecovery(undefined)).toBeNull();
  expect(readGraphJobRecovery(null)).toBeNull();
});

it.each([
  { path: "schema_version", condition: "an unsupported version", value: "unknown" },
  { path: "owner", condition: "an empty account", value: "" },
  { path: "owner", condition: "a numeric account", value: 1 },
  { path: "selectedJobId", condition: "a relative path", value: "../job" },
  { path: "selectedJobId", condition: "a numeric identifier", value: 4 },
  { path: "submission", condition: "a number", value: 3 },
  { path: "submission", condition: "an array", value: [] },
])("refuses recovery metadata $path with $condition", ({ path, value }) => {
  const valid = fixture();
  expect(readGraphJobRecovery(valid)).toStrictEqual(valid);
  const invalid = { ...valid, [path]: value };
  expect(invalid).not.toStrictEqual(valid);
  const before = structuredClone(invalid);
  const reason = path === "submission" ? "Saved graph job retry input is invalid." : "Saved graph job recovery is invalid.";
  expect(() => readGraphJobRecovery(invalid)).toThrow(reason);
  expect(invalid).toStrictEqual(before);
});

it.each([
  { path: "requestJson", condition: "empty text", value: "" },
  { path: "requestJson", condition: "a numeric body", value: 4 },
  { path: "retryKey", condition: "an embedded space", value: "space key" },
  { path: "retryKey", condition: "a numeric key", value: 3 },
])("refuses retained submission $path with $condition", ({ path, value }) => {
  const valid = fixture();
  expect(readGraphJobRecovery(valid)).toStrictEqual(valid);
  const invalid = { ...valid, submission: { ...valid.submission, [path]: value } };
  expect(invalid).not.toStrictEqual(valid);
  const before = structuredClone(invalid);
  expect(() => readGraphJobRecovery(invalid)).toThrow("Saved graph job retry input is invalid.");
  expect(invalid).toStrictEqual(before);
});

it("refuses a retained requestJson one byte beyond 16 MiB", () => {
  const valid = fixture();
  const requestJson = "x".repeat(16 * 1024 * 1024 + 1);
  const invalid = { ...valid, submission: { ...valid.submission, requestJson } };
  const before = structuredClone(invalid);
  expect(() => readGraphJobRecovery(invalid)).toThrow("Saved graph job retry input is invalid.");
  expect(invalid).toStrictEqual(before);
});

it("measures requestJson in UTF-8 bytes at the inclusive limit", async () => {
  const valid = fixture();
  if (!valid.submission) throw new Error("Missing input");
  const requestJson = valid.submission.requestJson.padEnd(16 * 1024 * 1024);
  const atLimit = { ...valid, submission: { ...valid.submission, requestJson } };
  const saved = readGraphJobRecovery(atLimit)?.submission;
  if (!saved) throw new Error("Missing retained input");
  expect((await prepareGraphJobRecovery(saved)).identity.graph_sha256).toBe(corpus.validation.graph_sha256);
  const wider = requestJson.replace('"label":"e"', '"label":"é"');
  expect(wider.length).toBe(requestJson.length);
  expect(new TextEncoder().encode(wider).length).toBe(requestJson.length + 1);
  const invalid = { ...valid, submission: { ...valid.submission, requestJson: wider } };
  expect(() => readGraphJobRecovery(invalid)).toThrow("Saved graph job retry input is invalid.");
  expect(invalid.submission.requestJson === wider).toBe(true);
  expect(atLimit.submission.requestJson === requestJson).toBe(true);
});

it.each(["schema_version", "owner", "selectedJobId", "submission"] as const)(
  "refuses recovery metadata missing %s", (field) => {
    const incomplete = { ...fixture() };
    expect(Object.hasOwn(incomplete, field)).toBe(true);
    expect(Reflect.deleteProperty(incomplete, field)).toBe(true);
    const before = structuredClone(incomplete);
    expect(() => readGraphJobRecovery(incomplete)).toThrow("Saved graph job recovery is invalid.");
    expect(incomplete).toStrictEqual(before);
  },
);

it.each(["requestJson", "retryKey", "validation"] as const)(
  "refuses a retained submission missing %s", (field) => {
    const incomplete = fixture();
    if (incomplete.submission === null) throw new Error("Missing input");
    expect(Object.hasOwn(incomplete.submission, field)).toBe(true);
    expect(Reflect.deleteProperty(incomplete.submission, field)).toBe(true);
    const before = structuredClone(incomplete);
    expect(() => readGraphJobRecovery(incomplete)).toThrow("Saved graph job retry input is invalid.");
    expect(incomplete).toStrictEqual(before);
  },
);

it.each([
  { kind: "an array", raw: [] }, { kind: "a number", raw: 3 }, { kind: "text", raw: "record" },
])("refuses $kind in place of a recovery document", ({ raw }) => {
  const before = structuredClone(raw);
  expect(() => readGraphJobRecovery(raw)).toThrow("Saved graph job recovery is invalid.");
  expect(raw).toStrictEqual(before);
});

it.each(["a different owner", "broken JSON"] as const)("preserves stored metadata on refusal of %s", (reason) => {
  const workspace = graphWorkspaceId();
  const value = fixture();
  storeGraphJobRecovery(workspace, value);
  const key = localStorage.key(0);
  if (key === null) throw new Error("Recovery was not stored");
  const bytes = reason === "broken JSON" ? "{broken" : JSON.stringify({ ...value, owner: "bob" });
  localStorage.setItem(key, bytes);
  expect(() => loadGraphJobRecovery(workspace, "alice")).toThrow(reason === "broken JSON" ? SyntaxError : "another account");
  expect(localStorage.getItem(key)).toBe(bytes);
});

it.each([
  { condition: "broken request JSON", change: { requestJson: "{broken" }, reason: SyntaxError },
  { condition: "a changed seed and empty network", change: { requestJson: '{"populations":[],"projections":[],"seed":43}' }, reason: "does not match" },
  { condition: "a missing validation", change: { validation: null }, reason: "Invalid asynchronous" },
])("refuses a stored retry with $condition", async ({ change, reason }) => {
  const { submission } = fixture();
  if (submission === null) throw new Error("Missing input");
  const changed = { ...submission, ...change };
  expect(changed).not.toStrictEqual(submission);
  const before = structuredClone(changed);
  await expect(prepareGraphJobRecovery(changed)).rejects.toThrow(reason);
  expect(changed).toStrictEqual(before);
});
