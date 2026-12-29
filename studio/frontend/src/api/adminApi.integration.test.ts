// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Read an operator's audit archive and follow an analysis receipt on the live service

// @vitest-environment happy-dom

import { randomUUID } from "node:crypto";
import { readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";

import type { Window } from "happy-dom";
import { afterAll, beforeAll, expect, it } from "vitest";

import { jobReaches, startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { hostTime } from "../hostTime";
import {
  createStudioAuditQuarantineArchive, fetchStudioAuditExport, fetchStudioAuditQuarantineArchiveRetention,
  fetchStudioJobArtifact, fetchStudioJobAtStatusRoute, fetchStudioJobRecord, loginStudioBrowserUser,
  restoreStudioAuditQuarantineArchive, setStudioAuthToken, submitAnalysisJob,
} from "./client";

const dom = window as unknown as Window;
const originalHeaders = dom.happyDOM.settings.fetch.requestHeaders;
const originalAddress = window.location.href;
let server: CandidateTestServer | undefined;
let log: string;

beforeAll(async () => {
  const password = randomUUID();
  server = await startCandidateTestServer(password, ["studio.admin"]);
  log = join(server.root, "audit.jsonl");
  dom.happyDOM.setURL(server.origin);
  dom.happyDOM.settings.fetch.requestHeaders = [
    { url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api\//, headers: { "sec-fetch-site": "same-origin" } },
  ];
  setStudioAuthToken((await loginStudioBrowserUser("alice", password)).access_token);
}, hostTime(120_000));

afterAll(async () => {
  setStudioAuthToken(null);
  dom.happyDOM.settings.fetch.requestHeaders = originalHeaders;
  dom.happyDOM.setURL(originalAddress);
  await server?.stop();
}, hostTime(60_000));

it("exports in log order and restores the newest hundred legacy rows as a separate file", async () => {
  // A retained log from before events carried digests, followed by the service's own more recent entries.
  const legacy = Array.from({ length: 101 }, (_, index) => ({
    action: "studio.legacy", decision: "allow", principal_id: "operator", reason: "legacy row",
    request_id: `legacy-${index}`, route: "/api/legacy", schema_version: "studio.audit.v1",
    timestamp_utc: new Date(Date.UTC(2026, 5, 20, 0, 0, index)).toISOString(),
  }));
  const prefix = legacy.map((event) => JSON.stringify(event)).join("\n") + "\n";
  await writeFile(log, prefix + await readFile(log, "utf8"));

  const page = await fetchStudioAuditExport();
  const retained = (await readFile(log, "utf8")).trimEnd().split("\n");
  const ids = retained.map((row) => (JSON.parse(row) as { request_id: string | null }).request_id);
  expect(page).toMatchObject({ event_count: 100, retained_event_count: retained.length, truncated: true });
  expect(page.events.map((event) => event.request_id)).toEqual(ids.slice(-100));

  const archive = await createStudioAuditQuarantineArchive();
  expect(archive.summary).toMatchObject({ event_count: 100, truncated: true });
  const file = await fetchStudioJobArtifact(archive.job_id, "evidence/audit-quarantine/archive.json");
  const contents = JSON.parse(await file.text()) as Record<string, unknown>;
  expect(contents).toMatchObject({
    archive_id: archive.archive_id,
    quarantine_export: { events: legacy.slice(1).map(({ request_id }) => ({ request_id })) },
  });

  const plan = await fetchStudioAuditQuarantineArchiveRetention();
  expect(plan).toMatchObject({
    retain_latest: 10, retain_count: 1, prune_candidate_count: 0,
    entries: [{ job_id: archive.job_id, archive_id: archive.archive_id, disposition: "retain", event_count: 100 }],
  });
  const restore = await restoreStudioAuditQuarantineArchive(contents, archive.manifest);
  const rows = await fetchStudioJobArtifact(restore.job_id, "evidence/audit-quarantine/restore.jsonl");
  const restored = (await rows.text()).trimEnd().split("\n").map((row) => JSON.parse(row) as unknown);
  expect(restored).toMatchObject(legacy.slice(1));
  expect(restore.summary).toMatchObject({
    archive_id: archive.archive_id, restore_artifact_count: restore.artifact_paths.length,
    event_count: restored.length, truncated: true,
  });
  expect(restore.summary).not.toHaveProperty("archive_artifact_count");
  const live = (await readFile(log, "utf8")).trimEnd().split("\n");
  expect(live.slice(0, retained.length)).toEqual(retained);
  expect(live.slice(retained.length).some((row) => row.includes("legacy-"))).toBe(false);
}, hostTime(120_000));

it("finds the same completed curve through the receipt and its site-relative and API-relative addresses", async () => {
  const receipt = await submitAnalysisJob({
    analysis: "fi_curve",
    payload: { model_name: "AdExNeuron", dt: 0.1, duration: 20, i_min: 0, i_max: 50, i_steps: 3 },
  });
  await jobReaches(() => fetchStudioJobRecord(receipt.job_id), "completed");
  const record = await fetchStudioJobRecord(receipt.job_id);
  expect(record).toMatchObject({ job_id: receipt.job_id, status: "completed", result: { currents: [0, 25, 50] } });

  const route = receipt.status_route;
  expect(route).toBe(`/api/analysis/jobs/${receipt.job_id}`);
  expect(await fetchStudioJobAtStatusRoute(route)).toEqual(record);
  expect(await fetchStudioJobAtStatusRoute(route.slice("/api".length))).toEqual(record);
  expect(await fetchStudioJobAtStatusRoute(route.slice("/api/".length))).toEqual(record);
  expect(await fetchStudioJobAtStatusRoute(`  ${route.slice(1)}\n`)).toEqual(record);
}, hostTime(120_000));

it.each([" \n", "/api", "/api/"])("reports a missing job address for %j without asking the service", async (address) => {
  const before = await readFile(log);
  await expect(fetchStudioJobAtStatusRoute(address)).rejects.toThrow("The job receipt has no status address.");
  expect(await readFile(log)).toEqual(before);
});
