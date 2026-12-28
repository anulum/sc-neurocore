// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — State of the administration panel after each live archive operation
// @vitest-environment happy-dom

import { randomUUID } from "node:crypto";
import { readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";

import type { Window } from "happy-dom";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import {
  createStudioAuditQuarantineArchive, fetchStudioAuditExport, fetchStudioAuditQuarantineArchiveRetention,
  fetchStudioJobArtifact, fetchStudioJobs, fetchStudioOperatorStatus, loginStudioBrowserUser,
  purgeStudioAuditQuarantineArchiveRetention, restoreStudioAuditQuarantineArchive, setStudioAuthToken,
  validateStudioAuditQuarantineArchive,
} from "./api/client";
import {
  auditExportLoadedState, auditArchiveCreatedState, auditArchivePurgedState, auditArchiveRestoredState,
  auditArchiveRetentionLoadedState, auditArchiveValidationLoadedState,
} from "./auditShell";
import { startCandidateTestServer, type CandidateTestServer } from "./candidateTestServer";

const dom = window as unknown as Window;
const originalAddress = window.location.href;
const originalHeaders = dom.happyDOM.settings.fetch.requestHeaders;
let server: CandidateTestServer | undefined;
let log: string;

beforeEach(async () => {
  const password = randomUUID();
  server = await startCandidateTestServer(password, ["studio.admin"]);
  log = join(server.root, "audit.jsonl");
  dom.happyDOM.setURL(server.origin);
  dom.happyDOM.settings.fetch.requestHeaders = [
    { url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api\//, headers: { "sec-fetch-site": "same-origin" } },
  ];
  setStudioAuthToken((await loginStudioBrowserUser("alice", password)).access_token);
});

afterEach(async () => {
  setStudioAuthToken(null);
  dom.happyDOM.settings.fetch.requestHeaders = originalHeaders;
  dom.happyDOM.setURL(originalAddress);
  await server?.stop();
  server = undefined;
});

/** Put six unsigned historical records before the current service's first entry. */
async function retainOlderLog(): Promise<void> {
  const rows = Array.from({ length: 6 }, (_, index) => JSON.stringify({
    action: "studio.legacy", decision: "allow", principal_id: "operator", reason: "legacy row",
    route: "/api/legacy", request_id: `older-${String(index)}`, schema_version: "studio.audit.v1",
    timestamp_utc: `2026-06-20T00:00:0${String(index)}Z`,
  }));
  await writeFile(log, rows.join("\n") + "\n" + await readFile(log, "utf8"));
}

/**
 * Read the archive written by the worker for validation and restoration.
 *
 * @param jobId - Identifier on the archive receipt.
 * @returns The downloaded archive.
 */
async function download(jobId: string): Promise<Record<string, unknown>> {
  const file = await fetchStudioJobArtifact(jobId, "evidence/audit-quarantine/archive.json");
  return JSON.parse(await file.text()) as Record<string, unknown>;
}

describe("audit archive shell state contract", () => {
  it("reports an archive and the export separately after the worker finishes", async () => {
    await retainOlderLog();
    await createStudioAuditQuarantineArchive(1);
    await createStudioAuditQuarantineArchive(3);
    const archive = await createStudioAuditQuarantineArchive(6);
    const exported = await fetchStudioAuditExport();
    const operator = await fetchStudioOperatorStatus();
    const jobs = await fetchStudioJobs();
    expect(archive.summary).toMatchObject({
      event_count: 6, reason_counts: { legacy_or_unverifiable_rows: 6 },
      source_schema_version: "studio.audit.quarantine.export.v1", truncated: false,
    });
    expect(operator.audit).toMatchObject({ healthy: false, last_error: "AuditIntegrityMissingHash" });
    expect(operator.jobs.completed_count).toBe(3);
    expect(jobs.jobs).toContainEqual(expect.objectContaining({ job_id: archive.job_id, status: "completed" }));

    expect(auditExportLoadedState(exported)).toEqual({ auditError: null, auditExport: exported, auditLoading: false });
    expect(auditArchiveCreatedState(archive)).toEqual({
      auditArchive: archive,
      auditError: null,
      auditLoading: false,
    });
  });

  it("builds archive retention and validation patches", async () => {
    await retainOlderLog();
    const first = await createStudioAuditQuarantineArchive(1);
    const second = await createStudioAuditQuarantineArchive(6);
    const contents = await download(first.job_id);
    const plan = await fetchStudioAuditQuarantineArchiveRetention(1);
    const validation = await validateStudioAuditQuarantineArchive(contents, first.manifest);
    const other = await validateStudioAuditQuarantineArchive(contents, second.manifest);
    expect(plan).toMatchObject({ retain_count: 1, prune_candidate_count: 1 });
    expect(validation).toMatchObject({ valid: true, archive_id: first.archive_id, warnings: [], errors: [] });
    expect(other.valid).toBe(false);
    expect(other.errors).toEqual(["manifest_archive_id_mismatch", "manifest_summary_mismatch"]);

    expect(auditArchiveRetentionLoadedState(plan)).toEqual({
      auditArchiveRetention: plan,
      auditError: null,
      auditLoading: false,
    });
    for (const report of [validation, other]) {
      expect(auditArchiveValidationLoadedState(report)).toEqual({
        auditArchiveValidation: report,
        auditError: null,
        auditLoading: false,
      });
    }
    // The public state contract also accepts a warning. This service currently emits none.
    const annotated = { ...validation, warnings: ["extra manifest key ignored"] };
    expect(auditArchiveValidationLoadedState(annotated).auditArchiveValidation).toEqual(annotated);
  });

  it("reports a restore and a purge alongside the remaining jobs", async () => {
    await retainOlderLog();
    const archive = await createStudioAuditQuarantineArchive(6);
    const contents = await download(archive.job_id);
    await createStudioAuditQuarantineArchive(2);
    await createStudioAuditQuarantineArchive(3);
    await createStudioAuditQuarantineArchive(4);
    const restored = await restoreStudioAuditQuarantineArchive(contents, archive.manifest);
    expect(restored.summary).toMatchObject({
      archive_id: archive.archive_id, event_count: 6, restore_artifact_count: 2,
      source_schema_version: "studio.audit.quarantine.export.v1",
    });
    expect(restored.summary).not.toHaveProperty("archive_artifact_count");
    const before = await fetchStudioAuditQuarantineArchiveRetention(2);
    const target = before.entries.find(entry => entry.disposition === "prune_candidate");
    if (!target) throw new Error("No archive was offered for removal.");
    const purged = await purgeStudioAuditQuarantineArchiveRetention(2, [target.job_id]);
    const plan = await fetchStudioAuditQuarantineArchiveRetention(2);
    expect(purged.purged_entries.map(entry => entry.job_id)).toEqual([target.job_id]);
    expect(plan).toMatchObject({ retain_count: 2, prune_candidate_count: 1 });
    const operator = await fetchStudioOperatorStatus();
    const jobs = await fetchStudioJobs();
    expect(operator.jobs.completed_count).toBe(4);
    const ids = jobs.jobs.map(job => job.job_id);
    expect(ids).not.toContain(target.job_id);
    expect(ids).toContain(restored.job_id);
    expect(auditArchiveRestoredState(restored)).toEqual({
      auditArchiveRestore: restored,
      auditArchiveValidation: null,
      auditError: null,
      auditLoading: false,
    });
    expect(auditArchivePurgedState(purged)).toEqual({
      auditArchivePurge: purged,
      auditError: null,
      auditLoading: false,
    });
  });

  it("carries an empty quarantine through validation and restore without inventing a reason", async () => {
    const archive = await createStudioAuditQuarantineArchive();
    const contents = await download(archive.job_id);
    const validation = await validateStudioAuditQuarantineArchive(contents, archive.manifest);
    const restored = await restoreStudioAuditQuarantineArchive(contents, archive.manifest);
    expect(validation.valid).toBe(true);
    for (const summary of [archive.summary, validation.summary, restored.summary]) {
      expect(summary).toMatchObject({ event_count: 0, reason_counts: {}, quarantine_reason: null });
    }
    const rows = await fetchStudioJobArtifact(restored.job_id, "evidence/audit-quarantine/restore.jsonl");
    expect(await rows.text()).toBe("");
    expect((await fetchStudioOperatorStatus()).audit.healthy).toBe(true);
  });
});
