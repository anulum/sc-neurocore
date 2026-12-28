// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Tests for the store patches of the audit archives

import { describe, expect, it } from "vitest";

import type {
  StudioAuditQuarantineArchivePurgeResult,
  StudioAuditQuarantineArchiveResult,
  StudioAuditQuarantineArchiveRestoreResult,
  StudioAuditQuarantineArchiveRetentionEntry,
  StudioAuditQuarantineArchiveRetentionPlan,
  StudioAuditQuarantineArchiveSummary,
  StudioAuditQuarantineArchiveValidation,
} from "./api/client";
import {
  auditArchiveCreatedState,
  auditArchivePurgedState,
  auditArchiveRestoredState,
  auditArchiveRetentionLoadedState,
  auditArchiveValidationLoadedState,
} from "./auditShell";

/**
 * Build the summary of one archive, overridden field by field.
 *
 * @param overrides - The fields to change.
 * @returns It.
 */
function archiveSummary(
  overrides: Partial<StudioAuditQuarantineArchiveSummary> = {},
): StudioAuditQuarantineArchiveSummary {
  return {
    archive_artifact_count: overrides.archive_artifact_count ?? 2,
    event_count: overrides.event_count ?? 6,
    quarantine_reason: overrides.quarantine_reason ?? "retention",
    reason_counts: overrides.reason_counts ?? { retention: 6 },
    retained_event_count: overrides.retained_event_count ?? 6,
    source_schema_version: overrides.source_schema_version ?? "studio.audit.export.v1",
    truncated: overrides.truncated ?? false,
  };
}

/**
 * Build the result of writing an archive, overridden field by field.
 *
 * @param overrides - The fields to change.
 * @returns It.
 */
function archiveResult(
  overrides: Partial<StudioAuditQuarantineArchiveResult> = {},
): StudioAuditQuarantineArchiveResult {
  return {
    archive_id: overrides.archive_id ?? "archive-1",
    artifact_paths: overrides.artifact_paths ?? ["audit/archive.json"],
    artifacts: overrides.artifacts ?? [],
    job_id: overrides.job_id ?? "job-archive",
    manifest: overrides.manifest ?? { archive_id: "archive-1" },
    schema_version: overrides.schema_version ?? "studio.audit.quarantine-archive.v1",
    summary: overrides.summary ?? archiveSummary(),
  };
}

/**
 * Build one archive in a retention plan, overridden field by field.
 *
 * @param overrides - The fields to change.
 * @returns It.
 */
function archiveRetentionEntry(
  overrides: Partial<StudioAuditQuarantineArchiveRetentionEntry> = {},
): StudioAuditQuarantineArchiveRetentionEntry {
  return {
    archive_id: overrides.archive_id ?? "archive-1",
    artifact_paths: overrides.artifact_paths ?? ["audit/archive.json"],
    created_at_utc: overrides.created_at_utc ?? "2026-06-21T12:00:00Z",
    disposition: overrides.disposition ?? "retain",
    event_count: overrides.event_count ?? 6,
    finished_at_utc: overrides.finished_at_utc ?? "2026-06-21T12:00:10Z",
    job_id: overrides.job_id ?? "job-archive",
    retained_event_count: overrides.retained_event_count ?? 6,
    summary: overrides.summary ?? archiveSummary(),
  };
}

/**
 * Build a retention plan, overridden field by field.
 *
 * @param overrides - The fields to change.
 * @returns It.
 */
function retentionPlan(
  overrides: Partial<StudioAuditQuarantineArchiveRetentionPlan> = {},
): StudioAuditQuarantineArchiveRetentionPlan {
  return {
    archive_count: overrides.archive_count ?? 1,
    entries: overrides.entries ?? [archiveRetentionEntry()],
    prune_candidate_count: overrides.prune_candidate_count ?? 0,
    retain_count: overrides.retain_count ?? 1,
    retain_latest: overrides.retain_latest ?? 10,
    schema_version: overrides.schema_version ?? "studio.audit.quarantine-retention.v1",
    skipped_record_count: overrides.skipped_record_count ?? 0,
  };
}

/**
 * Build the result of validating an archive, overridden field by field.
 *
 * @param overrides - The fields to change.
 * @returns It.
 */
function archiveValidation(
  overrides: Partial<StudioAuditQuarantineArchiveValidation> = {},
): StudioAuditQuarantineArchiveValidation {
  return {
    archive_id: overrides.archive_id ?? "archive-1",
    errors: overrides.errors ?? [],
    schema_version: overrides.schema_version ?? "studio.audit.quarantine-validation.v1",
    summary: overrides.summary ?? archiveSummary(),
    valid: overrides.valid ?? true,
    warnings: overrides.warnings ?? [],
  };
}

/**
 * Build the result of purging archives, overridden field by field.
 *
 * @param overrides - The fields to change.
 * @returns It.
 */
function archivePurge(
  overrides: Partial<StudioAuditQuarantineArchivePurgeResult> = {},
): StudioAuditQuarantineArchivePurgeResult {
  return {
    not_purged: overrides.not_purged ?? [],
    purged_archive_count: overrides.purged_archive_count ?? 1,
    purged_entries: overrides.purged_entries ?? [
      archiveRetentionEntry({ archive_id: "archive-old", disposition: "prune_candidate" }),
    ],
    retained_archive_count: overrides.retained_archive_count ?? 1,
    retained_entries: overrides.retained_entries ?? [archiveRetentionEntry()],
    retain_latest: overrides.retain_latest ?? 10,
    schema_version: overrides.schema_version ?? "studio.audit.quarantine-purge.v1",
    skipped_record_count: overrides.skipped_record_count ?? 0,
  };
}

/**
 * Build the result of restoring an archive, overridden field by field.
 *
 * @param overrides - The fields to change.
 * @returns It.
 */
function archiveRestore(
  overrides: Partial<StudioAuditQuarantineArchiveRestoreResult> = {},
): StudioAuditQuarantineArchiveRestoreResult {
  return {
    archive_id: overrides.archive_id ?? "archive-restore",
    artifact_paths: overrides.artifact_paths ?? ["audit/restore.json"],
    artifacts: overrides.artifacts ?? [],
    job_id: overrides.job_id ?? "job-restore",
    manifest: overrides.manifest ?? { archive_id: "archive-restore" },
    schema_version: overrides.schema_version ?? "studio.audit.quarantine-restore.v1",
    summary: overrides.summary ?? {
      ...archiveSummary(),
      restore_artifact_count: 2,
      restored_at_utc: "2026-06-21T12:10:00Z",
    },
  };
}

describe("audit archive shell state contract", () => {
  it("builds the patch of an archive that was written", () => {
    const archive = archiveResult();

    expect(auditArchiveCreatedState(archive)).toEqual({
      auditArchive: archive,
      auditError: null,
      auditLoading: false,
    });
  });

  it("builds archive retention and validation patches", () => {
    const plan = retentionPlan();
    const validation = archiveValidation({ warnings: ["extra manifest key ignored"] });

    expect(auditArchiveRetentionLoadedState(plan)).toEqual({
      auditArchiveRetention: plan,
      auditError: null,
      auditLoading: false,
    });
    expect(auditArchiveValidationLoadedState(validation)).toEqual({
      auditArchiveValidation: validation,
      auditError: null,
      auditLoading: false,
    });
  });

  it("builds archive restore and purge patches", () => {
    const restored = archiveRestore();
    const purged = archivePurge();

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
});
