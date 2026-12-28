// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Tests for the state that the admin panel shows

import { at } from "./arrayAt";
import { describe, expect, it } from "vitest";

import type {
  StudioAuditExport,
  StudioAuditQuarantineArchivePurgeResult,
  StudioAuditQuarantineArchiveResult,
  StudioAuditQuarantineArchiveRetentionPlan,
  StudioAuditQuarantineArchiveRestoreResult,
  StudioAuditQuarantineArchiveValidation,
  StudioAuditStatus,
  StudioCapability,
  StudioEvidenceBundleResponse,
  StudioIdentityBrowserUser,
  StudioIdentityServiceAccount,
  StudioJobRecord,
  StudioJobStatus,
  StudioOperatorStatus,
} from "./api/client";
import { buildAdminShellModel, type AdminShellModel } from "./adminShell";

/**
 * Build a healthy capability, overridden field by field.
 *
 * @param overrides - The fields to change.
 * @returns The capability.
 */
function capability(overrides: Partial<StudioCapability> = {}): StudioCapability {
  return {
    capability_id: overrides.capability_id ?? "studio.simulation_workbench",
    title: overrides.title ?? "Simulation Workbench",
    summary: overrides.summary ?? "Run simulations.",
    status: overrides.status ?? "stable",
    healthy: overrides.healthy ?? true,
    message: overrides.message ?? "Ready.",
    requirements: overrides.requirements ?? [],
    evidence: overrides.evidence ?? ["contract_test"],
    ui_placement: overrides.ui_placement ?? "Workbench",
    docs_path: overrides.docs_path ?? "docs/studio/index.md",
  };
}

const auditStatus: StudioAuditStatus = {
  configured: true,
  healthy: false,
  last_error: "AuditPathIsDirectory",
  path_configured: true,
  sink_type: "jsonl",
};

const auditExport: StudioAuditExport = {
  configured: true,
  event_count: 2,
  events: [
    {
      action: "studio.simulation.run",
      decision: "allow",
      event_hash: "hash-1",
      previous_event_hash: null,
      principal_id: "operator-1",
      reason: "authorized",
      request_id: "req-1",
      route: "/api/simulate",
      schema_version: "studio.audit.v1",
      timestamp_utc: "2026-06-19T20:00:00Z",
    },
    {
      action: "studio.audit.export",
      decision: "deny",
      event_hash: "hash-2",
      previous_event_hash: "hash-1",
      principal_id: "operator-2",
      reason: "missing_admin_role",
      request_id: "req-2",
      route: "/api/studio/audit/export",
      schema_version: "studio.audit.v1",
      timestamp_utc: "2026-06-19T20:01:00Z",
    },
  ],
  retained_event_count: 37,
  schema_version: "studio.audit.export.v1",
  sink_type: "jsonl",
  truncated: true,
};

/** The source rows the export and the separate restore file have in common. */
const archivedRows = {
  event_count: 3,
  quarantine_reason: "multiple_quarantine_reasons",
  reason_counts: { chain_break_rows: 1, legacy_or_unverifiable_rows: 2 },
  retained_event_count: 8,
  source_schema_version: "studio.audit.quarantine.export.v1",
  truncated: false,
};

const auditArchive: StudioAuditQuarantineArchiveResult = {
  archive_id: "saqa_sj_archive",
  artifact_paths: [
    "evidence/audit-quarantine/archive.json",
    "evidence/audit-quarantine/manifest.json",
  ],
  artifacts: [
    {
      relative_path: "evidence/audit-quarantine/archive.json",
      sha256: "a".repeat(64),
      size_bytes: 1024,
    },
  ],
  job_id: "sj_archive",
  manifest: { schema_version: "studio.audit-quarantine-archive.v1" },
  schema_version: "studio.audit-quarantine-archive.v1",
  summary: {
    ...archivedRows,
    archive_artifact_count: 2,
  },
};

const auditArchiveRetention: StudioAuditQuarantineArchiveRetentionPlan = {
  archive_count: 2,
  entries: [
    {
      archive_id: "saqa_sj_new",
      artifact_paths: ["evidence/audit-quarantine/archive.json"],
      created_at_utc: "2026-06-21T10:00:00Z",
      disposition: "retain",
      event_count: 3,
      finished_at_utc: "2026-06-21T10:00:01Z",
      job_id: "sj_new",
      retained_event_count: 8,
      summary: auditArchive.summary,
    },
    {
      archive_id: "saqa_sj_old",
      artifact_paths: ["evidence/audit-quarantine/archive.json"],
      created_at_utc: "2026-06-21T09:00:00Z",
      disposition: "prune_candidate",
      event_count: 2,
      finished_at_utc: "2026-06-21T09:00:01Z",
      job_id: "sj_old",
      retained_event_count: 7,
      summary: auditArchive.summary,
    },
  ],
  prune_candidate_count: 1,
  retain_count: 1,
  retain_latest: 1,
  schema_version: "studio.audit-quarantine-archive.retention.v1",
  skipped_record_count: 0,
};

const auditArchivePurge: StudioAuditQuarantineArchivePurgeResult = {
  not_purged: [{ job_id: "sj_gone", message: "There is no such archive.", reason: "missing" }],
  purged_archive_count: 1,
  purged_entries: [at(auditArchiveRetention.entries, 1)],
  retained_archive_count: 1,
  retained_entries: [at(auditArchiveRetention.entries, 0)],
  retain_latest: 1,
  schema_version: "studio.audit-quarantine-archive.purge.v1",
  skipped_record_count: 0,
};

const auditArchiveValidation: StudioAuditQuarantineArchiveValidation = {
  archive_id: "saqa_sj_archive",
  errors: [],
  schema_version: "studio.audit-quarantine-archive.validation.v1",
  summary: auditArchive.summary,
  valid: true,
  warnings: ["manifest_recomputed"],
};

const auditArchiveRestore: StudioAuditQuarantineArchiveRestoreResult = {
  archive_id: "saqa_sj_archive",
  artifact_paths: [
    "evidence/audit-quarantine/restore.jsonl",
    "evidence/audit-quarantine/restore-manifest.json",
  ],
  artifacts: [
    {
      relative_path: "evidence/audit-quarantine/restore.jsonl",
      sha256: "e".repeat(64),
      size_bytes: 512,
    },
    {
      relative_path: "evidence/audit-quarantine/restore-manifest.json",
      sha256: "f".repeat(64),
      size_bytes: 384,
    },
  ],
  job_id: "sj_restore",
  manifest: { schema_version: "studio.audit-quarantine-archive.restore.v1" },
  schema_version: "studio.audit-quarantine-archive.restore.v1",
  summary: {
    ...archivedRows,
    archive_id: auditArchive.archive_id,
    restore_artifact_count: 2,
    restored_at_utc: "2026-06-21T11:00:00Z",
  },
};

const jobStatus: StudioJobStatus = {
  active_count: 1,
  allowed_kinds: ["compiler", "evidence", "synthesis", "training"],
  completed_count: 4,
  configured: true,
  failed_count: 0,
  process_count: 3,
  resource_profiles: [
    {
      default_timeout_seconds: 3,
      execution_models: ["thread", "process"],
      kind: "compiler",
      max_artifact_bytes: 16777216,
    },
  ],
  schema_version: "studio.jobs.status.v1",
  thread_count: 2,
  timed_out_count: 1,
  admission: { admitted: 11, max_concurrent: 4, max_queued: 16, queued: 5, refused: 6, running: 1 },
  interrupted_count: 7,
  pending_purge_count: 8,
  recovery: [{ job_id: "sj_left", previous_status: "running", reason: "the supervisor holding the lease is gone", status: "interrupted" }],
  unknown_count: 9,
  unreaped_workers: ["sj_1234"],
};

const evidenceBundle: StudioEvidenceBundleResponse = {
  artifact_paths: [
    "evidence/audit-export.json",
    "evidence/manifest.json",
  ],
  artifacts: [
    {
      relative_path: "evidence/audit-export.json",
      sha256: "b".repeat(64),
      size_bytes: 128,
    },
    {
      relative_path: "evidence/manifest.json",
      sha256: "c".repeat(64),
      size_bytes: 256,
    },
  ],
  bundle_id: "seb_sj_evidence",
  job_id: "sj_evidence",
  manifest: {
    entries: [
      {
        bundle_path: "evidence/audit-export.json",
        evidence_classification: "audit",
        type: "audit_export",
      },
      {
        bundle_path: "evidence/jobs/sj_compile/artifacts/compiler/compile-evidence.json",
        evidence_classification: "compile",
        source_job_artifact_path: "compiler/compile-evidence.json",
        source_job_id: "sj_compile",
        type: "action_evidence",
      },
      {
        sha256: "d".repeat(64),
        type: "manifest",
      },
    ],
  },
  schema_version: "studio.evidence-bundle.v1",
  summary: {
    artifact_path_count: 2,
    entry_count: 3,
    entry_type_counts: { action_evidence: 1, audit_export: 1, manifest: 1 },
    evidence_classification_counts: { compile: 1 },
    source_job_count: 1,
    source_job_kind_counts: { compiler: 1 },
    source_job_owner_counts: { "studio-compiler": 1 },
  },
};

const jobRecord: StudioJobRecord = {
  artifacts: [
    {
      relative_path: "reports/result.txt",
      sha256: "a".repeat(64),
      size_bytes: 12,
    },
    {
      relative_path: "compiler/compile-evidence.json",
      sha256: "b".repeat(64),
      size_bytes: 256,
    },
  ],
  created_at_utc: "2026-06-19T20:02:00Z",
  error: null,
  execution_model: "process",
  finished_at_utc: "2026-06-19T20:03:00Z",
  job_id: "sj_1234",
  kind: "synthesis",
  owner: "operator-1",
  request_id: "req-3",
  result: { ok: true },
  started_at_utc: "2026-06-19T20:02:01Z",
  status: "completed",
  training_config: null,
};

const identityServiceAccount: StudioIdentityServiceAccount = {
  active: true,
  expires_at_utc: null,
  principal_id: "svc-admin",
  roles: ["studio.admin", "studio.viewer"],
};

const identityBrowserUser: StudioIdentityBrowserUser = {
  active: false,
  expires_at_utc: "2030-01-01T00:00:00Z",
  principal_id: "human-operator",
  roles: ["studio.viewer"],
  username: "operator",
};

const operatorStatus: StudioOperatorStatus = {
  audit: auditStatus,
  browser_login: {
    active_bucket_count: 2,
    cooldown_seconds: 900,
    failure_window_seconds: 300,
    locked_bucket_count: 1,
    max_retry_after_seconds: 120,
    max_failures: 5,
  },
  capabilities: {
    degraded_count: 0,
    experimental_count: 2,
    healthy_count: 1,
    stable_count: 1,
    total_count: 2,
    unavailable_count: 1,
  },
  deployment_profile: "production",
  identity: {
    configured: true,
    header_principal_allowed: false,
    mode: "service_account",
  },
  jobs: jobStatus,
  resource_limits: {
    eda_process_cpu_seconds: 120,
    eda_process_limits_supported: true,
    eda_process_memory_bytes: 2147483648,
    job_default_timeout_seconds: 300,
    job_max_artifact_bytes: 16777216,
  },
  route_policies: {
    admin_count: 17,
    authenticated_count: 56,
    enforced: true,
    protected_audit_action_count: 73,
    protected_count: 73,
    protected_routes_audited: true,
    public_count: 22,
    total_count: 95,
  },
  schema_version: "studio.operator.status.v1",
};

/**
 * Build the whole panel from one fully populated set of payloads.
 *
 * Every case below reads one section of this model, and each builds it again.
 * A single case asserting the whole model reports the first field that moved
 * and hides every other; one case per section reports each independently.
 *
 * @param changes - The payloads that differ in a case.
 * @returns The model.
 */
function fullModel(changes: Partial<Parameters<typeof buildAdminShellModel>[0]> = {}): AdminShellModel {
  return buildAdminShellModel({
    auditArchive,
    auditArchivePurge,
    auditArchiveRetention,
    auditArchiveRestore,
    auditArchiveValidation,
    auditError: "Audit export failed",
    auditExport,
    auditStatus,
    capabilities: [
      capability(),
      capability({
        capability_id: "studio.synthesis_dashboard",
        title: "Synthesis Dashboard",
        status: "unavailable",
        healthy: false,
        message: "Yosys unavailable.",
      }),
    ],
    evidenceBundle,
    evidenceBundleError: null,
    evidenceBundleLoading: false,
    identityBrowserUsers: [identityBrowserUser],
    identityServiceAccounts: [identityServiceAccount],
    jobRecords: [jobRecord],
    jobStatus,
    operatorStatus,
    ...changes,
  });
}

describe("admin shell model", () => {
  it("summarises audit health, its counts and its latest actions", () => {
    const model = fullModel();

    expect(model.audit).toEqual({
      denied: 1,
      error: "Audit export failed",
      browserAuth: 0,
      browserAuthAllowed: 0,
      browserAuthDenied: 0,
      exported: true,
      healthLabel: "unhealthy",
      identityLifecycle: 0,
      identityLifecycleAllowed: 0,
      identityLifecycleDenied: 0,
      lastError: "The audit log cannot be written: a folder stands where its file should be.",
      latestAction: "studio.audit.export",
      latestBrowserAuthAction: null,
      latestIdentityLifecycleAction: null,
      sinkType: "jsonl",
      total: 2,
      retained: 37,
      truncated: true,
    });
  });

  it("counts registered and unhealthy capabilities", () => {
    const model = fullModel();

    expect(model.capabilities).toEqual({
      registered: 2,
      unhealthy: 1,
      loaded: true,
      healthLabel: "degraded",
    });
  });

  it("reports all five audit-archive results side by side", () => {
    const model = fullModel();

    expect(model.auditArchive).toEqual({
      archiveCount: 2,
      archivedEventCount: 3,
      archiveId: "saqa_sj_archive",
      artifactCount: 2,
      error: "Audit export failed",
      listedEntries: [
        {
          archiveId: "saqa_sj_new",
          disposition: "retain",
          eventCount: 3,
          finishedAt: "2026-06-21T10:00:01Z",
          jobId: "sj_new",
          retainedEventCount: 8,
        },
        {
          archiveId: "saqa_sj_old",
          disposition: "prune_candidate",
          eventCount: 2,
          finishedAt: "2026-06-21T09:00:01Z",
          jobId: "sj_old",
          retainedEventCount: 7,
        },
      ],
      lastPurge: "1 purged / 1 retained / 1 not purged",
      notPurged: [{ jobId: "sj_gone", message: "sj_gone was not purged. There is no such archive." }],
      pruneCandidateCount: 1,
      purgeJobIds: ["sj_old"],
      purgedArchiveCount: 1,
      reasonCounts: "chain_break_rows:1, legacy_or_unverifiable_rows:2",
      retainedArchiveCount: 1,
      retainCount: 1,
      retainLatest: 1,
      restoreArchiveId: "saqa_sj_archive",
      restoreArtifactCount: 2,
      restoreJobId: "sj_restore",
      restoreRows: 3,
      skippedRecordCount: 0,
      unlistedCount: 0,
      validationArchiveId: "saqa_sj_archive",
      validationErrors: "none",
      validationStatus: "valid",
      validationWarnings: "manifest_recomputed",
    });
  });

  it("reports the job queue and flags one that needs attention", () => {
    const model = fullModel();

    expect(model.jobs).toEqual({
      active: 1,
      allowedKinds: "compiler, evidence, synthesis, training",
      completed: 4,
      configured: true,
      failed: 0,
      asked: true,
      healthLabel: "attention",
      interrupted: 7,
      pendingPurges: 8,
      processCount: 3,
      recovered: [{ detail: "was running when the service started - the supervisor holding the lease is gone", jobId: "sj_left", status: "interrupted" }],
      refused: 6,
      resourceProfiles: ["compiler: 3s, 16777216 bytes, thread+process"],
      threadCount: 2,
      timedOut: 1,
      unknownOutcome: 9,
      unreapedWorkers: ["sj_1234"],
      waiting: 5,
    });
  });

  it("describes an evidence bundle, its artefacts and its manifest", () => {
    const model = fullModel();

    expect(model.evidenceBundle).toEqual({
      artifactCount: 2,
      artifacts: [
        {
          relativePath: "evidence/audit-export.json",
          sha256: "b".repeat(64),
          sha256Label: "bbbbbbbbbbbb",
          sizeBytes: 128,
          sizeLabel: "128 B",
        },
        {
          relativePath: "evidence/manifest.json",
          sha256: "c".repeat(64),
          sha256Label: "cccccccccccc",
          sizeBytes: 256,
          sizeLabel: "256 B",
        },
      ],
      bundleId: "seb_sj_evidence",
      entries: [
        {
          classification: "audit",
          detail: "evidence/audit-export.json",
          index: 0,
          source: "evidence/audit-export.json",
          type: "audit_export",
        },
        {
          classification: "compile",
          detail: "compiler/compile-evidence.json",
          index: 1,
          source: "job sj_compile",
          type: "action_evidence",
        },
        {
          classification: "unclassified",
          detail: "sha dddddddddddd",
          index: 2,
          source: "bundle",
          type: "manifest",
        },
      ],
      entryTypes: "action_evidence:1, audit_export:1, manifest:1",
      error: null,
      evidenceClasses: "compile:1",
      jobId: "sj_evidence",
      loading: false,
      manifestEntryCount: 3,
      sourceJobs: "1 - compiler:1",
    });
  });

  it("lists recent job records newest first, counting evidence artefacts", () => {
    const model = fullModel();

    expect(model.jobRecords).toEqual([
      {
        artifactCount: 2,
        artifactPaths: "reports/result.txt, compiler/compile-evidence.json",
        createdAt: "2026-06-19T20:02:00Z",
        evidenceArtifactCount: 1,
        error: null,
        executionModel: "process",
        finishedAt: "2026-06-19T20:03:00Z",
        jobId: "sj_1234",
        kind: "synthesis",
        owner: "operator-1",
        status: "completed",
      },
    ]);
  });

  it("lists service accounts by principal", () => {
    const model = fullModel();

    expect(model.identityAccounts).toEqual([
      {
        active: true,
        activeLabel: "active",
        expiresAt: null,
        principalId: "svc-admin",
        rolesText: "studio.admin, studio.viewer",
      },
    ]);
  });

  it("lists browser users by username", () => {
    const model = fullModel();

    expect(model.identityBrowserUsers).toEqual([
      {
        active: false,
        activeLabel: "disabled",
        expiresAt: "2030-01-01T00:00:00Z",
        principalId: "human-operator",
        rolesText: "studio.viewer",
        username: "operator",
      },
    ]);
  });

  it("renders every deployment setting as a labelled string", () => {
    const model = fullModel();

    expect(model.operator).toEqual({
      browserLoginActiveBuckets: "2",
      browserLoginCooldown: "900s",
      browserLoginLockedBuckets: "1",
      browserLoginLimit: "5",
      browserLoginMaxRetryAfter: "120s",
      browserLoginWindow: "300s",
      deploymentProfile: "production",
      edaCpuLimit: "120s",
      edaLimitSupport: "supported",
      edaMemoryLimit: "2 GiB",
      identityMode: "service_account",
      jobArtifactLimit: "16 MiB",
      jobTimeout: "300s",
      routePolicyAuditLabel: "audited",
      routePolicyInventory: "95 total / 73 protected",
      routePolicyLabel: "enforced",
      schemaVersion: "studio.operator.status.v1",
    });
  });

  it("says which settings have no limit, are off, or cannot be held", () => {
    const { operator } = fullModel({
      operatorStatus: {
        ...operatorStatus,
        browser_login: { ...operatorStatus.browser_login, max_retry_after_seconds: 12.25 },
        resource_limits: {
          ...operatorStatus.resource_limits,
          eda_process_cpu_seconds: null, eda_process_limits_supported: false, eda_process_memory_bytes: null,
        },
        route_policies: { ...operatorStatus.route_policies, enforced: false, protected_routes_audited: false },
      },
    });

    expect(operator).toMatchObject({
      browserLoginMaxRetryAfter: "12.3s", edaCpuLimit: "unbounded", edaLimitSupport: "unsupported",
      edaMemoryLimit: "unbounded", routePolicyAuditLabel: "incomplete", routePolicyLabel: "disabled",
    });
  });

  it("does not call a queue without a place to keep its jobs a ready one", () => {
    expect(fullModel({ operatorStatus: { ...operatorStatus, jobs: { ...jobStatus, configured: false } } }).jobs).toMatchObject({
      configured: false, healthLabel: "unconfigured",
    });
  });

  it("says that an archive has not been finished", () => {
    const entry = { ...at(auditArchiveRetention.entries, 0), finished_at_utc: null };
    expect(fullModel({ auditArchiveRetention: { ...auditArchiveRetention, entries: [entry] } }).auditArchive.listedEntries)
      .toMatchObject([{ finishedAt: "unfinished", jobId: "sj_new" }]);
  });

  it("lists an artefact the bundle does not describe, and an entry that says nothing of itself", () => {
    const replay = { replay_route: "POST /api/simulate" };
    const { evidenceBundle: shown } = fullModel({
      evidenceBundle: {
        ...evidenceBundle, artifact_paths: ["evidence/lost.json"], manifest: { entries: [replay, {}, "no record"] },
      },
    });

    expect(shown.artifacts).toEqual([{
      relativePath: "evidence/lost.json", sha256: "unknown", sha256Label: "unknown", sizeBytes: null, sizeLabel: "unknown",
    }]);
    expect(shown.entries).toEqual([
      { classification: "unclassified", detail: "POST /api/simulate", index: 0, source: "POST /api/simulate", type: "unknown" },
      { classification: "unclassified", detail: "manifest entry", index: 1, source: "bundle", type: "unknown" },
    ]);
  });

  it("summarises readiness posture", () => {
    const model = fullModel();

    expect(model.readiness).toMatchObject({
      blockingCount: 0,
      headline: "Readiness has warnings",
      posture: "warning",
      readyCount: 4,
      warningCount: 3,
    });
  });

  it("orders the readiness items as the panel shows them", () => {
    const model = fullModel();

    expect(model.readiness.items.map((item) => [item.key, item.status])).toEqual([
      ["profile", "ready"],
      ["routes", "ready"],
      ["identity", "ready"],
      ["audit", "warning"],
      ["jobs", "warning"],
      ["resources", "ready"],
      ["capabilities", "warning"],
    ]);
  });

  it("keeps the unhealthy capabilities for the panel to name", () => {
    const model = fullModel();

    expect(model.unhealthyCapabilities).toHaveLength(1);
  });

  it("keeps the most recent audit events, newest first", () => {
    const model = fullModel();

    expect(model.recentAuditEvents.map((event) => event.action)).toEqual([
      "studio.audit.export",
      "studio.simulation.run",
    ]);
  });
});
