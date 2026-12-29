// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio readiness activation state tests
import { describe, expect, it } from "vitest";

import type { StudioOperatorStatus } from "./api/client";
import { buildStudioReadinessModel, jobReviewAction } from "./studioReadiness";

/**
 * Build a fully healthy operator status, overridden field by field.
 *
 * @param overrides - The fields to change.
 * @returns The status.
 */
function operatorStatus(overrides: Partial<StudioOperatorStatus> = {}): StudioOperatorStatus {
  const base: StudioOperatorStatus = {
    audit: {
      configured: true,
      healthy: true,
      last_error: null,
      path_configured: true,
      sink_type: "jsonl",
    },
    browser_login: {
      active_bucket_count: 0,
      cooldown_seconds: 900,
      failure_window_seconds: 300,
      locked_bucket_count: 0,
      max_failures: 5,
      max_retry_after_seconds: 0,
    },
    capabilities: {
      degraded_count: 0,
      experimental_count: 2,
      healthy_count: 10,
      stable_count: 8,
      total_count: 10,
      unavailable_count: 0,
    },
    deployment_profile: "production",
    identity: {
      configured: true,
      header_principal_allowed: false,
      mode: "service_account",
    },
    jobs: {
      active_count: 0,
      allowed_kinds: ["compiler", "evidence", "synthesis", "training"],
      completed_count: 2,
      configured: true,
      failed_count: 0,
      process_count: 2,
      resource_profiles: [],
      schema_version: "studio.jobs.status.v2",
      thread_count: 1,
      timed_out_count: 0,
      admission: { admitted: 0, max_concurrent: 4, max_queued: 16, queued: 0, refused: 0, running: 0 },
      interrupted_count: 0,
      pending_purge_count: 0,
      recovery: [],
      unknown_count: 0,
      unreaped_workers: [],
    },
    resource_limits: {
      eda_process_cpu_seconds: 120,
      eda_process_limits_supported: true,
      eda_process_memory_bytes: 2147483648,
      job_default_timeout_seconds: 300,
      job_max_artifact_bytes: 16777216,
    },
    route_policies: {
      admin_count: 10,
      authenticated_count: 20,
      enforced: true,
      protected_audit_action_count: 30,
      protected_count: 30,
      protected_routes_audited: true,
      public_count: 5,
      total_count: 35,
    },
    schema_version: "studio.operator.status.v1",
  };
  return {
    ...base,
    ...overrides,
  };
}

describe("studio readiness model", () => {
  it("marks a fully configured production operator profile as ready", () => {
    const model = buildStudioReadinessModel(operatorStatus());

    expect(model.posture).toBe("ready");
    expect(model.blockingCount).toBe(0);
    expect(model.warningCount).toBe(0);
    expect(model.readyCount).toBe(7);
    expect(model.headline).toBe("Ready for configured profile");
    expect(model.items.map((item) => item.status)).toEqual([
      "ready",
      "ready",
      "ready",
      "ready",
      "ready",
      "ready",
      "ready",
    ]);
  });

  it("turns local development gaps into explicit blockers and warnings", () => {
    const model = buildStudioReadinessModel(operatorStatus({
      audit: {
        configured: false,
        healthy: true,
        last_error: null,
        path_configured: false,
        sink_type: "memory",
      },
      capabilities: {
        degraded_count: 0,
        experimental_count: 2,
        healthy_count: 9,
        stable_count: 8,
        total_count: 10,
        unavailable_count: 1,
      },
      deployment_profile: "development",
      identity: {
        configured: false,
        header_principal_allowed: true,
        mode: "header_principal",
      },
      jobs: {
        ...operatorStatus().jobs,
        configured: false,
      },
      route_policies: {
        ...operatorStatus().route_policies,
        enforced: false,
      },
    }));

    expect(model.posture).toBe("blocked");
    expect(model.blockingCount).toBe(4);
    expect(model.warningCount).toBe(2);
    expect(model.actionLabel).toBe("Enable route policies");
    expect(model.items.find((item) => item.key === "profile")).toMatchObject({
      action: "Generate deployment profile",
      status: "warning",
      value: "development",
    });
    expect(model.items.find((item) => item.key === "audit")).toMatchObject({
      action: "Configure audit JSONL",
      status: "blocked",
      value: "memory",
    });
    expect(model.items.find((item) => item.key === "capabilities")).toMatchObject({
      action: "Resolve unavailable capability",
      status: "warning",
      value: "9/10 healthy",
    });
  });

  it("offers the action of the first check at the posture it reports, whatever the deployment lacks", () => {
    // `finalizeReadiness` has an action for a posture no check carries. The posture is always read off one of the checks.
    const { audit, identity, jobs, route_policies: routes } = operatorStatus();
    const lacking: Partial<StudioOperatorStatus>[] = [
      {},
      { deployment_profile: "development" },
      { identity: { ...identity, configured: false } },
      { audit: { ...audit, configured: false, healthy: false } },
      { jobs: { ...jobs, interrupted_count: 1 } },
      { route_policies: { ...routes, enforced: false } },
    ];
    const models = [
      buildStudioReadinessModel(null),
      ...lacking.flatMap((one) => lacking.map((other) => buildStudioReadinessModel(operatorStatus({ ...one, ...other })))),
    ];
    expect(new Set(models.map(({ posture }) => posture))).toEqual(new Set(["blocked", "ready", "warning"]));
    for (const { actionLabel, items, posture } of models) {
      expect(actionLabel).toBe(items.find(({ status }) => status === posture)?.action);
    }
  });

  it("handles unloaded operator status without inventing backend checks", () => {
    const model = buildStudioReadinessModel(null);

    expect(model.posture).toBe("warning");
    expect(model.items).toEqual([
      {
        action: "Refresh operator status",
        key: "profile",
        label: "Operator status",
        status: "warning",
        value: "not loaded",
      },
    ]);
  });

  /**
   * Plain values of the service's own shape: a worker that outlives its job, and a supervisor on another host, cannot be
   * brought about here. A job the service really interrupted is shown in AdminPanel.integration.test.tsx.
   */
  it.each([
    ["Review unfinished purges", { pending_purge_count: 1 }],
    ["Review interrupted jobs", { pending_purge_count: 1, interrupted_count: 1 }],
    ["Review timed-out jobs", { interrupted_count: 1, timed_out_count: 1 }],
    ["Verify jobs of unknown outcome", { timed_out_count: 1, unknown_count: 1 }],
    ["Stop workers left running", { unknown_count: 1, unreaped_workers: ["sj_0123456789abcdef"] }],
  ])("asks an operator to %s before anything less pressing", (action, open) => {
    const { jobs } = operatorStatus();
    expect(jobReviewAction(jobs)).toBeNull();
    expect(jobReviewAction({ ...jobs, failed_count: 3 })).toBeNull();
    expect(jobReviewAction({ ...jobs, ...open })).toBe(action);
    expect(buildStudioReadinessModel(operatorStatus({ jobs: { ...jobs, ...open } })).items.find(({ key }) => key === "jobs"))
      .toMatchObject({ action, status: "warning" });
  });

  it.each<[string, Partial<StudioOperatorStatus>, Record<string, string>]>([
    ["protected routes nobody audits", { route_policies: { ...operatorStatus().route_policies, protected_routes_audited: false } },
      { key: "routes", action: "Audit protected routes", status: "blocked", value: "audit incomplete" }],
    ["accounts beside a header anyone can send", { identity: { configured: true, header_principal_allowed: true, mode: "service_account" } },
      { key: "identity", action: "Disable header fallback", status: "warning", value: "service_account + header" }],
    ["another kind of identity", { identity: { configured: true, header_principal_allowed: false, mode: "header_principal" } },
      { key: "identity", action: "Bootstrap admin identity", status: "blocked", value: "header_principal" }],
    ["an audit file that cannot be written", { audit: { ...operatorStatus().audit, healthy: false, last_error: "append failed" } },
      { key: "audit", action: "Repair audit sink", status: "warning", value: "unhealthy" }],
    ["a healthy audit kept in memory", { audit: { ...operatorStatus().audit, sink_type: "memory" } },
      { key: "audit", action: "Repair audit sink", status: "warning", value: "memory" }],
    ["limits this host cannot hold", { resource_limits: { ...operatorStatus().resource_limits, eda_process_limits_supported: false } },
      { key: "resources", action: "Confirm host limit support", status: "warning", value: "host unsupported" }],
    ["jobs without an end", { resource_limits: { ...operatorStatus().resource_limits, job_default_timeout_seconds: 0 } },
      { key: "resources", action: "Set runtime ceilings", status: "blocked", value: "incomplete" }],
    ["tools without a limit of memory", { resource_limits: { ...operatorStatus().resource_limits, eda_process_memory_bytes: null } },
      { key: "resources", action: "Set runtime ceilings", status: "blocked", value: "incomplete" }],
    ["a capability that works only in part", { capabilities: { ...operatorStatus().capabilities, degraded_count: 1, healthy_count: 9 } },
      { key: "capabilities", action: "Review degraded capability", status: "warning", value: "9/10 healthy" }],
  ])("points an otherwise ready operator at %s", (_name, change, expected) => {
    const model = buildStudioReadinessModel(operatorStatus(change));

    expect(model.items.filter(({ status }) => status !== "ready")).toMatchObject([expected]);
    expect(model).toMatchObject({ actionLabel: expected.action, posture: expected.status, readyCount: 6 });
  });
});
