// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio evidence bundle helper tests
import { describe, expect, it } from "vitest";
import { createHash } from "node:crypto";

import type { StudioEvidenceBundleResponse } from "./api/client";
import {
  adminEvidenceBundleCreatedState,
  adminEvidenceBundleFailureState,
  adminEvidenceBundleLoadingState,
  evidenceArtefactName,
  evidenceBundleArtifactDownloadPlan,
  evidenceBundleArtifactDownloadFailureState,
  evidenceBundleArtifactDownloadStartState,
  evidenceBundleArtifactUnavailableState,
  evidenceBundleDownloadSelection,
  evidenceBundleSurfaceKeys,
  synthesisJobIdFromReceipt,
  scopedEvidenceBundleCreatedState,
  scopedEvidenceBundleFailureState,
  scopedEvidenceBundleLoadingState,
  selectEvidenceBundleForSurface,
} from "./evidenceBundles";

const bundle: StudioEvidenceBundleResponse = {
  artifact_paths: ["evidence/manifest.json"],
  artifacts: [{ relative_path: "evidence/manifest.json", size_bytes: 8,
    sha256: createHash("sha256").update("manifest").digest("hex") }],
  bundle_id: "seb_project",
  job_id: "sj_bundle",
  manifest: {},
  schema_version: "studio.evidence-bundle.v1",
  summary: {
    artifact_path_count: 1,
    entry_count: 1,
    entry_type_counts: { manifest: 1 },
    evidence_classification_counts: {},
    source_job_count: 0,
    source_job_kind_counts: {},
    source_job_owner_counts: {},
  },
};

describe("evidence bundle surface helpers", () => {
  it("maps scoped surfaces to store keys", () => {
    expect(evidenceBundleSurfaceKeys("project")).toEqual({
      bundle: "projectEvidenceBundle",
      error: "projectEvidenceBundleError",
      loading: "projectEvidenceBundleLoading",
    });
    expect(evidenceBundleSurfaceKeys("compile")).toEqual({
      bundle: "compileEvidenceBundle",
      error: "compileEvidenceBundleError",
      loading: "compileEvidenceBundleLoading",
    });
    expect(evidenceBundleSurfaceKeys("synthesis")).toEqual({
      bundle: "synthesisEvidenceBundle",
      error: "synthesisEvidenceBundleError",
      loading: "synthesisEvidenceBundleLoading",
    });
  });

  it("selects the evidence bundle for a scoped surface", () => {
    expect(selectEvidenceBundleForSurface("project", {
      compileEvidenceBundle: null,
      projectEvidenceBundle: bundle,
      synthesisEvidenceBundle: null,
    })).toBe(bundle);
  });

  it("selects the admin evidence bundle download slot", () => {
    expect(evidenceBundleDownloadSelection("admin", {
      compileEvidenceBundle: null,
      evidenceBundle: bundle,
      projectEvidenceBundle: null,
      synthesisEvidenceBundle: null,
    })).toEqual({
      bundle,
      error: "evidenceBundleError",
    });
  });

  it("selects scoped evidence bundle download slots", () => {
    expect(evidenceBundleDownloadSelection("compile", {
      compileEvidenceBundle: bundle,
      evidenceBundle: null,
      projectEvidenceBundle: null,
      synthesisEvidenceBundle: null,
    })).toEqual({
      bundle,
      error: "compileEvidenceBundleError",
    });
  });

  it("accepts only an exact receipt with one valid requested artifact", () => {
    const artifact = { relative_path: "synthesis/result.json", sha256: "a".repeat(64), size_bytes: 1 };
    const receipt = { schema_version: "studio.job-receipt.v1", job_id: "sj_exact",
      status: "completed", kind: "synthesis", artifacts: [artifact] };
    expect(synthesisJobIdFromReceipt(receipt, artifact.relative_path)).toBe("sj_exact");
    expect(synthesisJobIdFromReceipt(receipt, "synthesis/terminal-result.json")).toBeNull();
    const invalid: unknown[] = [null, undefined, {}, [], { ...receipt, schema_version: "other" },
      { ...receipt, status: "running" }, { ...receipt, kind: "compiler" },
      { ...receipt, job_id: "../other" }, { ...receipt, artifacts: [] },
      { ...receipt, artifacts: [artifact, artifact] }, { ...receipt, artifacts: null },
      { ...receipt, artifacts: [null] }, { ...receipt, artifacts: [{ ...artifact, sha256: "wrong" }] },
      { ...receipt, artifacts: [{ ...artifact, size_bytes: -1 }] },
      { ...receipt, artifacts: [{ ...artifact, size_bytes: 1.5 }] },
      { ...receipt, artifacts: [{ ...artifact, size_bytes: Number.POSITIVE_INFINITY }] }];
    for (const value of invalid) expect(synthesisJobIdFromReceipt(value, artifact.relative_path)).toBeNull();
  });

  it("builds admin evidence bundle state patches", () => {

    expect(adminEvidenceBundleLoadingState()).toEqual({
      evidenceBundleError: null,
      evidenceBundleLoading: true,
    });
    expect(adminEvidenceBundleCreatedState(bundle)).toEqual({
      evidenceBundle: bundle,
      evidenceBundleError: null,
      evidenceBundleLoading: false,
    });
    expect(adminEvidenceBundleFailureState(new Error("bundle failed"))).toEqual({
      evidenceBundleError: "bundle failed",
      evidenceBundleLoading: false,
    });
  });

  it("builds scoped evidence bundle state patches", () => {

    expect(scopedEvidenceBundleLoadingState("project")).toEqual({
      projectEvidenceBundleError: null,
      projectEvidenceBundleLoading: true,
    });
    expect(scopedEvidenceBundleCreatedState("project", bundle)).toEqual({
      projectEvidenceBundle: bundle,
      projectEvidenceBundleError: null,
      projectEvidenceBundleLoading: false,
    });
    expect(scopedEvidenceBundleFailureState("compile", "bad")).toEqual({
      compileEvidenceBundleError: "Evidence bundle export failed",
      compileEvidenceBundleLoading: false,
    });
  });

  it("builds evidence artifact download error state patches", () => {
    expect(evidenceBundleArtifactUnavailableState("admin")).toEqual({
      evidenceBundleError: "No evidence bundle is available for artefact download.",
    });
    expect(evidenceBundleArtifactDownloadStartState("synthesis")).toEqual({
      synthesisEvidenceBundleError: null,
    });
    expect(
      evidenceBundleArtifactDownloadFailureState("compile", new Error("missing artifact")),
    ).toEqual({ compileEvidenceBundleError: "missing artifact" });
  });

  it("plans an evidence artifact download with scoped state patches", async () => {
    const plan = evidenceBundleArtifactDownloadPlan(
      "project",
      "evidence/manifest.json",
      {
        compileEvidenceBundle: null,
        evidenceBundle: null,
        projectEvidenceBundle: bundle,
        synthesisEvidenceBundle: null,
      },
    );

    expect(plan.available).toBe(true);
    if (!plan.available) {
      throw new Error("expected available evidence bundle artifact plan");
    }

    const downloads: { payload: Blob; name: string }[] = [];
    const payload = new Blob(["manifest"], { type: "application/json" });
    await plan.writePayload(payload, (downloadedPayload, name) => {
      downloads.push({ payload: downloadedPayload, name });
    });

    expect(plan.jobId).toBe("sj_bundle");
    expect(plan.relativePath).toBe("evidence/manifest.json");
    expect(plan.startState).toEqual({ projectEvidenceBundleError: null });
    expect(plan.failureState(new Error("download failed"))).toEqual({
      projectEvidenceBundleError: "download failed",
    });
    expect(downloads).toEqual([{ payload, name: "manifest.json" }]);
  });

  it("saves files that share a name under names that say whose they are, and every other file under its own", () => {
    const paths = [
      "evidence/project.json",
      ...["sj_ice40", "sj_ecp5", "sj_gowin"].flatMap((job) => [
        `evidence/jobs/${job}/record.json`, `evidence/jobs/${job}/artifacts/synthesis/result.json`,
      ]),
      "evidence/jobs/sj_ice40/artifacts/synthesis/ice40.json", "evidence/jobs/sj_ecp5/artifacts/synthesis/ecp5.json",
      "evidence/jobs/sj_gowin/artifacts/netlist/Project.json", "evidence/manifest.json",
    ];
    const names = paths.map((path) => evidenceArtefactName(path, [null, ...paths, 7]));
    expect(names).toEqual([
      "project.json",
      "sj_ice40.record.json", "sj_ice40.artifacts.synthesis.result.json",
      "sj_ecp5.record.json", "sj_ecp5.artifacts.synthesis.result.json",
      "sj_gowin.record.json", "sj_gowin.artifacts.synthesis.result.json",
      "ice40.json", "ecp5.json", "sj_gowin.artifacts.netlist.Project.json", "manifest.json",
    ]);
    expect(new Set(names.map((name) => name.toLowerCase())).size).toBe(paths.length);
  });

  it("plans an unavailable evidence artifact download without a bundle", () => {
    const plan = evidenceBundleArtifactDownloadPlan(
      "admin",
      "evidence/jobs/sj_bundle/artifacts/manifest.json",
      {
        compileEvidenceBundle: null,
        evidenceBundle: null,
        projectEvidenceBundle: null,
        synthesisEvidenceBundle: null,
      },
    );

    expect(plan).toEqual({
      available: false,
      statePatch: {
        evidenceBundleError: "No evidence bundle is available for artefact download.",
      },
    });
  });

  it("refuses paths not declared in the bundle", () => {
    const plan = evidenceBundleArtifactDownloadPlan("admin", "evidence/not-declared.json", {
      evidenceBundle: bundle, projectEvidenceBundle: null, compileEvidenceBundle: null, synthesisEvidenceBundle: null,
    });
    expect(plan.available).toBe(false);
  });

  it("refuses a file of a bundle that came without its list of files", () => {
    // Such a bundle is one that an older Studio had saved; the page takes it as it was read.
    const unlisted = JSON.parse(JSON.stringify({ ...bundle, artifacts: null })) as typeof bundle;
    expect(unlisted.artifact_paths).toEqual(bundle.artifact_paths);
    expect(evidenceBundleArtifactDownloadPlan("admin", bundle.artifact_paths[0] ?? "", {
      evidenceBundle: unlisted, projectEvidenceBundle: null, compileEvidenceBundle: null, synthesisEvidenceBundle: null,
    })).toMatchObject({ available: false });
  });

  it("refuses ambiguous or malformed artifact metadata before fetching", () => {
    const artifact = bundle.artifacts[0];
    if (!artifact) throw new Error("Missing declared test artifact");
    for (const artifacts of [[artifact, artifact], [{ ...artifact, sha256: "wrong" }],
      [{ ...artifact, size_bytes: -1 }], [{ ...artifact, size_bytes: 1.5 }]]) {
      expect(evidenceBundleArtifactDownloadPlan("admin", artifact.relative_path, {
        evidenceBundle: { ...bundle, artifacts }, projectEvidenceBundle: null,
        compileEvidenceBundle: null, synthesisEvidenceBundle: null,
      }).available).toBe(false);
    }
  });
});
