// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Source/config provenance header

// @vitest-environment happy-dom

import { renderToStaticMarkup } from "react-dom/server";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { describe, expect, it, vi } from "vitest";

import { useStudioStore } from "../stores/studio";

import {
  TrainingCheckpointControls,
  TrainingEvidenceStrip,
  TrainingJobPicker,
  TrainingWeightAttachStrip,
  TrainingWeightLiveAttachStrip,
  TrainingWeightMaterializationStrip,
  TrainingWeightRestorePlanStrip,
} from "./TrainingMonitor";
import TrainingMonitor from "./TrainingMonitor";

describe("TrainingMonitor", () => {
  it("keeps an uncertain retained run active and does not offer a new Train action", async () => {
    const original = useStudioStore.getState();
    const host = document.createElement("div");
    const root = createRoot(host);
    vi.stubGlobal("fetch", vi.fn(async () => new Response("[]", {
      headers: { "content-type": "application/json" },
    })));
    try {
      await act(async () => { root.render(<TrainingMonitor />); });
      await act(async () => {
        useStudioStore.setState({
          trainingJobId: "sj_uncertain",
          trainingStatus: "unknown",
          trainingEpochs: [],
          trainingJobs: [{ job_id: "sj_uncertain", status: "unknown", config: null }],
          trainingObservedConfig: null,
        });
      });
      const html = host.innerHTML;

      expect(html).toContain("Run status is uncertain; refresh runs to reconnect");
      expect(html).toContain("config not recorded");
      expect(html).toContain("Refresh to confirm the run before stopping");
      expect(html).toContain("disabled=\"\" title=\"Refresh to confirm the run before stopping\"");
      expect(html).not.toContain(">Train</button>");
    } finally {
      await act(async () => { root.unmount(); });
      useStudioStore.setState(original, true);
      vi.unstubAllGlobals();
    }
  });

  it("words the run's state as one status, so a start and a stop are each announced once", async () => {
    const original = useStudioStore.getState();
    const host = document.createElement("div");
    const root = createRoot(host);
    vi.stubGlobal("fetch", vi.fn(async () => new Response("[]", {
      headers: { "content-type": "application/json" },
    })));
    /**
     * Return the texts of the monitor's status regions that name the run's state.
     *
     * @returns Each such region's text.
     */
    const stateRegions = (): string[] => [...host.querySelectorAll('[role="status"]')]
      .map((region) => region.textContent)
      .filter((text) => text.startsWith("Training "));
    try {
      await act(async () => { root.render(<TrainingMonitor />); });
      await act(async () => {
        useStudioStore.setState({ trainingJobId: null, trainingStatus: "idle", trainingEpochs: [], trainingJobs: [] });
      });
      expect(stateRegions()).toEqual(["Training idle"]);
      await act(async () => { useStudioStore.setState({ trainingJobId: "sj_run", trainingStatus: "running" }); });
      expect(stateRegions()).toEqual(["Training running"]);
      await act(async () => { useStudioStore.setState({ trainingStatus: "cancelled" }); });
      expect(stateRegions()).toEqual(["Training cancelled"]);
      // The word "Training" is spoken only; the badge still shows the bare state.
      const hidden = host.querySelector('[role="status"] .visually-hidden');
      expect(hidden?.textContent).toBe("Training ");
    } finally {
      await act(async () => { root.unmount(); });
      useStudioStore.setState(original, true);
      vi.unstubAllGlobals();
    }
  });

  it("shows retained runs and labels a legacy row without recorded config", () => {
    const html = renderToStaticMarkup(
      <TrainingJobPicker
        jobs={[{ job_id: "sj_old", status: "interrupted", config: null }]}
        selectedJobId="sj_old"
        loading={false}
        error={null}
        onSelect={() => undefined}
        onRefresh={() => undefined}
      />,
    );

    expect(html).toContain("Retained run");
    expect(html).toContain("sj_old");
    expect(html).toContain("config not recorded");
    expect(html).toContain("Refresh runs");
  });

  it("renders path-free training evidence metadata for submitted jobs", () => {
    const html = renderToStaticMarkup(
      <TrainingEvidenceStrip
        evidence={{
          actionKind: "studio.training.run",
          classification: "training",
          configSummary: "synthetic, 4 epochs, superspike, 16 steps",
          evidenceArtifact: "training/evidence.json",
          jobId: "sj_training",
          latestEpoch: "2",
          replayRoute: "POST /api/training/start",
          status: "completed",
          statusArtifact: "training/status.json",
        }}
      />,
    );

    expect(html).toContain("Evidence");
    expect(html).toContain("training");
    expect(html).toContain("studio.training.run");
    expect(html).toContain("sj_training");
    expect(html).toContain("POST /api/training/start");
    expect(html).toContain("training/status.json / training/evidence.json");
    expect(html).toContain("synthetic, 4 epochs, superspike, 16 steps");
    expect(html).toContain("Epoch");
    expect(html).toContain(">2<");
  });

  it("renders checkpoint controls with export disabled until a job exists", () => {
    const html = renderToStaticMarkup(
      <TrainingCheckpointControls
        canExport={false}
        onExport={() => undefined}
        onImportText={() => undefined}
      />,
    );

    expect(html).toContain("Export checkpoint");
    expect(html).toContain("Import checkpoint");
    expect(html).toContain("disabled");
    expect(html).toContain("Import training checkpoint file");
  });

  it("renders checkpoint weight restore plan metadata", () => {
    const html = renderToStaticMarkup(
      <TrainingWeightRestorePlanStrip
        onExportVerification={() => undefined}
        onVerify={() => undefined}
        restorePlan={{
          architecture: "64->128->10",
          artifact_route_template: "/api/studio/jobs/{job_id}/artifacts/{artifact_path}",
          config_sha256: "2".repeat(64),
          format: "torch_state_dict",
          framework: "pytorch",
          loader_policy: "download_from_authenticated_artifact_route_and_verify_sha256",
          metadata_artifact: {
            relative_path: "training/model_state.json",
            sha256: "b".repeat(64),
            size_bytes: 512,
          },
          parameter_count: 9610,
          restore_ready: true,
          schema_version: "studio.training.weight-restore-plan.v1",
          source_job_id: "sj_training",
          source_status: "completed",
          weights_artifact: {
            relative_path: "training/model_state.pt",
            sha256: "a".repeat(64),
            size_bytes: 4096,
          },
        }}
        verification={{
          actual_sha256: "c".repeat(64),
          expected_sha256: "a".repeat(64),
          relative_path: "training/model_state.pt",
          size_bytes: 4096,
          source_job_id: "sj_training",
          status: "verified",
          verified_at_utc: "2026-06-20T12:00:00.000Z",
        }}
      />,
    );

    expect(html).toContain("studio.training.weight-restore-plan.v1");
    expect(html).toContain("sj_training");
    expect(html).toContain("completed");
    expect(html).toContain("download_from_authenticated_artifact_route_and_verify_sha256");
    expect(html).toContain("/api/studio/jobs/{job_id}/artifacts/{artifact_path}");
    expect(html).toContain("training/model_state.pt #aaaaaaaaaaaa");
    expect(html).toContain("training/model_state.json #bbbbbbbbbbbb");
    expect(html).toContain("Verified");
    expect(html).toContain("cccccccccccc");
    expect(html).toContain("Verify weights");
    expect(html).toContain("Export verification");
    expect(html).toContain(">9610<");
  });

  it("renders verification export disabled before artifact verification", () => {
    const html = renderToStaticMarkup(
      <TrainingWeightRestorePlanStrip
        onExportVerification={() => undefined}
        restorePlan={{
          architecture: "64->128->10",
          artifact_route_template: "/api/studio/jobs/{job_id}/artifacts/{artifact_path}",
          config_sha256: "2".repeat(64),
          format: "torch_state_dict",
          framework: "pytorch",
          loader_policy: "download_from_authenticated_artifact_route_and_verify_sha256",
          metadata_artifact: {
            relative_path: "training/model_state.json",
            sha256: "b".repeat(64),
            size_bytes: 512,
          },
          parameter_count: 9610,
          restore_ready: true,
          schema_version: "studio.training.weight-restore-plan.v1",
          source_job_id: "sj_training",
          source_status: "completed",
          weights_artifact: {
            relative_path: "training/model_state.pt",
            sha256: "a".repeat(64),
            size_bytes: 4096,
          },
        }}
      />,
    );

    expect(html).toContain("pending");
    expect(html).toContain("Export verification");
    expect(html).toContain("disabled");
  });

  it("renders nothing when no weight materialization is present", () => {
    const html = renderToStaticMarkup(
      <TrainingWeightMaterializationStrip materialization={null} />,
    );

    expect(html).toBe("");
  });

  it("renders path-free server weight materialization evidence", () => {
    const html = renderToStaticMarkup(
      <TrainingWeightMaterializationStrip
        materialization={{
          artifacts: [
            { relative_path: "training/weight-restore.json", sha256: "f".repeat(64), size_bytes: 256 },
          ],
          evidence_classification: "training",
          job_id: "sj_restore",
          materialization: {
            architecture: "64->128->10",
            config_sha256: "7".repeat(64),
            format: "torch_state_dict",
            framework: "pytorch",
            loaded_key_count: 6,
            metadata_sha256: "8".repeat(64),
            parameter_count: 9610,
            schema_version: "studio.training.weight-materialization.v1",
            source_job_id: "sj_training",
            weights_sha256: "9".repeat(64),
          },
          schema_version: "studio.training.weight-restore.v1",
          source_job_id: "sj_training",
          source_status: "completed",
          status: "completed",
        }}
      />,
    );

    expect(html).toContain("studio.training.weight-restore.v1");
    expect(html).toContain("training");
    expect(html).toContain("sj_restore");
    expect(html).toContain("sj_training");
    expect(html).toContain("Loaded keys");
    expect(html).toContain(">6<");
    expect(html).toContain("999999999999");
    expect(html).toContain("888888888888");
  });

  it("renders nothing when no weight attach result is present", () => {
    const html = renderToStaticMarkup(<TrainingWeightAttachStrip attach={null} />);

    expect(html).toBe("");
  });

  it.each([[undefined, "warm start"], ["warm_start", "warm start"], ["exact_resume", "exact resume"]] as const)("names the way of path-free attach metadata (%s)", (mode, way) => {
    const html = renderToStaticMarkup(
      <TrainingWeightAttachStrip
        attach={{
          architecture_fingerprint: "c".repeat(64),
          job_id: "sj_attach",
          source_job_id: "sj_training",
          status: "running",
          ...(mode !== undefined && { mode }),
        }}
      />,
    );

    expect(html).toContain(`>${way}<`);
    expect(html).toContain("sj_attach");
    expect(html).toContain("sj_training");
    // The run has gone on since it was started; its state stands at the top of the view.
    expect(html).not.toContain("running");
    expect(html).toContain("cccccccccccc");
  });

  it("keeps an empty region while no weights were given to the run", () => {
    const html = renderToStaticMarkup(<TrainingWeightLiveAttachStrip liveAttach={null} outcome={null} ended={false} />);

    expect(html).toBe('<div role="status"></div>');
  });

  it("renders path-free live attach request metadata", () => {
    const html = renderToStaticMarkup(
      <TrainingWeightLiveAttachStrip
        liveAttach={{
          architecture_fingerprint: "d".repeat(64),
          source_job_id: "sj_source",
          status: "attach_requested",
          target_job_id: "sj_running",
        }}
        outcome={null}
        ended={false}
      />,
    );

    expect(html).toContain("Live attach");
    expect(html).toContain("requested for the run&#x27;s next epoch");
    expect(html).not.toContain("attach_requested");
    expect(html).toContain("sj_running");
    expect(html).toContain("sj_source");
    expect(html).toContain("dddddddddddd");
  });
});
