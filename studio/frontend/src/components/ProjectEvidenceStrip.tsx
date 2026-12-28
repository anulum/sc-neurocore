// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Evidence of a saved project and its export

import type { StudioJobArtifact } from "../api/client";
import type { ProjectEvidenceModel } from "../projectEvidence";
import EvidenceBundleArtifactList from "./EvidenceBundleArtifactList";
import EvidenceSummaryStrip from "./EvidenceSummaryStrip";

/** The workspace whose evidence can be exported, and how to export it. */
export interface ProjectEvidenceStripProps {
  artifacts: StudioJobArtifact[];
  evidence: ProjectEvidenceModel;
  exportBundleId: string | null;
  exportError: string | null;
  exportJobId: string | null;
  loading: boolean;
  onDownloadArtifact: (relativePath: string) => void;
  onExportBundle: () => void;
}

/**
 * Export a saved workspace's evidence bundle.
 *
 * @param props - The workspace and the export action.
 * @returns The strip.
 */
export default function ProjectEvidenceStrip({
  artifacts,
  evidence,
  exportBundleId,
  exportError,
  exportJobId,
  loading,
  onDownloadArtifact,
  onExportBundle,
}: ProjectEvidenceStripProps) {
  return (
    <div id="project-evidence" role="group" aria-label="Project evidence" tabIndex={-1}>
      <EvidenceSummaryStrip
        variant="panel"
        items={[
          { label: "class", value: evidence.classification },
          { label: "name", value: evidence.name },
          { label: "state sha", value: evidence.stateDigest },
          { label: "project sha", value: evidence.projectDigest },
          { label: "schema", value: evidence.schemaVersion },
        ]}
      />
      <div style={{ display: "flex", gap: 4, marginTop: 4, alignItems: "center", flexWrap: "wrap" }}>
        <button
          aria-label={`Export ${evidence.name} project evidence bundle`}
          disabled={loading}
          onClick={onExportBundle}
          style={{
            fontSize: "var(--fs-body)",
            padding: "2px 6px",
            background: "var(--bg-tertiary)",
            color: "var(--text-secondary)",
            border: "1px solid var(--control-border)",
            borderRadius: 3,
            cursor: loading ? "wait" : "pointer",
          }}
          type="button"
        >
          Bundle
        </button>
        {exportBundleId !== null && (
          <span style={{ color: "var(--text-muted)", fontFamily: "var(--font-mono)", fontSize: "var(--fs-meta)" }}>
            {exportBundleId}
          </span>
        )}
        {exportJobId !== null && (
          <span style={{ color: "var(--text-muted)", fontFamily: "var(--font-mono)", fontSize: "var(--fs-meta)" }}>
            {exportJobId}
          </span>
        )}
        {exportError !== null && (
          <span role="alert" style={{ color: "#ff5252", fontSize: "var(--fs-meta)" }}>{exportError}</span>
        )}
      </div>
      <EvidenceBundleArtifactList
        ariaLabel="Project evidence bundle artefacts"
        artifacts={artifacts}
        downloadLabelPrefix="Download project evidence artefact"
        loading={loading}
        onDownloadArtifact={onDownloadArtifact}
      />
    </div>
  );
}
