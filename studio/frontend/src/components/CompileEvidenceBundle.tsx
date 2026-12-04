// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Compiler evidence export and downloads

import type { CSSProperties } from "react";
import { compileEvidenceRequest } from "../compileEvidenceRequest";
import { useStudioStore } from "../stores/studio";
import EvidenceBundleArtifactList from "./EvidenceBundleArtifactList";

/**
 * Export and download the current compilation's evidence.
 *
 * @param props - Styling supplied by the surrounding compiler controls.
 * @param props.buttonStyle - Optional style for the export button.
 * @returns The export action and available downloads.
 */
export default function CompileEvidenceBundle({ buttonStyle }: { buttonStyle?: CSSProperties }) {
  const state = useStudioStore();
  const {
    compileEvidenceBundle, compileEvidenceBundleError,
    compileEvidenceBundleLoading, exportCompileEvidenceBundle,
    downloadEvidenceBundleArtifactForSurface, isSimulating,
  } = state;
  const request = compileEvidenceRequest(state);
  return <>
    <button type="button" style={buttonStyle}
      disabled={compileEvidenceBundleLoading || isSimulating || request === null}
      onClick={() => { void exportCompileEvidenceBundle(); }}>Export compile evidence bundle</button>
    {compileEvidenceBundle !== null && <span>bundle {compileEvidenceBundle.bundle_id}</span>}
    {compileEvidenceBundleError !== null && <span role="alert">{compileEvidenceBundleError}</span>}
    {compileEvidenceBundle !== null && <EvidenceBundleArtifactList
      ariaLabel="Compile evidence bundle artifacts" artifacts={compileEvidenceBundle.artifacts}
      downloadLabelPrefix="Download compile evidence artifact" loading={compileEvidenceBundleLoading}
      onDownloadArtifact={(relativePath) => {
        void downloadEvidenceBundleArtifactForSurface("compile", relativePath);
      }} />}
  </>;
}
