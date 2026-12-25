// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the citation of a model, to be copied

import { useClipboardCopy } from "../useClipboardCopy";

/**
 * Copy how a model is cited; where the browser does not allow it, show the citation to be copied by hand.
 *
 * @param props - The citation. The parent keys this control by it.
 * @returns The button, and what became of the last attempt.
 */
export default function CopyCitation({ citation }: { citation: string }) {
  const { status, copy } = useClipboardCopy(citation);
  return (
    <>
      <button type="button" onClick={() => { void copy(); }} title={citation}
        style={{
          fontSize: "var(--fs-meta)", padding: "0 5px", cursor: "pointer",
          background: "var(--bg-secondary)", color: "var(--text-secondary)",
          border: "1px solid var(--control-border)", borderRadius: "var(--radius)",
        }}>
        ⧉ How to cite
      </button>
      <span role="status" style={{ fontSize: "var(--fs-meta)" }}>
        {status === "copied" && "Citation copied"}
        {status === "manual" && "Clipboard unavailable. Copy the citation below."}
      </span>
      {status === "manual" && (
        <textarea aria-label="Citation for manual copying" readOnly value={citation} rows={3}
          style={{ flexBasis: "100%", fontSize: "var(--fs-meta)" }} />
      )}
    </>
  );
}
