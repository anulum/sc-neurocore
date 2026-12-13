// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Notebook command for the current experiment

import { useState } from "react";

/**
 * Offer the complete command even when the browser refuses clipboard writes.
 * The parent keys this control by experiment so late replies stay local.
 *
 * @param props - The notebook line returned alongside the generated script.
 * @returns A copy button and accessible feedback for the current attempt.
 */
export default function PythonOneLiner({ line }: { line: string }) {
  const [status, setStatus] = useState<"idle" | "copying" | "copied" | "manual">("idle");

  /** Handle both an unavailable clipboard and an asynchronous permission refusal. */
  async function copy() {
    setStatus("copying");
    try {
      await navigator.clipboard.writeText(line);
      setStatus("copied");
    } catch {
      setStatus("manual");
    }
  }

  return (
    <div>
      <button type="button" disabled={status === "copying"} style={{
        display: "block", width: "100%", textAlign: "left", border: 0,
        padding: "4px 16px", fontSize: "var(--fs-body)", fontFamily: "var(--font-mono)",
        background: "var(--bg-secondary)", borderBottom: "1px solid var(--border)",
        color: "var(--text-muted)", cursor: "pointer", overflow: "hidden", whiteSpace: "nowrap",
        textOverflow: "ellipsis",
      }} onClick={() => { void copy(); }}
        title="Copy to the clipboard" aria-label={`Copy the Python one-liner: ${line}`}>
        {line}
      </button>
      <div role="status">
        {status === "copied" && "Python one-liner copied"}
        {status === "manual" && "Clipboard unavailable. Copy the Python command below."}
      </div>
      {status === "manual" && (
        <textarea aria-label="Python one-liner for manual copying" readOnly value={line}
          rows={2} style={{ width: "100%", fontFamily: "var(--font-mono)" }} />
      )}
    </div>
  );
}
