// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio model silicon capability strip

import { useEffect, useState } from "react";

import { fetchModelCapabilities, type ModelCapabilities } from "../api/client";
import { failureText } from "../failureText";
import { capabilityRows } from "../modelCapabilities";
import FailureNote from "./FailureNote";

/**
 * Which silicon operations this installation can run for the selected model.
 *
 * @param props - The selected model's name.
 * @returns The strip, nothing until the matrix has arrived, or why it did not.
 */
export default function ModelCapabilitiesStrip({ modelName }: { modelName: string }) {
  const [capabilities, setCapabilities] = useState<ModelCapabilities | null>(null);
  const [failure, setFailure] = useState<string | null>(null);

  useEffect(() => {
    let current = true;
    setCapabilities(null);
    setFailure(null);
    fetchModelCapabilities(modelName)
      .then((result) => { if (current) setCapabilities(result); })
      .catch((error: unknown) => { if (current) setFailure(failureText(error)); });
    return () => { current = false; };
  }, [modelName]);

  if (capabilities === null) {
    return <FailureNote what="The silicon operations for this model could not be loaded." reason={failure} />;
  }
  return (
    <ul
      aria-label="Silicon operations for this model"
      data-testid="model-capabilities"
      style={{ listStyle: "none", padding: 0, margin: "4px 0", fontSize: "var(--fs-meta)" }}
    >
      {capabilityRows(capabilities).map((row) => (
        <li key={row.label} style={{ color: row.enabled ? "var(--text-secondary)" : "var(--text-muted)" }}>
          <span aria-hidden="true">{row.enabled ? "✓" : "✗"}</span>{" "}
          <strong>{row.label}</strong>
          <span>{row.enabled ? " — " : " — not available: "}{row.detail}</span>
        </li>
      ))}
    </ul>
  );
}
