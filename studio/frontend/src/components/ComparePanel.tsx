// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Source/config provenance header

import { useState } from "react";
import { Btn } from "../appChrome";
import { useStudioStore } from "../stores/studio";

/**
 * Pick a second model and run it beside the current one.
 *
 * @returns The panel.
 */
export default function ComparePanel() {
  const {
    activeTab, models, selectedModelName, duration, current, protocol, frequencyHz, runCompare, isSimulating,
  } = useStudioStore();
  const [selection, setCompareModel] = useState("");

  if (activeTab !== "trace" && activeTab !== "compare") return null;

  const available = models.filter((m) => m.name !== selectedModelName);

  // A catalogue refresh or a new primary model can remove the selected option.
  const compareModel = available.some((m) => m.name === selection) ? selection : "";

  /** Run the chosen model on the current experiment. */
  function handleCompare() {
    void runCompare({
      model_name: compareModel,
      params: {},
      duration,
      current,
      protocol,
      frequency_hz: frequencyHz,
    });
  }

  return (
    <div className="panel-section">
      <h2 className="panel-header">A/B compare</h2>
      <div style={{ display: "flex", gap: 4, alignItems: "center" }}>
        <select
          aria-label="Model B"
          value={compareModel}
          onChange={(e) => { setCompareModel(e.target.value); }}
          style={{ flex: 1, fontSize: "var(--fs-body)", padding: "2px 4px" }}
        >
          <option value="">Select model B...</option>
          {available.map((m) => (
            <option key={m.name} value={m.name}>{m.name}</option>
          ))}
        </select>
        <Btn
          label="Run A/B"
          onClick={handleCompare}
          disabled={!compareModel || isSimulating}
          outline
          title={`Run model B beside ${selectedModelName} on the same drive`}
        />
      </div>
    </div>
  );
}
