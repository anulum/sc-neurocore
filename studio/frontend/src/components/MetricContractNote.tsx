// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — says how an analysis was computed, and what it does not say

import type { MetricContract } from "../api/client";

/**
 * Say below an analysis's table how it was computed, what it rests on and what it does not say.
 *
 * @param props - The component's props.
 * @param props.contract - What the service states of the analysis.
 * @returns The section, in the service's own words.
 */
export default function MetricContractNote({ contract }: { contract: MetricContract }) {
  return (
    <section aria-label="How this was computed" style={{ maxWidth: "70ch", marginTop: 8, color: "var(--text-primary)", overflowWrap: "anywhere" }}>
      <h3 style={{ margin: "0 0 4px", fontSize: "var(--fs-body)" }}>How this was computed</h3>
      <p style={{ margin: 0 }}>{contract.definition}</p>
      {([["What it rests on", contract.applicability], ["What it does not say", contract.limitations]] as const).map(([title, statements]) => (
        <div key={title}>
          <h4 style={{ margin: "6px 0 2px", fontSize: "var(--fs-body)" }}>{title}</h4>
          <ul style={{ margin: 0, paddingLeft: 18 }}>{statements.map((statement) => <li key={statement}>{statement}</li>)}</ul>
        </div>
      ))}
    </section>
  );
}
