// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — What this deployment can and cannot do, along the top of the Studio

import { publishedDocsUrl } from "../studioDocs";
import { useStudioStore } from "../stores/studio";
import { summarizeCapabilities } from "../capabilityShell";

/**
 * What this deployment can and cannot do, along the top of the Studio.
 *
 * @returns The strip.
 */
export default function CapabilityStrip() {
  const { capabilities, capabilitiesError, capabilitiesLoading } = useStudioStore();

  if (capabilitiesLoading) {
    return (
      <div className="capability-strip" title="Loading Studio capability registry">
        capabilities...
      </div>
    );
  }

  if (capabilitiesError) {
    return (
      <div className="capability-strip capability-strip-warning" title={capabilitiesError}>
        capability check failed
      </div>
    );
  }

  if (capabilities.length === 0) return null;

  const summary = summarizeCapabilities(capabilities);
  const degraded = capabilities.find((capability) => !capability.healthy);

  return (
    <details
      className={degraded ? "capability-strip capability-strip-warning" : "capability-strip"}
      title={degraded ? `${degraded.title}: ${degraded.message}` : "All registered capabilities are available"}
    >
      <summary>
        <span>{summary.headline}</span>
        {degraded && <span className="capability-strip-detail">{degraded.title}</span>}
      </summary>
      <div className="capability-menu">
        {capabilities.map((capability) => {
          const missing = capability.requirements.filter((requirement) => !requirement.available);
          return (
            <section key={capability.capability_id} className="capability-menu-row">
              <div className="capability-menu-title">
                <span>{capability.title}</span>
                <span className={`capability-badge capability-badge-${capability.status}`}>
                  {capability.status}
                </span>
              </div>
              <p>{capability.summary}</p>
              <div className="capability-menu-meta">
                <span>{capability.ui_placement}</span>
                <span>{capability.evidence.join(", ") || "no evidence"}</span>
                {capability.docs_path && (
                  <a href={publishedDocsUrl(capability.docs_path)} target="_blank" rel="noreferrer"
                    aria-label={`${capability.title} documentation (opens in a new tab)`}>docs</a>
                )}
              </div>
              {missing.length > 0 && (
                <ul className="capability-menu-requirements">
                  {missing.map((requirement) => (
                    <li key={requirement.name}>{requirement.name}: {requirement.detail}</li>
                  ))}
                </ul>
              )}
            </section>
          );
        })}
      </div>
    </details>
  );
}
