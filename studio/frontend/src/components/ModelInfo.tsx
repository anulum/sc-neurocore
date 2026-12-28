// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The selected model's contract, readiness and citation

import { useEffect, useState } from "react";
import { useStudioStore } from "../stores/studio";
import { formatCitation } from "../citation";
import CopyCitation from "./CopyCitation";
import EvidenceTierBadge, { DualAxisBadge } from "./EvidenceTierBadge";
import ModelCapabilitiesStrip from "./ModelCapabilities";
import { perfectBadge, verifiedTiers, verifiedTiersSource } from "../modelReadinessBadge";
import { runStepsText, stepMilliseconds } from "../studioRunSteps";
import { copyModelLinkInRuntime } from "../studioShareRuntime";

/** How long the page says what became of a link. */
const LINK_STATUS_MS = 2_000;

/**
 * The selected model's contract, readiness and citation.
 *
 * @returns The panel.
 */
export default function ModelInfo() {
  const { sourceMode, modelDetail, equations, odeParams, odeInit, dt, duration } = useStudioStore();
  const [linkStatus, setLinkStatus] = useState<{ model: string; text: string } | null>(null);
  // Each message stands for its own two seconds, also when the next one says the same.
  useEffect(() => {
    if (linkStatus === null) return undefined;
    const timer = window.setTimeout(() => { setLinkStatus(null); }, LINK_STATUS_MS);
    return () => { window.clearTimeout(timer); };
  }, [linkStatus]);
  const badge = perfectBadge(modelDetail?.readiness ?? undefined);

  const citation = modelDetail ? formatCitation(modelDetail.provenance, modelDetail.name) : "";

  const steps = runStepsText(duration, stepMilliseconds(dt, sourceMode === "model" ? modelDetail : null));

  if (sourceMode === "model" && modelDetail) {
    const prov = modelDetail.provenance;
    return (
      <div>
        <div style={{ fontSize: 12, color: "var(--text-secondary)", marginBottom: 4 }}>
          {modelDetail.docstring || modelDetail.name}
          <button
            type="button"
            onClick={() => {
              void copyModelLinkInRuntime(modelDetail.name).then((result) => {
                setLinkStatus({ model: modelDetail.name, text: result.ok ? "Model link copied" : result.message });
              });
            }}
            title="Copy a link that opens this model; it names the model only, not the run settings"
            style={{
              marginLeft: 6, fontSize: "var(--fs-meta)", padding: "1px 6px", cursor: "pointer",
              background: "transparent", color: "var(--text-muted)",
              border: "1px solid var(--control-border)", borderRadius: 3,
            }}
          >
            Copy link
          </button>
          {linkStatus?.model === modelDetail.name && (
            <span role="status" style={{ marginLeft: 6, fontSize: "var(--fs-meta)", color: "var(--text-muted)" }}>
              {linkStatus.text}
            </span>
          )}
        </div>
        <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginBottom: 4, alignItems: "center" }}>
          <DualAxisBadge
            science={{
              declared: modelDetail.science_label, verified: modelDetail.verified_science_label,
              tier: modelDetail.verified_science_tier,
            }}
            silicon={{
              declared: modelDetail.silicon_label, verified: modelDetail.verified_silicon_label,
              tier: modelDetail.verified_silicon_tier,
            }}
            full
          />
          <EvidenceTierBadge tier={modelDetail.tier} evidenceKind={modelDetail.evidence_kind} full />
          {modelDetail.family && (
            <span style={{ fontSize: "var(--fs-body)", color: "var(--accent)" }}>{modelDetail.family}</span>
          )}
          {modelDetail.maturity && (
            <span style={{
              fontSize: "var(--fs-meta)", padding: "0 4px", borderRadius: 2,
              background: "var(--bg-tertiary)", color: "var(--text-muted)", textTransform: "uppercase",
            }}>{modelDetail.maturity}</span>
          )}
          {verifiedTiers(modelDetail.readiness) && (
            <span
              data-testid="verified-tiers"
              title={verifiedTiersSource(modelDetail.readiness) ?? undefined}
              style={{ fontSize: "var(--fs-meta)", color: "var(--text-secondary)" }}
            >
              {verifiedTiers(modelDetail.readiness)}
            </span>
          )}
          {badge && (
            <span
              data-testid="perfect-badge"
              title={badge.title}
              style={{
                fontSize: "var(--fs-meta)", padding: "0 4px", borderRadius: 2, fontWeight: 700,
                background: badge.verified ? "var(--success)" : "var(--bg-tertiary)",
                color: badge.verified ? "var(--bg-primary)" : "var(--text-muted)",
              }}
            >
              {badge.label}
            </span>
          )}
        </div>
        {prov && (prov.doi || prov.authors.length > 0) && (
          <div style={{
            fontSize: "var(--fs-body)", color: "var(--text-secondary)", marginBottom: 4,
            padding: "3px 5px", background: "var(--bg-tertiary)", borderRadius: "var(--radius)",
          }}>
            <div>
              {prov.authors.join(", ")}
              {prov.year ? ` (${prov.year})` : ""}
            </div>
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center", marginTop: 2 }}>
              {prov.doi && (
                <a href={`https://doi.org/${prov.doi}`} target="_blank" rel="noreferrer"
                  title="Open the cited paper"
                  style={{ color: "var(--accent)", textDecoration: "none", fontFamily: "var(--font-mono)" }}>
                  doi:{prov.doi}
                </a>
              )}
              {citation && <CopyCitation key={citation} citation={citation} />}
            </div>
          </div>
        )}
        <ModelCapabilitiesStrip modelName={modelDetail.name} />
        <div className="model-info">
          <div className="info-item">
            <span className="info-label">vars:</span>
            <span className="info-value">
              {modelDetail.state_vars.map((s) => s.name).join(", ")}
            </span>
          </div>
          <div className="info-item">
            <span className="info-label">params:</span>
            <span className="info-value">{modelDetail.params.length}</span>
          </div>
          <div className="info-item">
            <span className="info-label">dt:</span>
            <span className="info-value">{modelDetail.dt}</span>
          </div>
          {modelDetail.source_dt !== null && modelDetail.source_dt !== modelDetail.dt && (
            <div className="info-item" title="The step in the description of the model; a run starts with the dt beside it">
              <span className="info-label">declared dt:</span>
              <span className="info-value">{modelDetail.source_dt}</span>
            </div>
          )}
          {modelDetail.params.filter((p) => p.source_default !== undefined && p.source_default !== p.default).map((p) => (
            <div key={p.name} className="info-item"
              title={`The value in the description of the model; a run starts with ${p.name} = ${String(p.default)}`}>
              <span className="info-label">declared {p.name}:</span>
              <span className="info-value">{p.source_default}</span>
            </div>
          ))}
          <div className="info-item" data-testid="model-validation-metric">
            <span className="info-label">validation:</span>
            <span className="info-value">{modelDetail.validation_metric}</span>
          </div>
          <div className="info-item" data-testid="model-integration-method">
            <span className="info-label">integrator:</span>
            <span className="info-value">{modelDetail.integration_method}</span>
          </div>
          <div className="info-item" data-testid="model-terminal-reason">
            <span className="info-label">terminal:</span>
            <span className="info-value">
              {modelDetail.terminal_silicon_tier || "none"} —{" "}
              {modelDetail.terminal_reason || "no terminal silicon target declared"}
            </span>
          </div>
          <div className="info-item">
            <span className="info-label">steps:</span>
            <span className="info-value">{steps}</span>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="model-info">
      <div className="info-item">
        <span className="info-label">eqs:</span>
        <span className="info-value">{equations.length}</span>
      </div>
      <div className="info-item">
        <span className="info-label">vars:</span>
        <span className="info-value">{Object.keys(odeInit).join(", ")}</span>
      </div>
      <div className="info-item">
        <span className="info-label">params:</span>
        <span className="info-value">{Object.keys(odeParams).length}</span>
      </div>
      <div className="info-item">
        <span className="info-label">steps:</span>
        <span className="info-value">{steps}</span>
      </div>
    </div>
  );
}
