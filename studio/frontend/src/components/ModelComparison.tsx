// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Table that sets several models side by side

import { useMemo, useState } from "react";
import { useStudioStore } from "../stores/studio";
import { buildComparisonRows, toggledComparison } from "../modelComparison";
import { modelLabel, shortModelLabels } from "../modelShortName";

/** How many models the side-by-side table holds. */
export const SIDE_BY_SIDE_LIMIT = 4;

/**
 * Choose which models the comparison view draws.
 *
 * It begins with the open model and follows it; the reader's first choice adds
 * to that model or takes it away, and from then on the table is the reader's.
 *
 * The heading and the group are named for this panel: its checkboxes carry
 * the same model names as the multi-model picker's, and without a group name
 * a screen reader heard two identical lists. A fifth model is refused visibly
 * (the other boxes are disabled) rather than by ignoring the click.
 *
 * @returns The panel.
 */
export default function ModelComparison() {
  const { models, selectedModelName } = useStudioStore();
  /** What the reader chose, or `null` while the table still follows the open model. */
  const [picked, setPicked] = useState<readonly string[] | null>(null);
  const labels = useMemo(() => shortModelLabels(models.map((m) => m.name)), [models]);
  const SHORT = (name: string) => modelLabel(labels, name);

  const followed = useMemo(() => (selectedModelName ? [selectedModelName] : []), [selectedModelName]);
  const selection = picked ?? followed;
  const chosen = useMemo(
    () => selection.map((n) => models.find((m) => m.name === n)).filter((m) => m !== undefined),
    [selection, models],
  );
  const unavailable = selection.filter((name) => !labels.has(name));
  const rows = useMemo(() => buildComparisonRows(chosen), [chosen]);

  /**
   * Add or remove one model from the comparison.
   *
   * @param name - The model to toggle.
   */
  function toggle(name: string) {
    // Keep a restored name while the catalogue loads. Once the reader chooses,
    // only models with a column can occupy a place in the next comparison.
    setPicked((held) => {
      const available = (held ?? followed).filter((item) => labels.has(item));
      return toggledComparison(available, name, SIDE_BY_SIDE_LIMIT);
    });
  }

  const full = chosen.length >= SIDE_BY_SIDE_LIMIT;
  return (
    <div className="panel-section">
      <h2 className="panel-header">Side-by-side ({chosen.length} of {SIDE_BY_SIDE_LIMIT})</h2>
      {models.length > 0 && unavailable.length > 0 && (
        <p role="status" style={{ overflowWrap: "anywhere" }}>
          The catalogue does not include {unavailable.map(SHORT).join(", ")}.
        </p>
      )}
      <div role="group" aria-label="Models to compare side by side"
        style={{ maxHeight: 110, overflowY: "auto", marginBottom: 4 }}>
        {models.map((m) => {
          const checked = selection.includes(m.name);
          return (
            <label className="pointer-target-row" key={m.name} style={{
              display: "flex", alignItems: "center", gap: 6, fontSize: "var(--fs-body)",
              fontFamily: "var(--font-mono)", padding: "0 4px",
              cursor: !checked && full ? "not-allowed" : "pointer",
              color: checked ? "var(--accent)" : "var(--text-muted)",
            }}>
              <input type="checkbox" checked={checked} disabled={!checked && full}
                onChange={() => { toggle(m.name); }} style={{ width: 11, height: 11 }} />
              {SHORT(m.name)}
            </label>
          );
        })}
      </div>
      {chosen.length > 0 && (
        <div style={{ overflowX: "auto" }}>
          <table style={{ borderCollapse: "collapse", fontSize: "var(--fs-meta)", width: "100%" }}>
            <thead>
              <tr>
                <th style={{ textAlign: "left", color: "var(--text-muted)", padding: "1px 4px" }} />
                {chosen.map((m) => (
                  <th key={m.name} style={{
                    textAlign: "left", padding: "1px 4px", color: "var(--accent)",
                    fontFamily: "var(--font-mono)", whiteSpace: "nowrap",
                  }}>{SHORT(m.name)}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.label}>
                  <td style={{ color: "var(--text-muted)", padding: "1px 4px", whiteSpace: "nowrap" }}>
                    {row.label}
                  </td>
                  {row.values.map((v, i) => (
                    <td key={i} style={{
                      padding: "1px 4px", color: "var(--text-secondary)",
                      fontFamily: "var(--font-mono)", whiteSpace: "nowrap",
                    }}>{v}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
