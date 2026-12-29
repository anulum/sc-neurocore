// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Fixed-point arithmetic in the first compiled transition

import type { HardwareNumericContract, HardwareOperand } from "../api/functionAccuracy";

const verdict = {
  proven_fit: "No overflow in this step",
  possible_loss: "Possible overflow",
  witnessed_loss: "Overflow at reset",
  unknown: "Check incomplete",
};

/**
 * Display conversion losses next to the generated RTL, separately from function errors.
 *
 * @param props - The numeric contract returned with the current circuit.
 * @returns A disclosure for the first step, omitted when there is no analysis.
 */
export default function ArithmeticLoss({ contract }: { contract: HardwareNumericContract | null }) {
  const report = contract?.arithmetic_analysis;
  if (!report) return null;
  const changed = contract.quantities?.filter(
    (item): item is HardwareOperand & { relative_error: number } =>
      item.kind !== "divisor" && item.relative_error !== null && item.relative_error > 0,
  );
  return (
    <details aria-label="Arithmetic at reset" style={{
      flexShrink: 0, maxHeight: "clamp(8rem, 40%, 19rem)", overflow: "auto", overflowWrap: "anywhere",
      background: "var(--bg-secondary)", border: "1px solid var(--border)",
      fontSize: "var(--fs-body)", lineHeight: 1.5, marginBottom: 6, padding: "6px 8px",
    }}>
      <summary style={{
        cursor: "pointer", padding: "3px 2px", minHeight: "var(--minimum-pointer-target)",
        position: "sticky", top: 0, background: "var(--bg-secondary)",
      }}>
        Arithmetic · {contract.q_format} ·{" "}
        <strong style={{ color: report.verdict === "proven_fit" ? "inherit" : "var(--warning)" }}>
          {verdict[report.verdict]}
        </strong>
      </summary>
      <p>One step from the initial state with zero input. Check later steps and model accuracy separately.</p>
      {report.unknown.map(reason => <p key={reason}>{reason}</p>)}
      {report.losses.length > 0 && (
        <ol style={{ paddingLeft: "2em" }}>
          {report.losses.map((loss, index) => (
            <li key={index} style={{ borderTop: "1px solid var(--border)", padding: "6px 0" }}>
              <div>{loss.description}</div>
              <div style={{ color: "var(--text-secondary)" }}>
                Line {loss.line}, byte offset {loss.column} · signed codes{" "}
                <code>[{loss.before.join(", ")}] → [{loss.after.join(", ")}]</code>
              </div>
            </li>
          ))}
        </ol>
      )}
      {report.wider_bits !== null && (
        <p>
          The same input codes fit this step with {report.wider_bits} bits, including{" "}
          {report.fraction} fractional bits. The generated circuit still uses {contract.q_format}.
        </p>
      )}
      {changed?.length ? (
        <>
          <strong>Rounding of stored values</strong>
          <ul style={{ paddingLeft: "2em" }}>
            {changed.map((item, index) => (
              <li key={index}>
                {item.kind.replaceAll("_", " ")} {item.name} · {item.value} → {item.rtl_value}
                {" "}({(100 * item.relative_error).toPrecision(5)}% relative error)
              </li>
            ))}
          </ul>
        </>
      ) : null}
    </details>
  );
}
