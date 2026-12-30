// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Measured accuracy of the functions in the generated RTL

import type { HardwareFunctionCall, HardwareNumericContract } from "../api/functionAccuracy";

/**
 * A pair of 32-bit operands can span more tuples than a JS number can count exactly.
 *
 * @param count - Number of encoded input tuples in the contract.
 * @returns A count with an explicit approximation when integer precision runs out.
 */
function tupleCount(count: number): string {
  return Number.isSafeInteger(count) ? String(count) : `about ${count.toExponential(5)}`;
}

/**
 * Show how far the circuit was from the reference at the worst input checked.
 *
 * @param props - One occurrence in the model or integrator.
 * @returns A measurement and its scope, or the reason no comparison was possible.
 */
function CallError({ call }: { call: HardwareFunctionCall }) {
  const result = call.accuracy;
  if (!result) return <div>Measurement unavailable. {call.refusal}</div>;
  return (
    <>
      {result.max_error === null ? (
        <div>No valid reference input in this range.</div>
      ) : (
        <>
          <div>
            Largest error found <strong>{result.max_error_lsb} LSB</strong>
            {" · "}{result.max_error} in model units
          </div>
          <div>At input ({result.max_error_at_inputs.join(", ")})</div>
          <div>
            {result.exhaustive
              ? result.domain_cardinality === 1
                ? "Checked the only valid input"
                : `Checked all ${tupleCount(result.domain_cardinality)} valid inputs`
              : `Sampled ${String(result.codes_evaluated)} of ${tupleCount(result.domain_cardinality)} valid inputs`}
          </div>
        </>
      )}
      {result.excluded_domain_codes > 0 && (
        <div>Outside the reference domain and excluded · {tupleCount(result.excluded_domain_codes)}</div>
      )}
      <div style={{ color: "var(--text-secondary)" }}>Reference · {result.reference}</div>
    </>
  );
}

/**
 * Keep the error warning visible beside the RTL even when the call list is closed.
 *
 * @param props - Contract attached to the current compilation, with defaults already resolved.
 * @returns The per-call report, omitted for circuits without calls and older compilers.
 */
export default function FunctionAccuracy({ contract }: { contract: HardwareNumericContract | null }) {
  if (!contract?.function_calls?.length) return null;
  const coarse = contract.function_calls.some(({ accuracy }) => {
    const error = accuracy?.max_error_lsb;
    return error != null && error > 1;
  });

  return (
    <details aria-label="Function accuracy" style={{
      flexShrink: 0, maxHeight: "clamp(8rem, 40%, 19rem)", overflow: "auto", overflowWrap: "anywhere",
      background: "var(--bg-secondary)", border: "1px solid var(--border)",
      fontSize: "var(--fs-body)", lineHeight: 1.5, marginBottom: 6, padding: "6px 8px",
    }}>
      <summary style={{
        cursor: "pointer", padding: "3px 2px", minHeight: "var(--minimum-pointer-target)",
        position: "sticky", top: 0, background: "var(--bg-secondary)",
      }}>
        Function accuracy · {contract.q_format} · {contract.function_lowering}
        {coarse && <strong style={{ color: "var(--warning)" }}> · Error above 1 LSB</strong>}
      </summary>
      {coarse && contract.function_lowering === "lut-v1" && (
        <p style={{ marginTop: 6 }}>For a catalogue model, try v2 under RTL Configuration → Functions.
          On the command line, use <code>--function-lowering v2</code>.
          Compare the spikes from both circuits with your model.</p>
      )}
      <ol style={{ paddingLeft: "2em", marginTop: 6 }}>
        {contract.function_calls.map((call, index) => (
          <li key={index} style={{ borderTop: "1px solid var(--border)", padding: "6px 0" }}>
            <code style={{ color: "var(--accent)" }}>{call.expression}</code>{" "}
            <span style={{ color: "var(--text-secondary)" }}>
              {call.location}, line {call.line}, byte offset {call.column}
            </span>
            <CallError call={call} />
          </li>
        ))}
      </ol>
      <p>One least significant bit (LSB) is {contract.resolution} in model units.
        The compiler checks each call over its argument ranges. Some input combinations
        may never occur in a run. These errors do not predict the spike count.</p>
    </details>
  );
}
