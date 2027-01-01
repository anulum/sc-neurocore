// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
// © Code 2020–2027 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The generated RTL and its co-simulation

import Editor from "@monaco-editor/react";
import { useStudioStore } from "../stores/studio";
import { cosimVerdict, sameSha256 } from "../cosimVerdict";
import CompileEvidenceBundle from "./CompileEvidenceBundle";
import ArithmeticLoss from "./ArithmeticLoss";
import FunctionAccuracy from "./FunctionAccuracy";

/**
 * The generated RTL, as text.
 *
 * @returns The panel.
 */
export default function VerilogPreview() {
  const {
    cosimResult,
    compileTraceability,
    compiledNumericContract,
    isSimulating,
    modelDetail,
    modelIntegrator,
    runCosim,
    sourceMode,
    verilogSrc,
  } = useStudioStore();

  if (!verilogSrc) {
    return (
      <div style={{
        flex: 1, display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center",
        color: "var(--text-muted)", fontSize: "var(--fs-ui)", gap: 8, padding: 16, textAlign: "center",
      }}>
        <h2 className="panel-header" style={{ margin: 0 }}>RTL</h2>
        {sourceMode === "model"
          ? "Press \u201cGenerate RTL\u201d in the header to compile Verilog RTL from the selected model. A model without a canonical schema has no RTL path; the button says so."
          : "Press \u201cGenerate RTL\u201d or \u201cEmit SystemVerilog\u201d in the header to compile RTL from the equations."}
      </div>
    );
  }

  const cosimSupported = sourceMode === "model"
    && (modelDetail?.compile_configuration?.cosim_integrators ?? []).includes(modelIntegrator);
  const verdict = cosimResult && cosimVerdict(cosimResult);
  const cosimMatchesCompile = sameSha256(cosimResult?.rtl.source_sha256, compileTraceability?.output.rtl_sha256);

  return (
    <div style={{
      // On a stacked page, feeding Monaco's last height back into the grid grows it on every resize.
      contain: "size", flex: 1, padding: 8, display: "flex", flexDirection: "column", overflow: "auto",
    }}>
      <h2 className="panel-header" style={{ margin: "0 0 6px" }}>RTL</h2>
      <div role="group" aria-label="Compiler evidence" style={{ overflowWrap: "anywhere" }}>
        <CompileEvidenceBundle />
      </div>
      <ArithmeticLoss contract={compiledNumericContract} />
      <FunctionAccuracy contract={compiledNumericContract} />
      {sourceMode === "model" && (
        <div
          aria-label="Selected model RTL co-simulation"
          role="group"
          style={{
            alignItems: "center",
            background: "var(--bg-secondary)",
            border: "1px solid var(--border)",
            display: "flex",
            flexWrap: "wrap",
            fontFamily: "var(--font-mono)",
            fontSize: "var(--fs-body)",
            gap: 10,
            marginBottom: 6,
            padding: "6px 8px",
          }}
        >
          <button
            aria-label="Run selected model RTL co-simulation"
            disabled={!cosimSupported || isSimulating}
            onClick={() => { void runCosim(); }}
            type="button"
          >
            {isSimulating ? "Running co-sim" : "Run RTL co-sim"}
          </button>
          {!cosimSupported && (
            <span style={{ color: "#c98a8a" }}>
              Integrator {modelIntegrator} has no bit-exact co-simulation path.
            </span>
          )}
          {cosimResult && verdict && (
            <>
              <strong
                data-testid="cosim-verdict"
                title={verdict.title}
                style={{ color: verdict.pass ? "#7bc67b" : "#ff5252" }}
              >
                {verdict.label}
              </strong>
              <span>{verdict.steps}</span>
              <span>{cosimResult.configuration.q_format}</span>
              <span>{cosimResult.configuration.integrator}</span>
              <span>{cosimResult.signals.length} signals</span>
              <span>trace {cosimResult.rtl.trace_sha256.slice(0, 12)}</span>
              <span style={{ color: cosimMatchesCompile ? "#7bc67b" : "#ff5252" }}>
                {cosimMatchesCompile ? "compiled RTL match" : "compiled RTL mismatch"}
              </span>
              <span title={Object.values(cosimResult.tools).join(" | ")}>
                GCC + Icarus/VVP
              </span>
              {verdict.mismatch && (
                <span style={{ color: "#ff5252" }}>{verdict.mismatch}</span>
              )}
            </>
          )}
        </div>
      )}
      <div style={{ flex: 1, minHeight: "6rem" }}>
        <Editor
          height="100%"
        defaultLanguage="systemverilog"
        value={verilogSrc}
        options={{
          // The native EditContext advertises editable content even when typing
          // is blocked. Use Monaco's read-only textarea for assistive software.
          ariaLabel: "Generated RTL",
          readOnly: true,
          editContext: false,
          domReadOnly: true,
          minimap: { enabled: false },
          fontSize: 12,
          fontFamily: "var(--font-mono)",
          scrollBeyondLastLine: false,
          lineNumbers: "on",
          renderLineHighlight: "none",
        }}
        theme="vs-dark"
        />
      </div>
    </div>
  );
}
