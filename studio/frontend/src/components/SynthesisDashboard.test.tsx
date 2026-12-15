// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Source/config provenance header

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

import type { SiliconTerminalResult, SynthesisTargetProvenanceMatrix } from "../api/client";
import { compileModelVerilog, cosimModelVerilog } from "../api/compilerApi";
import { startCandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import SynthesisDashboard, { ProvenanceMatrixSummary, SiliconTerminalSummary } from "./SynthesisDashboard";
import SynthesisEvidenceControls from "./SynthesisEvidenceControls";

const provenanceMatrix: SynthesisTargetProvenanceMatrix = {
  evidence_classification: "synthesis",
  matrix_sha256: "a".repeat(64),
  provenance_grade: "unverified",
  schema_version: "studio.synthesis-target-provenance-matrix.v1",
  status: "completed",
  targets: {
    ice40: {
      capacity: { brams: 30, dsps: 0, ffs: 5280, luts: 5280 },
      device: "up5k",
      evidence_classification: "synthesis",
      pnr_ready: false,
      pnr_tool: "nextpnr-ice40",
      provenance_grade: "unverified",
      schema_version: "studio.synthesis-target-provenance.v1",
      status: "completed",
      synthesis_command: "synth_ice40",
      synthesis_ready: true,
      target: "ice40",
      tools: [
        {
          available: true,
          executable: "yosys",
          key: "yosys",
          role: "synthesis",
          version: "Yosys 0.test",
        },
        {
          available: false,
          executable: "nextpnr-ice40",
          key: "nextpnr_ice40",
          role: "place_and_route",
          version: null,
        },
      ],
    },
    gowin: {
      capacity: { brams: 46, dsps: 48, ffs: 15552, luts: 20736 },
      device: null,
      evidence_classification: "synthesis",
      pnr_ready: true,
      pnr_tool: null,
      provenance_grade: "tool_backed",
      schema_version: "studio.synthesis-target-provenance.v1",
      status: "completed",
      synthesis_command: "synth_gowin",
      synthesis_ready: true,
      target: "gowin",
      tools: [
        {
          available: true,
          executable: "yosys",
          key: "yosys",
          role: "synthesis",
          version: "Yosys 0.test",
        },
      ],
    },
  },
};

describe("ProvenanceMatrixSummary", () => {
  it("renders target readiness, tool provenance, evidence class, and digest", () => {
    const html = renderToStaticMarkup(
      <ProvenanceMatrixSummary matrix={provenanceMatrix} />,
    );

    expect(html).toContain("Target provenance matrix");
    expect(html).toContain("synthesis / completed / aaaaaaaaaaaa");
    expect(html).toContain("aaaaaaaaaaaa");
    expect(html).toContain("GOWIN");
    expect(html).toContain("ICE40");
    expect(html).toContain("up5k");
    expect(html).toContain("ready - yosys ready Yosys 0.test");
    expect(html).toContain("missing - nextpnr-ice40 missing");
    expect(html).toContain("ready - not required");
    expect(html).toContain("synthesis");
    expect(html).toContain("completed");
  });
});

describe("SynthesisEvidenceControls", () => {
  it("renders job, bundle artifact metadata, and download actions", () => {
    const html = renderToStaticMarkup(
      <SynthesisEvidenceControls
        bundle={{
          artifact_paths: ["evidence/jobs/sj_synth/artifacts/synthesis/multi-target-evidence.json"],
          artifacts: [
            {
              relative_path: "evidence/jobs/sj_synth/artifacts/synthesis/multi-target-evidence.json",
              sha256: "b".repeat(64),
              size_bytes: 512,
            },
          ],
          bundle_id: "seb_synthesis",
          job_id: "sj_bundle",
          manifest: {},
          schema_version: "studio.evidence-bundle.v1",
          summary: {
            artifact_path_count: 1,
            entry_count: 1,
            entry_type_counts: { action_evidence: 1 },
            evidence_classification_counts: { synthesis: 1 },
            source_job_count: 1,
            source_job_kind_counts: { synthesis: 1 },
            source_job_owner_counts: { browser: 1 },
          },
        }}
        error={null}
        jobId="sj_synth"
        loading={false}
        onDownloadArtifact={() => undefined}
        onExport={() => undefined}
      />,
    );

    expect(html).toContain("Synthesis evidence");
    expect(html).toContain("job sj_synth");
    expect(html).toContain("bundle seb_synthesis");
    expect(html).toContain("evidence/jobs/sj_synth/artifacts/synthesis/multi-target-evidence.json");
    expect(html).toContain("512 B - sha bbbbbbbbbbbb");
    expect(html).toContain(
      "Download synthesis evidence artefact evidence/jobs/sj_synth/artifacts/synthesis/multi-target-evidence.json",
    );
  });
});

describe("SiliconTerminalSummary", () => {
  it("renders digest-bound route and timing evidence", () => {
    // `targets` is keyed by target name, so the lookup is `| undefined`. The
    // fixture above defines `ice40`; saying so here means a fixture that stops
    // defining it fails on that fact rather than on a downstream shape.
    const ice40 = provenanceMatrix.targets.ice40;
    if (ice40 === undefined) throw new Error("the provenance fixture must define ice40");
    const synthesis = {
      capacity: { brams: 56, dsps: 28, ffs: 24288, luts: 24288 },
      log_excerpt: "complete",
      resources: { brams: 0, cells: 20, dsps: 0, ffs: 8, luts: 12, wires: 30 },
      success: true,
      target: "ecp5",
      target_provenance: ice40,
      utilisation: { brams: 0, dsps: 0, ffs: 0.1, luts: 0.1 },
    };
    const terminal: SiliconTerminalResult = {
      artifacts: {
        netlist_sha256: "c".repeat(64),
        routed_design_sha256: "d".repeat(64),
      },
      evidence_classification: "synthesis",
      place_and_route: {
        critical_path: "clk to q",
        log_excerpt: "routed",
        max_freq_mhz: 37.08,
        success: true,
      },
      schema_version: "studio.silicon-terminal.v1",
      source_chain: {
        compile_input_sha256: "1".repeat(64),
        compile_traceability_sha256: "2".repeat(64),
        cosim_reference_trace_sha256: "3".repeat(64),
        cosim_rtl_trace_sha256: "3".repeat(64),
        model_name: "AdaptiveThresholdIFNeuron",
        module_name: "sc_adaptive_threshold_if_neuron",
        rtl_sha256: "b".repeat(64),
      },
      status: "completed",
      success: true,
      synthesis,
      target: "ecp5",
      target_provenance: synthesis.target_provenance,
    };

    const html = renderToStaticMarkup(<SiliconTerminalSummary terminal={terminal} />);

    expect(html).toContain("Selected RTL synthesis/PnR terminal");
    expect(html).toContain("AdaptiveThresholdIFNeuron");
    expect(html).toContain("sc_adaptive_threshold_if_neuron");
    expect(html).toContain("bbbbbbbbbbbb");
    expect(html).toContain("cccccccccccc");
    expect(html).toContain("dddddddddddd");
    expect(html).toContain("37.08 MHz");
  });
});

describe("ResourceBar and FitVerdict", () => {
  it("states the real share of an over-full device instead of capping it at 100 %", async () => {
    const { ResourceBar } = await import("./SynthesisDashboard");
    // The 20-neuron network measured at 6237 LUTs on the 5280-LUT UP5K.
    const html = renderToStaticMarkup(<ResourceBar label="LUTs" used={6237} total={5280} color="#4fc3f7" />);
    expect(html).toContain("6237 / 5280 (118.1%)");
    expect(html).toContain("over capacity");
    expect(html).not.toContain("(100.0%)");
  });

  it("says whether the named device holds the design, naming what it lacks", async () => {
    const { FitVerdict } = await import("./SynthesisDashboard");
    const over = renderToStaticMarkup(
      <FitVerdict verdict={{
        target: "ice40", fits_device: false, capacity_device: "iCE40 UP5K",
        exceeds_capacity: { luts: { needed: 6237, available: 5280 } },
      }} />,
    );
    expect(over).toContain("Does not fit the iCE40 UP5K: 6237 LUTs needed, 5280 available.");
    const fits = renderToStaticMarkup(
      <FitVerdict verdict={{ target: "xilinx", fits_device: true, capacity_device: "Artix-7 XC7A35T", exceeds_capacity: {} }} />,
    );
    // Synthesis for Xilinx is not bound to a device: the verdict names the one it judged against.
    expect(fits).toContain("Fits the Artix-7 XC7A35T by count; placement and routing decide the rest.");
    expect(renderToStaticMarkup(<FitVerdict verdict={{ target: "gowin" }} />)).toBe("");
  });

  it("leaves a design with cells of unknown cost unjudged", async () => {
    const { FitVerdict } = await import("./SynthesisDashboard");
    const html = renderToStaticMarkup(
      <FitVerdict verdict={{
        target: "gowin", fits_device: null, capacity_device: "Gowin GW2A-18",
        exceeds_capacity: {}, uncounted_cells: { RAM16SDP4: 64 },
      }} />,
    );
    expect(html).toContain("Not judged against the Gowin GW2A-18: 64 RAM16SDP4 cells have no counted cost, so these counts are a floor.");
    expect(html).not.toContain("Fits");
    const one = renderToStaticMarkup(
      <FitVerdict verdict={{ target: "ecp5", fits_device: null, uncounted_cells: { TRELLIS_DPR16X4: 1 } }} />,
    );
    expect(one).toContain("Not judged against the ECP5 device: 1 TRELLIS_DPR16X4 cell has no counted cost");
  });

  it("says an estimate is an estimate", async () => {
    const { FitVerdict } = await import("./SynthesisDashboard");
    const fits = renderToStaticMarkup(
      <FitVerdict estimate verdict={{ target: "ice40", fits_device: true, capacity_device: "iCE40 UP5K" }} />,
    );
    const over = renderToStaticMarkup(
      <FitVerdict estimate verdict={{
        target: "ice40", fits_device: false, capacity_device: "iCE40 UP5K",
        exceeds_capacity: { luts: { needed: 20012, available: 5280 } },
      }} />,
    );
    expect(fits).toContain("The estimate fits the iCE40 UP5K; synthesis counts the real design.");
    expect(over).toContain("The estimate does not fit the iCE40 UP5K: 20012 LUTs needed, 5280 available.");
    expect(over).not.toContain("Synthesis produced");
  });
});

it("restricts catalogue routing to admitted targets and requires generated RTL in both editors", async () => {
  await withSynthesisPanel(null, async container => {
    const target = container.querySelector<HTMLSelectElement>('[aria-label="FPGA target"]');
    if (!target) throw new Error("Missing FPGA selector");
    const available = () => Array.from(target.options).filter((option) => !option.disabled).map((option) => option.value).sort();
    expect(available()).toEqual(["ecp5", "ice40"]);
    const buttons = container.querySelectorAll<HTMLButtonElement>("button.btn-simulate");
    expect(Array.from(buttons, (button) => button.textContent)).toEqual(["Synthesise + Route", "All Targets"]);
    expect(Array.from(buttons, (button) => button.disabled)).toEqual([true, true]);
    expect(container.textContent).toContain("Generate Verilog first: “Generate RTL” in the header");
    await act(async () => {
      target.value = "ecp5";
      target.dispatchEvent(new Event("change", { bubbles: true }));
    });
    expect(useStudioStore.getState().synthTarget).toBe("ecp5");

    const model = {
      model_name: "AdaptiveThresholdIFNeuron", integrator: "map",
      q_format: "Q8.8", params: { delta_theta: 2 },
    };
    const compiled = await compileModelVerilog(model);
    const first = await cosimModelVerilog({ ...model, current: 10, n_steps: 4 });
    const second = await cosimModelVerilog({ ...model, current: 1, n_steps: 4 });
    expect(first.rtl.source_sha256).toBe(second.rtl.source_sha256);
    expect(first.rtl.trace_sha256).not.toBe(second.rtl.trace_sha256);
    await act(async () => {
      useStudioStore.setState({
        svSource: compiled.verilog, compileTraceability: compiled.compile_traceability,
        cosimResult: { ...first, rtl: second.rtl },
      });
    });
    expect(buttons[0]?.disabled).toBe(true);
    await act(async () => { await useStudioStore.getState().runSynthesis(); });
    expect(useStudioStore.getState().error).toContain("bit-exact co-simulation parity");
    expect(useStudioStore.getState().latestSynthesisJobId).toBeNull();
    await act(async () => { useStudioStore.setState({ cosimResult: first, error: null }); });
    expect(buttons[0]?.disabled).toBe(false);
    await act(async () => {
      useStudioStore.setState({ svSource: "", compileTraceability: null, cosimResult: null });
    });

    await act(async () => {
      useStudioStore.getState().setSourceMode("ode");
      await vi.waitFor(() => {
        const { result, error } = useStudioStore.getState();
        expect(result?.experiment?.source, error ?? "Waiting for the ODE run").toBe("ode");
      }, { timeout: 20_000 });
    });
    expect(available()).toContain("gowin");
    expect(target.value).toBe("ecp5");
    expect(container.textContent).toContain("“Generate RTL” or “Emit SystemVerilog”");
    expect(buttons[0]?.textContent).toBe("Synthesise");
    expect(Array.from(buttons, (button) => button.disabled)).toEqual([true, true]);
    expect(useStudioStore.getState().latestSynthesisJobId).toBeNull();
  });
}, 90_000);

/**
 * Mount the dashboard against an isolated Studio job store and real tool discovery.
 *
 * @param source - RTL for the equation editor, or null to start in the catalogue.
 * @param exercise - User interactions and assertions against this run.
 * @param toolPath - Select which tools the isolated server can discover.
 */
async function withSynthesisPanel(
  source: string | null,
  exercise: (panel: HTMLElement) => Promise<void>,
  toolPath: "host" | "empty" = "host",
) {
  const server = await startCandidateTestServer(undefined, undefined, toolPath);
  const dom = window as unknown as Window;
  const previous = dom.location.href;
  const settings = dom.happyDOM.settings.fetch;
  const headers = settings.requestHeaders;
  const initial = useStudioStore.getState();
  const panel = document.createElement("div");
  document.body.append(panel);
  const root = createRoot(panel);
  try {
    vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
    dom.happyDOM.setURL(server.origin);
    settings.requestHeaders = [{
      url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/u,
      headers: { "sec-fetch-site": "same-origin" },
    }];
    if (source !== null) {
      useStudioStore.setState({ sourceMode: "ode", svSource: source, synthTarget: "ice40", irText: "%0 = xor %a, %b" });
    }
    await act(async () => { root.render(<SynthesisDashboard />); });
    // Tool discovery and the catalogue update different parts of the mounted panel.
    await act(async () => { await dom.happyDOM.waitUntilComplete(); });
    expect(useStudioStore.getState().toolsAvailable).not.toBeNull();
    expect(panel.querySelector('[aria-label="FPGA target"] option[value="gowin"]')).not.toBeNull();
    await exercise(panel);
  } finally {
    await act(async () => { root.unmount(); });
    useStudioStore.setState(initial, true);
    panel.remove();
    settings.requestHeaders = headers;
    dom.happyDOM.setURL(previous);
    vi.unstubAllGlobals();
    await server.stop();
  }
}

/** Click an enabled dashboard action and wait for its real request to settle. */
async function submitSynthesis(panel: HTMLElement, label: string) {
  const button = Array.from(panel.querySelectorAll("button")).find(item => item.textContent === label);
  if (!button || button.disabled) throw new Error(`Unavailable action: ${label}`);
  await act(async () => {
    button.click();
    await vi.waitFor(() => { expect(useStudioStore.getState().isSimulating).toBe(false); }, { timeout: 60_000 });
  });
  expect(useStudioStore.getState().error).toBeNull();
}

it("reports missing synthesis tools and explains why a valid design cannot be built", async () => {
  await withSynthesisPanel("module wiretap(input a, output y); assign y = a; endmodule", async panel => {
    for (const name of ["yosys", "nextpnr_ice40", "nextpnr_ecp5", "firtool"]) {
      expect(panel.querySelector(`[role="img"][aria-label="${name} unavailable"]`)).not.toBeNull();
    }
    await submitSynthesis(panel, "Synthesise");
    expect(useStudioStore.getState().synthResult?.success).toBe(false);
    expect(panel.textContent).toContain("yosys not found");
    expect(panel.textContent).not.toContain("Synthesis Results");
  }, "empty");
}, 90_000);

it("compares a synthesised XOR across targets and shows a subsequent estimate without losing the job", async () => {
  await withSynthesisPanel("module parity(input a, b, output y); assign y = a ^ b; endmodule", async panel => {
    const get = useStudioStore.getState;
    expect(panel.querySelector('[role="img"][aria-label="yosys available"]')).not.toBeNull();
    await submitSynthesis(panel, "Synthesise");
    expect(get().synthResult?.success, get().synthResult?.error).toBe(true);
    expect(get().synthResult?.resources.luts).toBe(1);
    const single = get().latestSynthesisJobId;
    expect(single).toBeTruthy();
    expect(panel.textContent).toContain(`job ${single}`);
    await submitSynthesis(panel, "All Targets");
    const multi = get().latestMultiTargetSynthesisJobId;
    expect(multi).toBeTruthy();
    expect(multi).not.toBe(single);
    expect(panel.textContent).not.toContain(`job ${single}`);
    const result = get().multiTargetResult;
    if (!result) throw new Error("Missing target comparison");
    expect(result.supported).toContain("ice40");
    const rows = Array.from(panel.querySelectorAll("table")[0]?.querySelectorAll("tbody tr") ?? []);
    expect(rows).toHaveLength(result.supported.length);
    const ice = rows.find(row => row.firstElementChild?.textContent === "ICE40");
    expect(ice?.children[1]?.textContent).toBe("1 (0%)");
    await submitSynthesis(panel, "Export");
    await act(async () => {
      await vi.waitFor(() => {
        expect(get().synthesisEvidenceBundle, get().synthesisEvidenceBundleError ?? "Exporting comparison").not.toBeNull();
      }, { timeout: 20_000 });
    });
    expect(get().synthesisEvidenceBundle?.artifact_paths).toContain(
      `evidence/jobs/${multi}/artifacts/synthesis/multi-target-result.json`,
    );
    await submitSynthesis(panel, "Estimate");
    await act(async () => {
      await vi.waitFor(() => { expect(get().synthEstimate?.resources.luts).toBe(14); });
    });
    expect(panel.textContent).toContain("ICE40 — Resource Estimate");
    expect(panel.textContent).toContain("14 / 5280");
    expect(panel.textContent).toContain("Multi-Target Comparison");
    expect(panel.textContent).toContain(`job ${multi}`);
    const target = panel.querySelector<HTMLSelectElement>('[aria-label="FPGA target"]');
    if (!target) throw new Error("Missing target selector");
    act(() => {
      target.value = "ecp5";
      target.dispatchEvent(new Event("change", { bubbles: true }));
    });
    expect(panel.textContent).not.toContain("Resource Estimate");
    expect(panel.textContent).not.toContain("Multi-Target Comparison");
    expect(panel.textContent).not.toContain(`job ${multi}`);
    expect(get().synthesisEvidenceBundle).toBeNull();
  });
}, 150_000);

it("retains the complete synthesis diagnostic in every failed target row", async () => {
  const missing = "missing_equation_dependency_with_a_long_name_to_identify_the_failed_component";
  await withSynthesisPanel(`module broken(input a, output y); ${missing} u0(a, y); endmodule`, async panel => {
    await submitSynthesis(panel, "Synthesise");
    const single = useStudioStore.getState().synthResult;
    if (!single?.error || single.success) throw new Error("Missing single target error");
    expect(single.error).toContain(missing);
    expect(panel.textContent).toContain(single.error);
    await submitSynthesis(panel, "All Targets");
    const result = useStudioStore.getState().multiTargetResult;
    if (!result) throw new Error("Missing failed comparison");
    const rows = Array.from(panel.querySelectorAll("table")[0]?.querySelectorAll("tbody tr") ?? []);
    expect(rows.length).toBeGreaterThan(1);
    for (const row of rows) {
      const target = row.firstElementChild?.textContent.toLowerCase();
      const failure = target && result.targets[target];
      if (!failure || failure.success || !failure.error) throw new Error("Expected a Yosys diagnostic");
      expect(failure.error).toContain(missing);
      expect(row.children).toHaveLength(2);
      expect(row.querySelector('[role="alert"]')?.textContent).toContain(failure.error);
    }
  });
}, 90_000);
