// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Tests for the synthesis dashboard with real tool discovery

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
import { hostTime } from "../hostTime";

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

  it("calls a tool missing that a target needs and the service did not name", () => {
    const { ice40 } = provenanceMatrix.targets;
    if (ice40 === undefined) throw new Error("the provenance fixture must define ice40");
    const html = renderToStaticMarkup(<ProvenanceMatrixSummary matrix={{ ...provenanceMatrix, targets: { ice40: { ...ice40, tools: [], synthesis_ready: false } } }} />);
    expect(html).toContain("missing - missing");
    expect(html).not.toContain("not required");
  });
});

describe("SiliconTerminalSummary", () => {
  /** A routed design, as the service reports one. */
  function routed(): SiliconTerminalResult {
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
    return {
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
  }

  it("renders digest-bound route and timing evidence", () => {
    const html = renderToStaticMarkup(<SiliconTerminalSummary terminal={routed()} />);

    expect(html).toContain("Selected RTL synthesis/PnR terminal");
    expect(html).toContain("AdaptiveThresholdIFNeuron");
    expect(html).toContain("sc_adaptive_threshold_if_neuron");
    expect(html).toContain("bbbbbbbbbbbb");
    expect(html).toContain("cccccccccccc");
    expect(html).toContain("dddddddddddd");
    expect(html).toContain("37.08 MHz");
  });

  it.each<[string, Partial<SiliconTerminalResult>, string]>([
    ["gives the reason of the router", { place_and_route: { success: false, error: "Unable to place cell u_lif" } }, "Unable to place cell u_lif"],
    ["says that nothing was routed", { place_and_route: null }, "Terminal did not complete."],
  ])("%s, and names no frequency and no file a failed route does not have", (_name, outcome, reason) => {
    const html = renderToStaticMarkup(<SiliconTerminalSummary terminal={{
      ...routed(), ...outcome, artifacts: { netlist_sha256: null, routed_design_sha256: null }, status: "failed", success: false,
    }} />);

    for (const said of ["Status: failed", "Netlist: not produced", "Routed design: not produced", "Max frequency: not reported</div>", reason]) {
      expect(html).toContain(said);
    }
  });

  it("stands below the result it belongs to, which names the tools that were missing", async () => {
    const terminal = routed();
    const { synthesis } = terminal;
    await withSynthesisPanel("module parity(input a, b, output y); assign y = a ^ b; endmodule", async panel => {
      const provenance = () => {
        const title = Array.from(panel.querySelectorAll("div")).find((row) => row.textContent === "Target provenance");
        return Array.from(title?.parentElement?.children ?? [], (row) => row.textContent).slice(2, 4);
      };
      await act(async () => { useStudioStore.setState({ synthResult: synthesis }); });
      expect(panel.textContent).not.toContain("Selected RTL synthesis/PnR terminal");
      expect(provenance()).toEqual(["Synthesis tool: yosys (available, Yosys 0.test)", "PnR: nextpnr-ice40 (missing)"]);

      const bare = { ...synthesis.target_provenance, synthesis_ready: false, tools: [] };
      await act(async () => { useStudioStore.setState({ synthResult: { ...synthesis, silicon_terminal: terminal, target_provenance: bare } }); });
      expect(panel.textContent).toContain("Selected RTL synthesis/PnR terminal");
      expect(provenance()).toEqual(["Synthesis tool: yosys (missing)", "PnR: not configured (missing)"]);
    });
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

  it("does not call a small share of a large device none", async () => {
    const { ResourceBar } = await import("./SynthesisDashboard");
    const share = (used: number) => renderToStaticMarkup(<ResourceBar label="LUTs" used={used} total={53200} color="#4fc3f7" />);
    expect(share(24)).toContain("24 / 53200 (0.05%)");
    expect(share(0)).toContain("0 / 53200 (0.0%)");
  });

  it("says in words that a device has none of a resource, whose share cannot be given", async () => {
    const { ResourceBar } = await import("./SynthesisDashboard");
    const bar = (used: number) => renderToStaticMarkup(<ResourceBar label="DSPs" used={used} total={0} color="#ce93d8" />);
    expect(bar(2)).toContain("2 / 0 (device has none) over capacity");
    expect(bar(2)).toContain("width:100%");
    expect(bar(0)).toContain("0 / 0 (none used)");
    expect(bar(0)).toContain("width:0%");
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
    // A resource without a name of its own here goes by the one the service gives it.
    expect(renderToStaticMarkup(<FitVerdict verdict={{ target: "ecp5", fits_device: false, exceeds_capacity: { plls: { needed: 5, available: 2 } } }} />))
      .toContain("Does not fit the ECP5 device: 5 plls needed, 2 available.");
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
      }, { timeout: hostTime(120_000) });
    });
    expect(available()).toContain("gowin");
    expect(target.value).toBe("ecp5");
    expect(container.textContent).toContain("“Generate RTL” or “Emit SystemVerilog”");
    expect(buttons[0]?.textContent).toBe("Synthesise");
    expect(Array.from(buttons, (button) => button.disabled)).toEqual([true, true]);
    expect(useStudioStore.getState().latestSynthesisJobId).toBeNull();
  });
});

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
    await vi.waitFor(() => { expect(useStudioStore.getState().isSimulating).toBe(false); }, { timeout: hostTime(120_000) });
  });
  expect(useStudioStore.getState().error).toBeNull();
}

it("reports missing synthesis tools and explains why a valid design cannot be built", async () => {
  await withSynthesisPanel("module wiretap(input a, output y); assign y = a; endmodule", async panel => {
    expect([...panel.querySelectorAll("span")].map((tool) => tool.textContent).filter((text) => text.includes("available")))
      .toEqual(["yosys unavailable", "nextpnr_ice40 unavailable", "nextpnr_ecp5 unavailable", "firtool unavailable"]);
    await submitSynthesis(panel, "Synthesise");
    expect(useStudioStore.getState().synthResult?.success).toBe(false);
    expect(panel.textContent).toContain("yosys not found");
    expect(panel.textContent).not.toContain("Synthesis Results");
  }, "empty");
});

it("compares a synthesised XOR across targets and shows a subsequent estimate without losing the job", async () => {
  await withSynthesisPanel("module parity(input a, b, output y); assign y = a ^ b; endmodule", async panel => {
    const get = useStudioStore.getState;
    expect(panel.textContent).toContain("yosys available (Yosys ");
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
    expect(ice?.children[1]?.textContent).toBe("1 (0.02%)");
    expect(ice?.children[2]?.textContent).toBe("0 (0.0%)");
    expect(ice?.lastElementChild?.textContent).toBe("Fits the iCE40 UP5K by count; placement and routing decide the rest.");
    await submitSynthesis(panel, "Export");
    await act(async () => {
      await vi.waitFor(() => {
        expect(get().synthesisEvidenceBundle, get().synthesisEvidenceBundleError ?? "Exporting comparison").not.toBeNull();
      }, { timeout: hostTime(120_000) });
    });
    expect(get().synthesisEvidenceBundle?.artifact_paths).toContain(
      `evidence/jobs/${multi}/artifacts/synthesis/multi-target-result.json`,
    );
    await submitSynthesis(panel, "Estimate");
    await act(async () => {
      await vi.waitFor(() => { expect(get().synthEstimate?.resources.luts).toBe(14); }, { timeout: hostTime(120_000) });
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
});

it("says of a family without a router of its own that none is needed, and which command built the design", async () => {
  await withSynthesisPanel("module parity(input a, b, output y); assign y = a ^ b; endmodule", async panel => {
    const target = panel.querySelector<HTMLSelectElement>('[aria-label="FPGA target"]');
    if (!target) throw new Error("Missing target selector");
    act(() => {
      target.value = "gowin";
      target.dispatchEvent(new Event("change", { bubbles: true }));
    });
    await submitSynthesis(panel, "Synthesise");
    const result = useStudioStore.getState().synthResult;
    expect(result?.success, result?.error).toBe(true);
    const provenance = result?.target_provenance;
    expect([provenance?.pnr_tool, provenance?.tools.map(({ role }) => role)]).toEqual([null, ["synthesis"]]);
    const version = provenance?.tools[0]?.version;
    expect(version).toMatch(/^Yosys /u);
    const title = Array.from(panel.querySelectorAll("div")).find((row) => row.textContent === "Target provenance");
    const rows = Array.from(title?.parentElement?.children ?? [], (row) => row.textContent);
    expect(rows).toEqual([
      "Target provenance",
      "Command: synth_gowin",
      `Synthesis tool: yosys (available, ${String(version)})`,
      "PnR: not configured (not required)",
      "Evidence: synthesis",
      "Status: completed",
    ]);
    expect(panel.textContent).toContain("GOWIN — Synthesis Results");
  });
});

/** A memory of 31 iCE40 blocks, one more than the device has, beside a small one that two families build of cells without a counted cost. */
const WIDE_STORE = `module wide_store(input clk, input write, input [7:0] at, input [495:0] value,
  output reg [495:0] kept, output [3:0] near);
  reg [495:0] wide [0:255];
  reg [3:0] small_store [0:15];
  assign near = small_store[at[3:0]];
  always @(posedge clk) begin
    kept <= wide[at];
    if (write) begin
      wide[at] <= value;
      small_store[at[3:0]] <= value[3:0];
    end
  end
endmodule`;

it("says of every target whether its device holds the design, and where cells are in no count", async () => {
  await withSynthesisPanel(WIDE_STORE, async panel => {
    await submitSynthesis(panel, "All Targets");
    const result = useStudioStore.getState().multiTargetResult;
    if (!result) throw new Error("Missing target comparison");
    // A target that was not built has no verdict. Its reason says why.
    expect(Object.entries(result.targets).filter(([, { success }]) => !success).map(([target, { error }]) => [target, error])).toEqual([]);
    const verdicts = Object.fromEntries(Object.entries(result.targets).map(([target, { fits_device }]) => [target, fits_device]));
    expect(verdicts).toEqual({ ice40: false, ecp5: null, gowin: null, xilinx: true });
    const table = panel.querySelector("table");
    expect(table?.querySelector("thead tr")?.lastElementChild?.textContent).toBe("Device");
    const said = Object.fromEntries(Array.from(table?.querySelectorAll("tbody tr") ?? [], (row) => [
      row.firstElementChild?.textContent.toLowerCase() ?? "", row.lastElementChild?.textContent,
    ] as const));
    expect(said).toEqual({
      ice40: "Does not fit the iCE40 UP5K: 31 block RAMs needed, 30 available. Synthesis produced a netlist the device cannot hold.",
      ecp5: "Not judged against the ECP5 LFE5U-25F: 1 TRELLIS_DPR16X4 cell has no counted cost, so these counts are a floor.",
      gowin: "Not judged against the Gowin GW2A-18: 1 RAM16SDP4 cell has no counted cost, so these counts are a floor.",
      xilinx: "Fits the Artix-7 XC7A35T by count; placement and routing decide the rest.",
    });
    const cells = Array.from(table?.querySelectorAll("tbody tr") ?? []).find((row) => row.firstElementChild?.textContent === "ICE40")?.children;
    expect([cells?.[3]?.textContent, (cells?.[3] as HTMLElement).style.color]).toEqual(["31 (103.3%)", "var(--error)"]);
    expect((cells?.[1] as HTMLElement).style.color).toBe("");
    // Four sentences at once are read with the table, not called out.
    expect(table?.querySelectorAll('[role="status"]')).toHaveLength(0);
  });
});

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
      expect((row.lastElementChild as HTMLTableCellElement).colSpan).toBe(5);
      expect(row.querySelector('[role="alert"]')?.textContent).toContain(failure.error);
    }
  });
});
