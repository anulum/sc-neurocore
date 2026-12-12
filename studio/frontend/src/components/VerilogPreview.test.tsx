// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio RTL preview model-mode tests

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { compileModelVerilog, cosimModelVerilog } from "../api/compilerApi";
import { fetchModelDetail } from "../api/modelsApi";
import { startCandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import VerilogPreview from "./VerilogPreview";

// The editor's worker belongs to the installed browser journey.
vi.mock("@monaco-editor/react", () => ({ default: () => <div>editor</div> }));

describe("VerilogPreview", () => {
  it("invites compilation of the selected catalogue model", () => {
    const html = renderToStaticMarkup(<VerilogPreview />);
    expect(html).toContain("selected model");
    expect(html).not.toContain("Switch to ODE mode");
  });

  it("renders the consumed bit-exact real-tool parity report", async () => {
    const server = await startCandidateTestServer();
    const dom = window as unknown as Window;
    const previous = dom.location.href;
    const settings = dom.happyDOM.settings.fetch;
    const headers = settings.requestHeaders;
    const initial = useStudioStore.getState();
    const container = document.createElement("div");
    const root = createRoot(container);
    try {
      vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
      dom.happyDOM.setURL(server.origin);
      settings.requestHeaders = [{
        url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/u,
        headers: { "sec-fetch-site": "same-origin" },
      }];
      const model = {
        model_name: "AdaptiveThresholdIFNeuron", integrator: "map",
        q_format: "Q8.8", params: {},
      };
      const detail = await fetchModelDetail(model.model_name);
      const compiled = await compileModelVerilog(model);
      const parity = await cosimModelVerilog({ ...model, current: 10, n_steps: 128 });
      const other = await cosimModelVerilog({ ...model, current: 1, n_steps: 128 });
      await act(async () => {
        useStudioStore.setState({
          sourceMode: "model", modelDetail: detail, modelIntegrator: "map",
          verilogSrc: compiled.verilog, compileTraceability: compiled.compile_traceability,
          cosimResult: null,
        });
        root.render(<VerilogPreview />);
      });
      expect(container.querySelector('[data-testid="cosim-verdict"]')).toBeNull();
      await act(async () => { useStudioStore.setState({ cosimResult: parity }); });
      const text = container.textContent;
      expect(text).toContain("RTL = bit-true C kernel");
      expect(text).not.toContain("BIT-EXACT PASS");
      expect(text).toContain("128 requested");
      expect(text).toContain("GCC + Icarus/VVP");
      expect(text).toContain(parity.rtl.trace_sha256.slice(0, 12));
      expect(text).toContain("compiled RTL match");
      expect(text).toContain("Export compile evidence bundle");
      await act(async () => {
        useStudioStore.setState({ cosimResult: { ...parity, rtl: other.rtl } });
      });
      expect(container.textContent).toContain("Inconsistent co-simulation evidence");
      expect(container.textContent).not.toContain("RTL = bit-true C kernel");
      await act(async () => {
        useStudioStore.setState({ cosimResult: { ...parity, bit_exact: false,
          first_mismatch: { cycle: 3, signals: ["v_out"], reference: { v_out: 1 }, rtl: { v_out: 2 } },
        } });
      });
      expect(container.textContent).toContain("cycle 3: v_out");
      expect(container.textContent).toContain("RTL ≠ bit-true C kernel");
    } finally {
      await act(async () => { root.unmount(); });
      useStudioStore.setState(initial, true);
      settings.requestHeaders = headers;
      dom.happyDOM.setURL(previous);
      vi.unstubAllGlobals();
      await server.stop();
    }
  }, 90_000);
});
