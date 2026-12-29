// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Live compile results in the arithmetic disclosure

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { renderToStaticMarkup } from "react-dom/server";
import { expect, it } from "vitest";
import { startCandidateTestServer } from "../candidateTestServer";
import { useStudioStore } from "../stores/studio";
import ArithmeticLoss from "./ArithmeticLoss";

/**
 * Render only evidence attached to the live editor's latest compiler result.
 *
 * @returns The disclosure, including its initially collapsed contents.
 */
function currentReport() {
  const view = document.createElement("div");
  const contract = useStudioStore.getState().compiledNumericContract;
  view.innerHTML = renderToStaticMarkup(<ArithmeticLoss contract={contract} />);
  return view;
}

it("keeps the loss at its actual source and withdraws it after an equation change", async () => {
  const service = await startCandidateTestServer();
  const dom = window as unknown as Window;
  const previous = dom.location.href;
  const settings = dom.happyDOM.settings.fetch;
  const headers = settings.requestHeaders;
  const get = useStudioStore.getState;
  const initial = get();
  try {
    dom.happyDOM.setURL(service.origin);
    settings.requestHeaders = [{
      url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/u,
      headers: { "sec-fetch-site": "same-origin" },
    }];
    expect(currentReport().children).toHaveLength(0);
    useStudioStore.setState({
      sourceMode: "ode", equations: ["dv/dt = v ** 2"], odeParams: {}, odeInit: { v: -65 },
      threshold: "v > 30", reset: "v = -65",
    });
    await get().runCompile();
    expect(get().error).toBeNull();
    expect(get().verilogSrc).toContain("module ");
    const report = currentReport();
    expect(report.querySelector("summary")?.textContent).toContain("Q8.8 · Overflow at reset");
    expect(report.textContent).toContain("One step from the initial state with zero input");
    expect(report.textContent).toContain("v ** 2 (square) changes 4225 to -127");
    expect(report.textContent).toContain("Line 1, byte offset 0");
    expect(report.textContent).toContain("[1081600, 1081600] → [-32512, -32512]");
    expect(report.textContent).toContain("24 bits, including 8 fractional bits");

    get().setOdeInit("v", -2);
    expect(get().verilogSrc).toBe("");
    expect(currentReport().children).toHaveLength(0);
    await get().runCompile();
    expect(get().error).toBeNull();
    expect(currentReport().querySelector("summary")?.textContent).toContain("No overflow in this step");
    expect(currentReport().querySelectorAll("ol li")).toHaveLength(0);
    expect(currentReport().textContent).toContain("time step dt · 0.1 → 0.1015625");
    expect(currentReport().textContent).toContain("1.5625% relative error");

    useStudioStore.setState({ equations: ["dv/dt = rand() + I"] });
    await get().runCompile();
    expect(get().error).toBeNull();
    expect(currentReport().textContent).toContain("Check incomplete");
    expect(currentReport().textContent).toContain("random input history");

    get().setSourceMode("model");
    await get().selectModel("PerfectIntegratorNeuron");
    get().setModelQFormat("Q8.8");
    await get().runCompile();
    expect(get().error).toBeNull();
    expect(currentReport().textContent).toContain("Q8.8 · No overflow in this step");
    expect(currentReport().textContent).toContain("Rounding of stored values");
    get().setModelQFormat("Q16.16");
    expect(currentReport().children).toHaveLength(0);

    await get().selectModel("ThresholdLinearRateNeuron");
    get().setModelQFormat("Q8.8");
    await get().runCompile();
    expect(get().error).toBeNull();
    const exact = currentReport();
    expect(exact.textContent).toContain("Q8.8 · No overflow in this step");
    expect(exact.textContent).not.toContain("Rounding of stored values");
  } finally {
    useStudioStore.setState(initial, true);
    settings.requestHeaders = headers;
    dom.happyDOM.setURL(previous);
    await service.stop();
  }
});
