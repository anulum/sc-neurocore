// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Function measurements from the model compiler and the running Studio service

// @vitest-environment happy-dom

import { execFile } from "node:child_process";
import { delimiter, join, resolve } from "node:path";
import { promisify } from "node:util";
import type { Window } from "happy-dom";
import { renderToStaticMarkup } from "react-dom/server";
import { expect, it } from "vitest";
import type { HardwareNumericContract } from "../api/functionAccuracy";
import { startCandidateTestServer } from "../candidateTestServer";
import { hostTime } from "../hostTime";
import { useStudioStore } from "../stores/studio";
import FunctionAccuracy from "./FunctionAccuracy";

/**
 * Render the public panel with a contract returned by the compiler.
 *
 * @param contract - Evidence of the current compilation, if any.
 * @returns The rendered elements including the contents of the disclosure.
 */
function panel(contract: HardwareNumericContract | null) {
  const container = document.createElement("div");
  container.innerHTML = renderToStaticMarkup(<FunctionAccuracy contract={contract} />);
  return container;
}

/**
 * Ask the Python compiler about a map, including functions outside the catalogue.
 *
 * @param expression - Right-hand side of the map.
 * @param format - Signed fixed-point format.
 * @param lowering - Name of the hardware implementation to measure.
 * @returns The public contract from this checkout.
 */
async function measure(expression: string, format: string, lowering: "lut-v1" | "v2") {
  const repo = resolve(import.meta.dirname, "../../../..");
  const python = process.env.SC_NEUROCORE_STUDIO_CANDIDATE_PYTHON ?? "python";
  const { stdout } = await promisify(execFile)(python, ["-c", [
    "import json, sys",
    "from sc_neurocore.compiler.hardware_numeric_contract import hardware_numeric_contract",
    "from sc_neurocore.compiler.q_format import QFormat",
    "from sc_neurocore.neurons.equation_builder import EquationNeuron",
    "model = EquationNeuron({'v': sys.argv[1]}, method='map')",
    "contract = hardware_numeric_contract(model, QFormat.from_string(sys.argv[2]), function_lowering=sys.argv[3])",
    "print(json.dumps(contract.to_public_dict(), allow_nan=False))",
  ].join("\n"), expression, format, lowering], {
    cwd: repo, encoding: "utf8", timeout: hostTime(240_000),
    env: { ...process.env, PYTHONPATH: [join(repo, "src"), join(repo, "bridge"), repo].join(delimiter) },
  });
  return JSON.parse(stdout) as HardwareNumericContract;
}

it("keeps only the current model's compiler measurements beside its RTL", async () => {
  const server = await startCandidateTestServer();
  const dom = window as unknown as Window;
  const previous = dom.location.href;
  const settings = dom.happyDOM.settings.fetch;
  const headers = settings.requestHeaders;
  const get = useStudioStore.getState;
  const initial = get();
  try {
    dom.happyDOM.setURL(server.origin);
    settings.requestHeaders = [{
      url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/u,
      headers: { "sec-fetch-site": "same-origin" },
    }];
    await get().selectModel("ResonateAndFireNeuron");
    get().setModelQFormat("Q8.8");
    await get().runCompile();
    expect(get().error).toBeNull();
    expect(get().verilogSrc).toContain("module ");
    const rendered = panel(get().compiledNumericContract);
    expect(rendered.querySelector("summary")?.textContent).toBe("Function accuracy · Q8.8 · v2");
    const rows = Array.from(rendered.querySelectorAll("li"));
    expect(rows).toHaveLength(6);
    const sine = rows.filter(row => row.querySelector("code")?.textContent === "sin(omega * dt)");
    expect(sine).toHaveLength(2);
    expect(sine[0]?.textContent).toContain("equation x, line 1, byte offset 154");
    expect(sine[1]?.textContent).toContain("equation y, line 1, byte offset 95");
    expect(sine[0]?.textContent).toContain("At input (0.1171875)");
    expect(sine[1]?.textContent).toContain("0.06861741");
    expect(rendered.textContent).toContain("One least significant bit (LSB) is 0.00390625");

    const unit = get().verilogSrc;
    get().setModelFunctionLowering("lut-v1");
    expect(get().verilogSrc).toBe("");
    expect(get().compiledNumericContract).toBeNull();
    await get().runCompile();
    expect(get().error).toBeNull();
    expect(get().verilogSrc).toContain("module ");
    expect(get().verilogSrc).not.toBe(unit);
    const table = panel(get().compiledNumericContract);
    expect(table.querySelector("summary")?.textContent).toContain("Q8.8 · lut-v1 · Error above 1 LSB");
    expect(table.textContent).toContain("RTL Configuration → Functions");
    const tableSine = Array.from(table.querySelectorAll("li"))
      .filter(row => row.querySelector("code")?.textContent === "sin(omega * dt)");
    expect(tableSine).toHaveLength(2);
    expect(tableSine[1]?.textContent).toContain("29.93138258");

    get().setModelQFormat("Q16.16");
    expect(get().verilogSrc).toBe("");
    expect(get().compiledNumericContract).toBeNull();
    expect(panel(get().compiledNumericContract).children).toHaveLength(0);

    await get().selectModel("PerfectIntegratorNeuron");
    await get().runCompile();
    expect(get().error).toBeNull();
    expect(get().verilogSrc).toContain("module ");
    expect(get().compiledNumericContract?.function_calls).toEqual([]);
    expect(panel(get().compiledNumericContract).children).toHaveLength(0);
  } finally {
    useStudioStore.setState(initial, true);
    settings.requestHeaders = headers;
    dom.happyDOM.setURL(previous);
    await server.stop();
  }
});

it("reports zero as a measurement for an exactly encoded exponential", async () => {
  const view = panel(await measure("exp(0)", "Q8.8", "lut-v1"));
  expect(view.textContent).toContain("0 LSB · 0 in model units");
  expect(view.textContent).toContain("At input (0)");
  expect(view.textContent).toContain("Checked the only valid input");
  expect(view.textContent).not.toContain("excluded");
  expect(view.textContent).not.toContain("--function-lowering");
});

it("compares the two implementations of the same encoded sine against the real function", async () => {
  const table = await measure("sin(0.1171875)", "Q8.8", "lut-v1");
  const unit = await measure("sin(0.1171875)", "Q8.8", "v2");
  const target = Math.sin(30 / 256);
  expect(table.function_calls?.[0]?.accuracy?.max_error).toBeCloseTo(target, 12);
  expect(unit.function_calls?.[0]?.accuracy?.max_error).toBeCloseTo(30 / 256 - target, 12);
  const coarse = panel(table);
  expect(coarse.querySelector("summary")?.textContent).toContain("Error above 1 LSB");
  expect(coarse.textContent).toContain("--function-lowering v2");
  expect(coarse.textContent).toContain("0.11691946");
  const closer = panel(unit);
  expect(closer.querySelector("summary")?.textContent).toBe("Function accuracy · Q8.8 · v2");
  expect(closer.textContent).toContain("0.06861741");
  expect(closer.textContent).not.toContain("--function-lowering");
});

it("keeps a table error just under one step out of the warning", async () => {
  const contract = await measure("sin(0.00390625)", "Q8.8", "lut-v1");
  expect(contract.function_calls?.[0]?.accuracy?.max_error_lsb).toBeCloseTo(Math.sin(1 / 256) * 256, 10);
  const view = panel(contract);
  expect(view.textContent).toContain("0.999997");
  expect(view.querySelector("summary")?.textContent).toBe("Function accuracy · Q8.8 · lut-v1");
  expect(view.textContent).not.toContain("--function-lowering");
});

it("reports all positive log arguments and separates the excluded nonpositive codes", async () => {
  const contract = await measure("log(I)", "Q8.8", "lut-v1");
  const view = panel(contract);
  expect(view.textContent).toContain("Checked all 32767 valid inputs");
  expect(view.textContent).toContain("Outside the reference domain and excluded · 32769");
  expect(view.textContent).toContain("At input (127.99609375)");
  expect(view.textContent).toContain("Reference · Python model function, clipped to the signed word");
  expect(contract.function_calls?.[0]?.accuracy?.max_error_lsb).toBeCloseTo(Math.log(32767 / 256) * 256 - 531, 9);
});

it("does not report an error of zero for the logarithm of a negative constant", async () => {
  const view = panel(await measure("log(-2)", "Q8.8", "lut-v1"));
  expect(view.textContent).toContain("No valid reference input");
  expect(view.textContent).toContain("Outside the reference domain and excluded · 1");
  expect(view.textContent).not.toContain("Largest error");
  expect(view.textContent).not.toContain("At input");
  expect(view.textContent).not.toContain("--function-lowering");
});

it("distinguishes a refused call from a measured argument range", async () => {
  const view = panel(await measure("exp(I,None)", "Q8.8", "v2"));
  expect(view.textContent).toContain("Measurement unavailable. Function exp takes exactly 1 argument(s), got 2");
  expect(view.textContent).not.toContain("Largest error");
  expect(view.textContent).not.toContain("No valid reference input");
  expect(view.textContent).not.toContain("null");
});

it("marks a sample over a whole 32-bit argument without calling the maximum a bound", async () => {
  const view = panel(await measure("tanh(I)", "Q16.16", "lut-v1"));
  expect(view.textContent).toMatch(/Sampled [1-9][0-9]+ of 4294967296 valid inputs/u);
  expect(view.textContent).toContain("Largest error found");
  expect(view.textContent).not.toContain("Checked all");
  expect(view.textContent).toContain("At input (-0.0000152587890625)");
});

it("labels the rounded size of the two-word hypotenuse domain and preserves both operands", async () => {
  const view = panel(await measure("hypot(v,I)", "Q16.16", "v2"));
  expect(view.textContent).toMatch(/Sampled [1-9][0-9]+ of about 1\.84467e\+19 valid inputs/u);
  expect(view.textContent).toMatch(/At input \(-?[0-9.]+, -?[0-9.]+\)/u);
  expect(view.textContent).not.toContain("18446744073709552000");
  expect(view.textContent).not.toContain("--function-lowering");
});
