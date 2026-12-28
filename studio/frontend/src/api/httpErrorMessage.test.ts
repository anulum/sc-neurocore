// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — tests for the sentences read out of server error details

// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { createServer } from "node:http";
import { afterAll, beforeAll, describe, expect, it } from "vitest";

import { errorMessage, get, patch, post } from "./http";

describe("server error sentences", () => {
  it("says a numerical model failure in full instead of its code", () => {
    expect(errorMessage({
      error: "model_simulation_failed",
      model: "ATypeKNeuron",
      backend: "python",
      step: 170,
      time_ms: 85,
      diagnostic: "ValueError: membrane candidate left physiological safety bounds",
    }, 422)).toBe(
      "ATypeKNeuron (python) simulation failed at step 170 (85.0 ms): "
        + "ValueError: membrane candidate left physiological safety bounds.",
    );
  });

  it("says the time of a failure that came within the first millisecond", () => {
    // The answer of the service to a sweep of the leak potential below what the model takes.
    const early = { error: "model_simulation_failed", model: "AlphaMotorNeuron", backend: "python", diagnostic: "model step could not produce a finite result" };
    expect(errorMessage({ ...early, step: 46, time_ms: 0.46 }, 422))
      .toBe("AlphaMotorNeuron (python) simulation failed at step 46 (0.46 ms): model step could not produce a finite result.");
    expect(errorMessage({ ...early, step: 1, time_ms: 0.01 }, 422)).toContain("at step 1 (0.01 ms)");
    expect(errorMessage({ ...early, step: 0, time_ms: 0 }, 422)).toContain("at step 0 (0.0 ms)");
  });

  it("keeps what it can when fields are missing", () => {
    expect(errorMessage({ error: "model_simulation_failed" }, 422)).toBe("The model simulation failed.");
  });

  it("says the sentence of a refusal rather than the code beside it, and falls back to the status", () => {
    expect(errorMessage({ reason: "unsupported protocol" }, 422)).toBe("unsupported protocol");
    expect(errorMessage({ reason: "invalid_fit", message: "a fit needs a parameter to vary" }, 422)).toBe("a fit needs a parameter to vary");
    expect(errorMessage({ error: "workspace_busy", reason: "The project is being saved." }, 503)).toBe("The project is being saved.");
    expect(errorMessage({ reason: "invalid_fit", message: "" }, 422)).toBe("invalid_fit");
    expect(errorMessage("plain detail", 400)).toBe("plain detail");
    expect(errorMessage({ error: "invalid_analysis_payload" }, 422)).toBe("The service cannot run this analysis with these settings.");
    expect(errorMessage(null, 503)).toBe("503");
  });

  it("says the place of the refused value before a reason that does not name it", () => {
    const refused = (reason: string, field: unknown, model: unknown = "AdExNeuron") =>
      errorMessage({ error: "invalid_model_input", model, field, reason }, 422);
    expect(refused("unknown parameter", "params.nonsense")).toBe("params.nonsense: unknown parameter");
    expect(refused("must be a finite number", "params.tau")).toBe("params.tau: must be a finite number");
    // A longer name that begins or ends alike is another place.
    expect(refused("reset_value must be a number", "reset")).toBe("reset: reset_value must be a number");
    expect(refused("params.tau_m must be a number", "params.tau")).toBe("params.tau: params.tau_m must be a number");
    // The reason says the place itself.
    expect(refused("Cannot parse reset: 'v -= 15'", "reset")).toBe("Cannot parse reset: 'v -= 15'");
    expect(refused("the model cannot take params.tau.", "params.tau")).toBe("the model cannot take params.tau.");
    // An unknown model is known by its name, not by the field that held it.
    expect(refused("unknown model", "name", "NoSuchNeuron")).toBe("NoSuchNeuron: unknown model");
    expect(refused("unknown model", "name", null)).toBe("name: unknown model");
    // The entry of a list is said even where the reason names the list.
    const entry = (index: unknown) => errorMessage({ error: "evidence_record_refused", field: "job_ids", index, reason: "job_ids must differ" }, 422);
    expect([entry(0), entry(11), entry(null)]).toEqual([
      "job ids, record 1: job_ids must differ", "job ids, record 12: job_ids must differ", "job_ids must differ",
    ]);
    // A refusal without a place has its reason alone.
    for (const none of [undefined, null, "", 7]) expect(refused("the records contradict each other", none)).toBe("the records contradict each other");
  });

  it("says the number of a job that failed, after a whole sentence", () => {
    const failed = (message: string, job_id: unknown, error = "studio_job_failed") => errorMessage({ error, message, job_id }, 500);
    expect(failed("Studio job failed.", "sj_1")).toBe("Studio job failed. Job sj_1.");
    expect(failed("The worker ended", "sj_1")).toBe("The worker ended. Job sj_1.");
    expect(failed("Studio job failed.", null)).toBe("Studio job failed.");
    expect(failed("The host is too busy.", "sj_1", "studio_host_too_busy")).toBe("The host is too busy.");
  });

  it("says every reason of a refusal that lists several, and the status when none can be read", () => {
    expect(errorMessage({ errors: ["dt must be positive", "", 7, "duration must be positive"] }, 422))
      .toBe("dt must be positive; duration must be positive");
    expect(errorMessage({ errors: ["archive_summary_mismatch", "manifest_archive_id_mismatch"] }, 422))
      .toBe("The summary of the archive does not fit its records. The manifest belongs to another archive.");
    expect(errorMessage({ reason: "archive refused", errors: ["row 3"] }, 422)).toBe("archive refused");
    expect(errorMessage({ errors: [null, ""] }, 422)).toBe("422");
    expect(errorMessage({ errors: "not a list" }, 422)).toBe("422");
  });

  it("says every fault in the shape of a request with its field, and the status when none can be read", () => {
    expect(errorMessage([
      { type: "greater_than", loc: ["body", "dt"], msg: "Input should be greater than 0" },
      { type: "float_type", loc: ["body", "populations", 1, "size"], msg: "Input should be a valid number" },
      { type: "missing", loc: ["body"], msg: "Field required" },
      { type: "value_error", msg: "The place is not given" },
    ], 422)).toBe("dt: Input should be greater than 0; populations.1.size: Input should be a valid number; "
      + "Field required; The place is not given");
    expect(errorMessage([{ loc: ["body", "dt"], msg: "" }, { loc: ["body", "dt"] }, null, "text"], 422)).toBe("422");
    expect(errorMessage([], 422)).toBe("422");
  });
});

describe("actual HTTP seed transport", () => {
  const requests: { method: string | undefined; body: string }[] = [];
  const page = (window as unknown as Window).happyDOM;
  const server = createServer((request, response) => {
    let body = "";
    request.setEncoding("utf8");
    request.on("data", (part: string) => { body += part; });
    request.on("end", () => {
      requests.push({ method: request.method, body });
      const gateway = /^\/api\/gateway-(\d+)$/.exec(request.url ?? "");
      if (gateway) {
        response.writeHead(Number(gateway[1]), "Said by the gateway", { "Content-Type": "text/plain" });
        response.end(gateway[1] === "502" ? "" : "<html>an error page</html>");
      } else if (request.url === "/api/bare-error") {
        response.writeHead(502, { "Content-Type": "application/json" });
        response.end(body);
      } else if (request.url === "/api/refused") {
        response.writeHead(422, { "Content-Type": "application/json" });
        response.end('{"detail":{"reason":"model seed refused","seed":9223372036854775807}}');
      } else {
        response.writeHead(200, { "Content-Type": "application/json" });
        response.end(body || '{"seed":9223372036854775807}');
      }
    });
  });
  beforeAll(async () => {
    await new Promise<void>((resolve) => { server.listen(0, "127.0.0.1", resolve); });
    const address = server.address();
    if (typeof address !== "object" || address === null) throw new Error("HTTP fixture has no address.");
    page.setURL(`http://127.0.0.1:${address.port}`);
  });
  afterAll(async () => {
    await page.waitUntilComplete();
    await new Promise<void>((resolve, reject) => { server.close((error) => { if (error) reject(error); else resolve(); }); });
  });
  it("writes POST and PATCH as numeric integer tokens and reads original GET bytes", async () => {
    const seed = 9223372036854775807n;
    expect(await post("/echo", { seed })).toEqual({ seed });
    expect(await patch("/echo", { seed: 9007199254740993n })).toEqual({ seed: 9007199254740993n });
    expect(requests.slice(-2)).toEqual([
      { method: "POST", body: '{"seed":9223372036854775807}' },
      { method: "PATCH", body: '{"seed":9007199254740993}' },
    ]);
    expect(await get("/seed")).toEqual({ seed });
  });
  it("keeps structured refusal details exact", async () => {
    await expect(get("/refused")).rejects.toMatchObject({
      message: "model seed refused", status: 422,
      detail: { reason: "model seed refused", seed: 9223372036854775807n },
    });
    // An answer in JSON that is no object has no detail to read, so the status is all there is to say.
    for (const answer of [null, "gateway"]) {
      await expect(post("/bare-error", answer)).rejects.toMatchObject({ message: "502", status: 502, detail: undefined });
    }
  });
  it.each([502, 503, 504])("says that a gateway did not reach the service: %i", async (status) => {
    await expect(get(`/gateway-${String(status)}`)).rejects.toMatchObject({
      message: "The service behind this page does not answer. Check that it runs, then try again.", status,
    });
  });
  it.each([404, 500, 505])("keeps the words of an answer that is not the service's: %i", async (status) => {
    await expect(get(`/gateway-${String(status)}`)).rejects.toMatchObject({ message: "Said by the gateway", status });
  });
});
