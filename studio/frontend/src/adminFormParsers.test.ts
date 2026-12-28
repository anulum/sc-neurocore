// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Tests for reading the values of the admin forms

import { describe, expect, it } from "vitest";

import {
  boundedInteger,
  evidenceBundleRequestFromForm,
  identityUpdateFromForm,
  jsonObjects,
  optionalText,
  textList,
} from "./adminFormParsers";

describe("textList", () => {
  it("splits, trims, and drops empty tokens", () => {
    expect(textList("a, b , ,c")).toEqual(["a", "b", "c"]);
    expect(textList(null)).toEqual([]);
  });
});

describe("optionalText", () => {
  it("returns null for blank values", () => {
    expect(optionalText("  ")).toBeNull();
    expect(optionalText(null)).toBeNull();
    expect(optionalText("note")).toBe("note");
  });
});

describe("boundedInteger", () => {
  it("clamps truncated finite numbers and falls back on non-finite input", () => {
    expect(boundedInteger("50", 100, 1, 1000)).toBe(50);
    expect(boundedInteger("0", 100, 1, 1000)).toBe(1);
    expect(boundedInteger("9999", 100, 1, 1000)).toBe(1000);
    expect(boundedInteger("nope", 100, 1, 1000)).toBe(100);
    expect(boundedInteger("12.9", 100, 1, 1000)).toBe(12);
  });

  it("takes the fallback for a field that is blank or not there, inside the bounds as well", () => {
    for (const nothing of ["", "  ", null]) expect(boundedInteger(nothing, 100, 1, 1000), String(nothing)).toBe(100);
    expect(boundedInteger("", 5000, 1, 1000)).toBe(1000);
  });
});

describe("jsonObjects", () => {
  it("reads one object or a list of them, and says what anything else must be", () => {
    expect(jsonObjects('{"a":1}')).toEqual([{ a: 1 }]);
    expect(jsonObjects('[{"a":1},{"b":2}]')).toEqual([{ a: 1 }, { b: 2 }]);
    for (const nothing of [null, "", " \n ", "[]"]) expect(jsonObjects(nothing)).toEqual([]);
    expect(jsonObjects("not-json")).toBe("must be valid JSON");
    for (const other of ["42", "null", '"text"', '[{"a":1},2]', "[null]", '[[{"a":1}]]']) {
      expect(jsonObjects(other), other).toBe("must be a JSON object or a list of them");
    }
  });
});

describe("identityUpdateFromForm", () => {
  it("maps active checkbox and roles list, and sends the expiry it was given", () => {
    const form = new FormData();
    form.set("active", "on");
    form.set("roles", "studio.admin, studio.operator");
    expect(identityUpdateFromForm(form, null).expires_at_utc).toBeNull();
    expect(identityUpdateFromForm(form, "2030-01-01T00:00:00Z")).toEqual({
      active: true,
      expires_at_utc: "2030-01-01T00:00:00Z",
      roles: ["studio.admin", "studio.operator"],
    });
  });
});

describe("evidenceBundleRequestFromForm", () => {
  it("builds the create-bundle contract from form fields", () => {
    const form = new FormData();
    form.set("auditLimit", "25");
    form.set("includeAudit", "on");
    form.set("jobIds", "job-a, job-b");
    form.set("projectName", "demo");
    form.set("analysisResults", '[{"kind":"fi"}]');
    form.set("replayMethod", "POST");
    form.set("replayRoute", "/api/x");
    form.set("requestSha256", "a".repeat(64));
    form.set("operatorNote", "replay note");

    const read = evidenceBundleRequestFromForm(form);
    if ("refused" in read) throw new Error(read.refused);
    const { request } = read;
    expect(request.audit_limit).toBe(25);
    expect(request.include_audit).toBe(true);
    expect(request.job_ids).toEqual(["job-a", "job-b"]);
    expect(request.project_name).toBe("demo");
    expect(request.analysis_results).toEqual([{ kind: "fi" }]);
    expect(request.command_replay).toEqual({
      method: "POST",
      route: "/api/x",
      request_sha256: "a".repeat(64),
      note: "replay note",
    });
  });

  it("names each job that is there more than once, and gives no request", () => {
    const form = new FormData();
    form.set("jobIds", "sj_a, sj_b, sj_a,sj_c , sj_b, sj_a");
    form.set("defaultFlowRuns", "7");
    expect(evidenceBundleRequestFromForm(form)).toEqual({
      refused: "Job IDs must name each job once: sj_a, sj_b; Flow Run JSON must be a JSON object or a list of them",
    });
  });

  it("asks for the usual number of audit records when the limit was emptied, and names every field it cannot read", () => {
    const form = new FormData();
    form.set("auditLimit", "");
    form.set("jobIds", "job-a");
    const read = evidenceBundleRequestFromForm(form);
    expect(read).toMatchObject({ request: { audit_limit: 100, job_ids: ["job-a"], command_replay: null } });
    form.set("simulationResults", '{"run": 1}');
    form.set("modelScanResults", "{");
    form.set("defaultFlowRuns", "7");
    expect(evidenceBundleRequestFromForm(form)).toEqual({
      refused: "Flow Run JSON must be a JSON object or a list of them; Model Scan JSON must be valid JSON",
    });
  });
});
